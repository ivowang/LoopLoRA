"""Native Ouro block equations with independent, unpadded FlashAttention sequences.

The end of each row has no successor. Retain the EOS loss at its predecessor.
No padding tokens participate in the loss, rotary offsets or attention.
The frozen output and intermediate norm are applied at *every* loop boundary.
"""
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn
import triton
import triton.language as tl


@triton.jit
def _rms(X, W, DY, Y, BW: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 2048)
    k = row * 2048 + j
    v = tl.load(X + k).to(tl.float32)
    w = tl.load(W + j)
    r = tl.rsqrt(tl.sum(v * v, 0) / 2048. + 1.e-6)
    if BW:
        g = (tl.load(DY + k) * w).to(tl.bfloat16).to(tl.float32)
        y = r * (g - v * (tl.sum(g * v, 0) / 2048.) * (r * r))
    else:
        y = (v * r).to(tl.bfloat16) * w
    tl.store(Y + k, y)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        y = torch.empty_like(x)
        _rms[(x.shape[0],)](x, weight, None, y, False)
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        out = torch.empty_like(x)
        _rms[(x.shape[0],)](x, weight, grad.contiguous(), out, True)
        return out, None


@triton.jit
def _rotary(X, COS, SIN, Y, BW: tl.constexpr):
    n = tl.program_id(0)
    i = tl.arange(0, 1024)
    r = n * 2048 + i // 64 * 128 + (i % 64)
    f = (n // 2) * 128 + (i % 64)
    cs, sn = tl.load(COS + f), tl.load(SIN + f)
    x, y = tl.load(X + r), tl.load(X + r + 64)
    if BW:
        sn = -sn
    a = (x * cs).to(tl.bfloat16)
    b = (y * sn).to(tl.bfloat16)
    c = (y * cs).to(tl.bfloat16)
    d = (x * sn).to(tl.bfloat16)
    tl.store(Y + r, a - b)
    tl.store(Y + r + 64, c + d)


class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qk, cs, sn):
        ctx.save_for_backward(cs, sn)
        y = torch.empty_like(qk)
        _rotary[(2*qk.shape[0],)](qk, cs, sn, y, False, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, grad):
        cs, sn = ctx.saved_tensors
        out = torch.empty_like(grad, memory_format=torch.contiguous_format)
        _rotary[(2*grad.shape[0],)](grad.contiguous(), cs, sn, out, True, enable_fp_fusion=False)
        return out, None, None


@triton.jit
def _silu(X, DY, Y, BW: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    k = i + i // 5632 * 5632
    g, u = tl.load(X + k).to(tl.float32), tl.load(X + k + 5632)
    s = tl.sigmoid(g)
    a = (g * s).to(tl.bfloat16)
    if BW:
        dy = tl.load(DY + i)
        dg = (dy * u).to(tl.bfloat16).to(tl.float32) * s * (1.0 + g * (1.0 - s))
        tl.store(Y + k, dg)
        tl.store(Y + k + 5632, dy * a)
    else:
        tl.store(Y + i, u * a)


class _Silu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        y = x.new_empty((x.size(0), 5632))
        _silu[(x.size(0)*11,)](x, None, y, False)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _silu[(x.size(0)*11,)](x, grad.contiguous(), dx, True)
        return dx


def _proj(x, layer):
    return layer.parts['all'](x, 1)


def _block(x, layer, weights, cs, sn, cu, longest):
    qk_weight, gu = weights
    q, v = layer.self_attn.q_proj, layer.self_attn.v_proj
    h = _Norm.apply(x, layer.input_layernorm.weight)
    pair = F.linear(h, qk_weight)
    pair[:, :2048].add_(_proj(h, q))
    val = F.linear(h, v.base.weight) + _proj(h, v)
    qk = _Rope.apply(pair, cs, sn)
    att = varlen_attn(qk[:, :2048].view(-1,16,128), qk[:, 2048:].view(-1,16,128),
                      val.view(-1,16,128), cu, cu, longest, longest, window_size=(-1,0))
    residual = layer.self_attn.o_proj(att.flatten(1))
    x = x + _Norm.apply(residual, layer.input_layernorm_2.weight)
    h = _Norm.apply(x, layer.post_attention_layernorm.weight)
    act = _Silu.apply(F.linear(h, gu))
    return x + _Norm.apply(layer.mlp.down_proj(act), layer.post_attention_layernorm_2.weight)


class PackedOuro:
    def __init__(self, backend):
        self.backend = backend
        self.inner = backend.model.model
        self.layers = self.inner.layers
        assert len(self.layers) == 24 and self.inner.config.rms_norm_eps == 1e-6
        self.weights = [(torch.cat([layer.self_attn.q_proj.base.weight, layer.self_attn.k_proj.weight]),
                         torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight])) for layer in self.layers]
        self.cos, self.sin = [a.flatten(0,1).contiguous() for a in self.inner.rotary_emb(
            self.inner.embed_tokens.weight, torch.arange(2048,device='cuda')[None])]
        assert self.cos.dtype == torch.bfloat16 and self.cos.shape == (2048,128)

    def forward(self, ids, lengths, depth):
        from torch.utils.checkpoint import checkpoint
        offsets = [0, *accumulate(lengths)]
        n, longest = offsets[-1], max(lengths)
        assert n == len(ids) and longest <= 2048 and min(lengths) > 0
        pos = torch.tensor([i for s in lengths for i in range(s)],device='cuda')
        cu = torch.tensor(offsets, device='cuda', dtype=torch.int32)
        h = self.inner.embed_tokens(ids)
        args = (self.cos[pos], self.sin[pos], cu, longest)
        for _ in range(depth):
            for layer, w in zip(self.layers,self.weights):
                if n*depth > 4*4000:
                    h = checkpoint(_block,h,layer,w,*args,use_reentrant=False,preserve_rng_state=False)
                else:
                    h = _block(h,layer,w,*args)
            h = _Norm.apply(h, self.inner.norm.weight)
        return h

    def loss(self, examples, depth=4):
        ids, positions, gold, lengths = [], [], [], []
        for ex in examples:
            lengths.append(len(ex.ids)-1)
            ids.extend(ex.ids[:-1])
            positions.extend(range(len(ids)-len(ex.target_ids),len(ids)))
            gold.extend(ex.target_ids)
        a,b,c = [torch.tensor(z, device='cuda') for z in (ids,positions,gold)]
        h = self.forward(a, lengths, depth)
        logits = self.backend.project(h[b])
        return F.cross_entropy(logits.float(), c, reduction='sum')

    def calibration_hidden(self, input_ids, attention_mask, depth):
        """Expose the same right-padded interface for the existing Fisher code."""
        valid = attention_mask.bool()
        lengths = attention_mask.sum(-1).tolist()
        h = self.forward(input_ids[valid], lengths, depth)
        # Preserve the public scoring API, including the full final EOS position.
        return torch.nn.utils.rnn.pad_sequence(h.split(lengths), batch_first=True)

    def pieces(self, examples):
        # In addition to the prescribed upper bounds cap the true activation size.
        # Split contiguous rows, never a sequence or an optimizer step.
        from looplora.training import microbatches
        for coarse in microbatches(examples, 16, 8192):
            buf, n = [], 0
            for ex in coarse:
                if n + len(ex.ids)-1 > 3840:
                    yield buf
                    buf, n = [], 0
                buf.append(ex)
                n += len(ex.ids)-1
            if buf:
                yield buf

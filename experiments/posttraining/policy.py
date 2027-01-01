"""Ouro with a single shared Q/V LoRA, teacher forcing and token-level GRPO."""

from itertools import accumulate
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

DOMAINS = ("math", "code", "if")
RANK = 8


def Scheduled(order, count=768):
    """Inputs are already shuffled per domain. Return immutable indices."""
    if count <= 0 or count % 12:
        raise ValueError("Each domain must fill whole batches.")
    if order == "seq":
        return [[(k, i + j) for j in range(12)] for k in DOMAINS for i in range(0, count, 12)]
    if order == "mixed":
        return [[(k, i + j) for j in range(4) for k in DOMAINS] for i in range(0, count, 4)]
    raise ValueError(order)


def flatten(rows):
    ids, pos, gold, sizes = [], [], [], []
    for p, a in rows:
        if not p or not a:
            raise ValueError("Each example requires prompt and answer.")
        ids.extend(p)
        ids.extend(a[:-1])
        pos.extend(range(len(ids) - len(a), len(ids)))
        gold.extend(a)
        sizes.append(len(p) + len(a) - 1)
    return ids, pos, gold, sizes


def token_logps(h, head, ids):
    logits = F.linear(h, head).float()
    return -F.cross_entropy(logits, ids, reduction="none")


def advantages(rewards):
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("Need groups of answers per prompt")
    r = rewards.float()
    return (r - r.mean(-1, keepdim=True)) / (r.std(-1, correction=0, keepdim=True) + 1.0e-6)


def grpo(curr, old, reference, adv, beta=0.01, clip=0.2):
    """Unreduced. Caller averages tokens within response, then responses."""
    ratio = (curr - old.detach()).exp()
    log_r = reference.detach() - curr
    kl = log_r.expm1() - log_r
    limited = ratio.clamp(1.0 - clip, 1.0 + clip)
    pg = torch.minimum(ratio * adv, limited * adv)
    return -pg + beta * kl, kl, (ratio != limited)


def merged(base, a, b):
    q, k, v = base.chunk(3)
    return torch.cat(((q.float() + b[0] @ a[0]).to(base), k, (v.float() + b[1] @ a[1]).to(base)))


class _Folded(torch.autograd.Function):
    """Forward reads a pre-folded BF16 matrix. Backward contracts the two
    small FP32 LoRA factors without materializing a dense gradient."""

    @staticmethod
    def forward(ctx, x, w, a, b):
        ctx.save_for_backward(x, w, a, b)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad):
        x, w, a, b = ctx.saved_tensors
        dx = grad @ w if ctx.needs_input_grad[0] else None
        gq, _, gv = grad.chunk(3, dim=-1)
        # Matmuls over the long dimension use the same BF16 input precision
        # as the forward. The small factors and accumulated gradients are FP32.
        xf = x.to(a.dtype)
        ga, gb = [], []
        for j, g in enumerate((gq, gv)):
            g = g.to(b.dtype)
            ga.append((g @ b[j]).T @ xf)
            gb.append(g.T @ (xf @ a[j].T))
        return dx, None, torch.stack(ga), torch.stack(gb)


folded = _Folded.apply


class Policy(nn.Module):
    """One A/B pair per projection shared across all iterations."""

    def __init__(self, model_dir, warm=None, device="cuda", seed=101):
        super().__init__()
        from safetensors import safe_open

        self.blocks = []
        self.base = []
        self.effective = []
        self.device = device
        with safe_open(str(Path(model_dir) / "model.safetensors"), framework="pt", device="cpu") as sf:

            def read(key):
                return sf.get_tensor(key + ".weight").to(device=device, dtype=torch.bfloat16)

            self.embed = read("model.embed_tokens")
            self.norm = read("model.norm")
            self.head = read("lm_head")
            for i in range(24):
                prefix = f"model.layers.{i}."
                qkv = torch.cat([read(prefix + "self_attn." + name + "_proj") for name in "qkv"])
                if warm is not None:
                    qkv = merged(qkv, warm["a"][i].float().to(device), warm["b"][i].float().to(device))
                self.base.append(qkv)
                self.effective.append(qkv.clone())
                self.blocks.append(
                    (
                        read(prefix + "input_layernorm"),
                        read(prefix + "self_attn.o_proj"),
                        read(prefix + "input_layernorm_2"),
                        read(prefix + "post_attention_layernorm"),
                        torch.cat([read(prefix + "mlp." + n + "_proj") for n in ("gate", "up")]),
                        read(prefix + "mlp.down_proj"),
                        read(prefix + "post_attention_layernorm_2"),
                    )
                )
        rng = torch.Generator(device="cpu").manual_seed(seed)
        scale = 2048**-0.5
        self.a = nn.Parameter(
            torch.empty(24, 2, RANK, 2048).uniform_(-scale, scale, generator=rng).to(device)
        )
        self.b = nn.Parameter(torch.zeros(24, 2, 2048, RANK, device=device))
        inv = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        freqs = torch.outer(torch.arange(4096, dtype=torch.float32), inv)
        embedding = torch.cat((freqs, freqs), dim=-1).to(device)
        self.cos = embedding.cos().bfloat16()
        self.sin = embedding.sin().bfloat16()

    @torch.no_grad()
    def refold(self):
        for i, w in enumerate(self.base):
            self.effective[i].copy_(merged(w, self.a[i], self.b[i]))

    def restore(self, state):
        self.load_state_dict(state, strict=True)
        self.refold()

    def hidden(self, ids, sizes, depth, reference=False, recompute=False):
        from torch.nn.attention.varlen import varlen_attn
        from torch.utils.checkpoint import checkpoint
        from experiments.peft_replication.ouro import _Norm, _Silu, _Rope

        if not 1 <= depth <= 4 or max(sizes) > len(self.cos) or sum(sizes) != len(ids):
            raise ValueError("Invalid packed Ouro input")
        pos = torch.tensor([j for n in sizes for j in range(n)], device=self.device)
        cu = torch.tensor([0, *accumulate(sizes)], device=self.device, dtype=torch.int32)
        longest = max(sizes)
        cs, sn = self.cos[pos], self.sin[pos]

        def block(x, index, a, b):
            n1, o, n2, n3, gu, down, n4 = self.blocks[index]
            norm = _Norm.apply(x, n1)
            if reference:
                triple = F.linear(norm, self.base[index])
            else:
                triple = folded(norm, self.effective[index], a, b)
            qk = _Rope.apply(triple[:, :4096].contiguous(), cs, sn)
            q, k = (z.view(-1, 16, 128) for z in qk.chunk(2, -1))
            v = triple[:, 4096:].view(-1, 16, 128)
            att = varlen_attn(q, k, v, cu, cu, longest, longest, is_causal=True)
            x = x + _Norm.apply(F.linear(att.flatten(1), o), n2)
            h = _Silu.apply(F.linear(_Norm.apply(x, n3), gu))
            return x + _Norm.apply(F.linear(h, down), n4)

        h = F.embedding(ids, self.embed)
        pairs = list(zip(self.a.unbind(), self.b.unbind(), strict=True))
        for _ in range(depth):
            for i, (a, b) in enumerate(pairs):
                if recompute and torch.is_grad_enabled():
                    h = checkpoint(block, h, i, a, b, use_reentrant=True, preserve_rng_state=False)
                else:
                    h = block(h, i, a, b)
            h = _Norm.apply(h, self.norm)
        return h

    def logps(self, rows, depth=4, reference=False, recompute=False):
        if reference and torch.is_grad_enabled():
            raise ValueError("Reference evaluation must not track gradients")
        ids, pos, gold, sizes = flatten(rows)
        ids, pos, gold = [torch.tensor(z, device=self.device) for z in (ids, pos, gold)]
        h = self.hidden(ids, sizes, depth, reference, recompute)
        return token_logps(h.index_select(0, pos), self.head, gold)

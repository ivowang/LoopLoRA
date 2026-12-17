"""Optional grouped BF16 GEMM for the frozen text experts on a single device.

The first 20 layers read the same BF16 lookup table as packed_experts. Later
layers have dense BF16 expert weights. No activations or gradients are quantized.
"""
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch
import torch
import triton
import triton.language as tl
from .protocol import check


@triton.jit
def _tilemap(Ends, Blocks, TM: tl.constexpr):
    e = tl.arange(0, 128)
    ends = tl.load(Ends + e)
    starts = tl.load(Ends + e - 1, e > 0, 0)
    blocks = tl.cumsum((ends - starts + TM - 1)//TM, axis=0)
    tl.store(Blocks + e, blocks)


@triton.jit
def _gemm(X, Codes, Scale, Table, Ends, Blocks, Out,
          N: tl.constexpr, K: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
          TRANS: tl.constexpr, FULL: tl.constexpr):
    # Each row tile belongs to a single expert. Skip any unused grid tail.
    block = tl.program_id(0)
    bn = block % (N//TN)
    bm = block // (N//TN)
    if bm >= tl.load(Blocks + 127):
        return
    e = tl.arange(0, 128)
    expert = tl.sum((tl.load(Blocks + e) <= bm).to(tl.int32), axis=0)
    start = tl.load(Blocks + expert - 1, expert > 0, 0)
    row_start = tl.load(Ends + expert - 1, expert > 0, 0)
    row_end = tl.load(Ends + expert)
    mr = row_start + (bm-start)*TM + tl.arange(0, TM)
    nr = bn*TN + tl.arange(0, TN)
    kr = tl.arange(0, TK)
    acc = tl.full((TM, TN), 0., dtype=tl.float32)
    for j in range(K//TK):
        inp = tl.load(X + mr[:, None]*K + j*TK + kr[None, :], mr[:, None] < row_end, other=0.)
        if FULL:
            if TRANS:
                w = tl.load(Codes + (expert*K+j*TK+kr[:, None])*N + nr[None, :])
            else:
                w = tl.trans(tl.load(Codes + (expert*N+nr[:, None])*K + j*TK + kr[None, :]))
        else:
            if TRANS:
                ix = (expert*K+j*TK+kr[:, None])*(N//2) + bn*(TN//2) + tl.arange(0, TN//2)[None, :]
            else:
                ix = (expert*N+nr[:, None])*(K//2) + j*(TK//2) + tl.arange(0, TK//2)[None, :]
            c = tl.load(Codes + ix).to(tl.int32)
            s = tl.load(Scale + ix//8).to(tl.int32)*16 + expert*4096
            lo = tl.load(Table + s + (c & 15))
            hi = tl.load(Table + s + (c >> 4))
            if TRANS:
                w = tl.reshape(tl.join(lo, hi), (TK, TN)).to(tl.bfloat16, bitcast=True)
            else:
                w = tl.trans(tl.reshape(tl.join(lo, hi), (TN, TK)).to(tl.bfloat16, bitcast=True))
        acc = tl.dot(inp, w, acc)
    tl.store(Out + mr[:, None]*N + nr[None, :], acc, mr[:, None] < row_end)


def product(x, weight, ends, trans=False):
    w, scales, table = weight
    full = scales is None
    m, k = x.shape
    n = w.size(2)*(1 if full else 2) if trans else w.size(1)
    check(x.dtype == torch.bfloat16 and w.size(0) == 128 and w.is_contiguous() and
          ends.shape == (128,) and ends.dtype == torch.int32 and ends.is_contiguous(), "Expert inputs")
    check(k == (w.size(1) if trans else w.size(2)*(1 if full else 2)) and n % 128 == 0 and
          k % 64 == 0 and max(m*k, m*n, w.numel()) < 2**31, "Projection dimensions")
    if full:
        check(table is None and w.dtype == torch.bfloat16 and not w.requires_grad, "Dense expert weights")
    else:
        check(w.dtype == torch.uint8 and scales.shape == (*w.shape[:2], w.size(2)//8)
              and scales.dtype == torch.uint8 and table.dtype == torch.int16
              and table.shape == (128, 256, 16) and scales.is_contiguous() and table.is_contiguous(),
              "Invalid compressed expert metadata")
    tm, tn, tk = (128, 128, 32) if m >= 8192 and trans else (64, 128, 64)
    blocks = torch.empty_like(ends)
    _tilemap[(1,)](ends, blocks, tm, num_warps=1)
    y = x.new_empty(m, n)
    grid = ((triton.cdiv(m, tm) + 127) * (n//tn),)
    _gemm[grid](x.contiguous(), w, scales, table, ends, blocks, y, n, k, tm, tn, tk, trans, full,
                num_warps=4, num_stages=3 if tk == 32 else 2)
    return y


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ends):
        ctx.weight = weight
        ctx.save_for_backward(ends)
        return product(x, weight, ends)

    @staticmethod
    def backward(ctx, grad):
        ends, = ctx.saved_tensors
        return product(grad, ctx.weight, ends, trans=True), None, None


def grouped_linear(input, weight, offs, bias=None, is_transposed=False):
    check(bias is None and not is_transposed, "Unsupported expert projection")
    parameters = weight if isinstance(weight, tuple) else (weight, None, None)
    return Projection.apply(input.bfloat16(), parameters, offs)


def stored(self, codes):
    return (codes, self.scales, self.table)


@contextmanager
def direct(backend):
    """Keep HF routing, dispatch order, nonlinearity, weighting and FP32 sum."""
    from transformers.integrations import moe
    storage = import_module("experiments.trace-native-ce-seed11.packed_experts")
    layers = backend.model.model.layers
    check(len(layers) == 24 and backend.model.config._experts_implementation == 'grouped_mm',
          "Expected native Inkling grouped experts")
    for layer in layers:
        experts = layer.mlp.experts
        check(experts.has_gate and not experts.has_bias and not experts._is_expert_parallel and
              experts.num_experts == 128 and not experts.is_transposed, "Unsupported expert type")
    with ExitStack() as stack:
        stack.enter_context(patch.object(storage.FrozenProjection, "forward", stored))
        stack.enter_context(patch.object(moe, "_grouped_linear", grouped_linear))
        yield

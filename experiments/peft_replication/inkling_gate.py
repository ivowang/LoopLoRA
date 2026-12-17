"""Frozen experts' softcapped SwiGLU, retaining FP32 sigmoid and tanh."""
import torch
import triton
import triton.language as tl
from functools import lru_cache
from .protocol import check


@triton.jit
def _gate(X, DY, Y, AT, BT, ST, AD, BD, BW: tl.constexpr):
    # 1152 = 9 * 128. Use contiguous gate/up rows.
    index = tl.program_id(0) * 128 + tl.arange(0, 128)
    pos = index + (index//1152) * 1152
    g = tl.load(X + pos).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    u = tl.load(X + pos + 1152).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    a = tl.load(AT + g)
    b = tl.load(BT + u)
    s = tl.load(ST + g)
    gate = a * 4.
    up = b * 25.
    z = gate * s
    if BW:
        dy = tl.load(DY + index).to(tl.float32)
        dz = dy * up
        ds = dz * gate
        dg = (dz * s * 4.) * tl.load(AD + g) * .25 + ds * (1.-s) * s
        du = (dy * z * 25.) * tl.load(BD + u) * .04
        tl.store(Y + pos, dg)
        tl.store(Y + pos + 1152, du)
    else:
        tl.store(Y + index, z * up)


@lru_cache(maxsize=1)
def tables(device):
    # No new quantization. Enumerate all 65,536 possible input bit patterns.
    t = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    a, b = torch.tanh(t/4.), torch.tanh(t/25.)
    derivative = torch.ops.aten.tanh_backward
    return a, b, torch.sigmoid(t), derivative(torch.ones_like(t), a), derivative(torch.ones_like(t), b)


class Gated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        check(x.is_contiguous() and x.ndim == 2 and x.size(1) == 2304 and x.dtype == torch.bfloat16,
              "Unrecognized gate/up layout")
        ctx.save_for_backward(x)
        y = x.new_empty((x.size(0), 1152))
        _gate[(x.size(0)*9,)](x, None, y, *tables(x.device), False, num_warps=1, enable_fp_fusion=False)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _gate[(x.size(0)*9,)](x, dy.contiguous(), dx, *tables(x.device), True, num_warps=1, enable_fp_fusion=False)
        return dx

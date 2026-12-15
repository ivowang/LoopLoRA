"""Store frozen Inkling expert weights compactly, reconstructing BF16 before grouped_mm."""

import torch
from torch import nn
from torch.nn.utils import parametrize
import triton
import triton.language as tl


@triton.jit
def _unpack(codes, scales, table, output, PER_EXPERT: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < PER_EXPERT
    offset = expert * PER_EXPERT + index
    byte = tl.load(codes + offset, mask=valid, other=0).to(tl.int32)
    scale = tl.load(scales + offset // 8, mask=valid, other=0).to(tl.int32)
    base = expert * 4096 + scale * 16
    low = tl.load(table + base + (byte & 15)).to(tl.int32)
    high = tl.load(table + base + (byte >> 4)).to(tl.int32)
    # The first value of each pair occupies the low half on CUDA.
    tl.store(output + offset, (low & 65535) | (high << 16), mask=valid)


class FrozenProjection(nn.Module):
    def __init__(self, scales, table):
        super().__init__()
        self.register_buffer("scales", scales)
        self.register_buffer("table", table.contiguous().view(torch.int16))

    @torch.no_grad()
    def forward(self, codes):
        experts, rows, width = codes.shape
        if (codes.dtype != torch.uint8 or width % 8 or not 0 < codes.numel() < 2**31
                or self.scales.shape != (experts, rows, width // 8) or self.scales.dtype != torch.uint8
                or self.table.shape != (experts, 256, 16) or self.table.dtype != torch.int16
                or any(not t.is_contiguous() or t.device != codes.device for t in (codes, self.scales, self.table))):
            raise ValueError("Invalid expert codes, scales or lookup table.")
        if not codes.is_cuda:
            if codes.numel() > 2**20:
                raise ValueError("The CPU reference only supports small test matrices.")
            values = torch.stack((codes & 15, codes >> 4), -1).flatten(2)
            group = self.scales.repeat_interleave(16, dim=-1).long()
            pairs = self.table[torch.arange(experts)[:, None, None], group, values.long()]
            return pairs.view(torch.bfloat16)
        output = torch.empty((experts, rows, width * 2), device=codes.device, dtype=torch.bfloat16)
        per_expert = rows * width
        block = 512
        grid = (triton.cdiv(per_expert, block), experts)
        _unpack[grid](codes, self.scales, self.table, output.view(torch.int32), per_expert, block)
        return output


def pack_nvfp4(weight, scales, amax, denominator, *, interleave):
    """Mirror the pinned loader's BF16 source cast, FP32 products and gate/up row order."""
    if (weight.ndim != 3 or weight.dtype != torch.uint8 or weight.shape[2] % 8
            or scales.dtype != torch.float8_e4m3fn or scales.shape != (*weight.shape[:2], weight.shape[2] // 8)
            or amax.shape != (weight.shape[0],) or denominator.shape != (1,)
            or amax.dtype != torch.float32 or denominator.dtype != torch.float32
            or (interleave and weight.shape[1] % 2)):
        raise ValueError("Invalid Inkling NVFP4 shape or dtype.")
    if any(tensor.device.type != "cpu" for tensor in (weight, scales, amax, denominator)):
        raise ValueError("Prepare the frozen lookup tables on CPU.")
    # The official loader casts amax and the common denominator to BF16 before dividing.
    peak, divisor = amax.bfloat16().float(), denominator.bfloat16().float()
    if not (torch.isfinite(peak).all() and (peak >= 0).all() and torch.isfinite(divisor).all() and divisor > 0):
        raise ValueError("Invalid Inkling NVFP4 scale inputs after BF16 conversion.")
    factor = peak / divisor
    if not torch.isfinite(factor).all():
        raise ValueError("Nonfinite Inkling NVFP4 scale.")
    positive = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), dtype=torch.float32)
    entries = torch.cat((positive, -positive))
    scale_values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    table = (scale_values[:, None] * entries) * factor[:, None, None]
    scale_ids = scales.view(torch.uint8)
    if interleave:
        weight = torch.cat((weight[:, ::2], weight[:, 1::2]), 1)
        scale_ids = torch.cat((scale_ids[:, ::2], scale_ids[:, 1::2]), 1)
    return weight.contiguous(), FrozenProjection(scale_ids.contiguous(), table.bfloat16())


def install_projection(experts, name, weight, scales, amax, denominator):
    """Retain the released experts' forward, gate, router and autograd operations."""
    if name not in {"gate_up_proj", "down_proj"}:
        raise ValueError("Only Inkling gate/up and down expert projections are supported.")
    param = getattr(experts, name)
    if param.requires_grad or param.dtype != torch.bfloat16:
        raise ValueError("Expected a frozen BF16 expert projection.")
    if weight.ndim != 3 or param.shape != (*weight.shape[:2], 2 * weight.shape[2]):
        raise ValueError("Expert parameter shape differs from the checkpoint.")
    packed, decoder = pack_nvfp4(weight, scales, amax, denominator, interleave=name == "gate_up_proj")
    delattr(experts, name)
    experts.register_buffer(name, packed)
    # The stored buffer has half the row width and an integer dtype.
    parametrize.register_parametrization(experts, name, decoder, unsafe=True)

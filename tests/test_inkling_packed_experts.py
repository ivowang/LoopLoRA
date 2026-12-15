from importlib import import_module

import pytest
import torch
from torch import nn


def module():
    return import_module("experiments.trace-native-ce-seed11.packed_experts")


def inputs():
    weight = torch.arange(256, dtype=torch.uint8).reshape(1, 4, 64).repeat(2, 1, 1)
    scale = torch.arange(64, dtype=torch.uint8).reshape(2, 4, 8).view(torch.float8_e4m3fn)
    return weight, scale, torch.tensor([1.23456, 2.22222]), torch.tensor([3.14159])


def reference(weight, scales, amax, denominator, interleave):
    magnitudes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    unpacked = torch.stack([weight & 15, weight >> 4], -1).long()
    codes = torch.cat([magnitudes, -magnitudes])[unpacked]
    scaled = codes.flatten(2) * scales.float().repeat_interleave(16, dim=-1)
    factors = amax.bfloat16().float() / denominator.bfloat16().float()
    expected = (scaled * factors[:, None, None]).bfloat16()
    if interleave:
        expected = torch.cat((expected[:, ::2], expected[:, 1::2]), 1)
    return expected


@pytest.mark.parametrize("interleave", [False, True])
def test_unpack_matches_inkling_all_bytes_and_sign_bits(interleave):
    args = inputs()
    codes, decoder = module().pack_nvfp4(*args, interleave=interleave)
    actual = decoder(codes)
    assert torch.equal(actual.view(torch.int16), reference(*args, interleave).view(torch.int16))
    assert actual.is_contiguous() and actual.dtype == torch.bfloat16


def test_packed_frozen_projection_has_the_same_input_gradient():
    args = inputs()
    expected = reference(*args, True)
    layer = nn.Module()
    layer.register_parameter("gate_up_proj", nn.Parameter(expected, requires_grad=False))
    module().install_projection(layer, "gate_up_proj", *args)
    assert not list(layer.parameters())
    x = torch.randn((3, 128), dtype=torch.bfloat16, requires_grad=True)
    first = torch.autograd.grad((x @ expected[0].T).float().sum(), x)[0]
    second = torch.autograd.grad((x @ layer.gate_up_proj[0].T).float().sum(), x)[0]
    assert torch.equal(first, second)


def test_packing_rejects_a_trainable_or_misshaped_parameter():
    args = inputs()
    layer = nn.Module()
    layer.gate_up_proj = nn.Parameter(reference(*args, True))
    with pytest.raises(ValueError, match="frozen"):
        module().install_projection(layer, "gate_up_proj", *args)
    layer.requires_grad_(False)
    with pytest.raises(ValueError, match="shape"):
        module().install_projection(layer, "gate_up_proj", args[0][:, :2], args[1][:, :2], *args[2:])


@pytest.mark.parametrize("denominator", [
    torch.ones(1, 1), torch.tensor(1.), torch.ones(1, dtype=torch.float64),
    torch.tensor([0.]), torch.tensor([-2.]), torch.tensor([float("inf")]),
    torch.tensor([float("nan")]), torch.tensor([1.e-43]), torch.tensor([3.4e38]),
])
def test_packing_rejects_invalid_denominator_before_constructing_table(denominator):
    weight, scale, amax, _ = inputs()
    with pytest.raises(ValueError):
        module().pack_nvfp4(weight, scale, amax, denominator, interleave=False)


def test_lookup_requires_one_full_table_per_expert():
    codes, decoder = module().pack_nvfp4(*inputs(), interleave=False)
    decoder.table = decoder.table[:1]
    with pytest.raises(ValueError, match="table"):
        decoder(codes)


def test_packing_rejects_bad_amax_and_overflowed_factor():
    weight, scale, _, denominator = inputs()
    for value in [torch.tensor([float("nan"), 1.]), torch.ones(2).half(),
                  torch.tensor([-1., 1.]), torch.tensor([3.4e38, 0.])]:
        with pytest.raises(ValueError):
            module().pack_nvfp4(weight, scale, value, denominator, interleave=False)
    with pytest.raises(ValueError):
        module().pack_nvfp4(weight, scale, torch.tensor([1.e20, 1.]), torch.tensor([1.e-30]), interleave=False)

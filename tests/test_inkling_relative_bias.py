from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def module():
    return import_module("experiments.trace-native-ce-seed11.inkling_relative_bias")


def reference(table):
    q, extent = table.shape[-2:]
    indices = torch.arange(q, device=table.device)
    d = indices[:, None] - indices[None, :]
    gather = d.clamp(0, extent - 1).expand(*table.shape[:2], -1, -1)
    bias = table.gather(-1, gather)
    return bias.masked_fill((d < 0) | (d >= extent), 0.0)


def bits(tensor):
    return tensor.detach().contiguous().view(torch.uint8)


@pytest.mark.parametrize("length,extent", [(1, 1), (5, 1), (5, 3), (4, 4), (3, 8), (17, 11)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_inverse_read_matches_relative_bias_and_gradients(length, extent, dtype):
    m = module()
    torch.manual_seed(45)
    raw = torch.randn(2, length, 3, extent, dtype=dtype)
    raw[0, 0, 0, 0] = -0.0
    table = raw.transpose(1, 2).requires_grad_()
    ref, obs = reference(table), m.RelativeBias.apply(table)
    assert torch.equal(bits(obs), bits(ref)) and obs.stride() == ref.stride()
    for kind in ("normal", "sum", "noncontiguous"):
        go = torch.randn_like(ref)
        if kind == "sum":
            go = torch.ones(1, dtype=dtype).expand_as(obs)
        else:
            go[1, 1, 0, 0] = -0.0
        if kind == "noncontiguous":
            go = go.transpose(-1, -2)
        reference_grad, = torch.autograd.grad(ref, table, go, retain_graph=True)
        observed_grad, = torch.autograd.grad(obs, table, go, retain_graph=True)
        assert torch.equal(bits(observed_grad), bits(reference_grad))
        assert observed_grad.stride() == reference_grad.stride()


def test_unmarked_or_cached_distance_keeps_original_bias_forward(monkeypatch):
    m = module()
    marker = object()
    stub = SimpleNamespace(forward=lambda *args, **kw: marker)
    distance = torch.arange(4)[:, None] - torch.arange(4)[None, :]
    with m.bias_context([stub], SimpleNamespace(get_relative_distance=lambda *a, **kw: distance)):
        assert stub.forward(None, distance, None) is marker
    assert stub.forward(None, distance, None) is marker


def test_marked_distance_matches_native_parameters_and_respects_cache():
    m = module()
    torch.manual_seed(113)
    layer = SimpleNamespace(linear=torch.nn.Linear(7, 3 * 4), num_heads=3, rel_extent=4,
                            norm=lambda x, p: x, proj=torch.nn.Parameter(torch.randn(4, 4)))
    layer.forward = lambda h, d, p: reference((layer.linear(h).view(2, 7, 3, 4) @ layer.proj).transpose(1, 2))

    def distance(embeds, cache, sliding):
        indices = torch.arange(embeds.size(1))
        return indices[:, None] - indices[None, :]

    modeling = SimpleNamespace(get_relative_distance=distance)
    inputs = torch.randn(2, 7, 7, requires_grad=True)
    args = (inputs, layer.linear.weight, layer.linear.bias, layer.proj)
    native = layer.forward(inputs, distance(inputs, None, False), None)
    with m.bias_context([layer], modeling) as counts:
        obs = layer.forward(inputs, modeling.get_relative_distance(inputs, None, True), None)
        cached = layer.forward(inputs, modeling.get_relative_distance(inputs, object(), False), None)
    assert modeling.get_relative_distance is distance
    assert counts == {"optimized": 1, "fallback": 1}
    assert torch.equal(native, obs) and torch.equal(native, cached)
    for a, b in zip(torch.autograd.grad(native.sum(), args), torch.autograd.grad(obs.sum(), args), strict=True):
        assert torch.equal(bits(a), bits(b))

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from looplora.backends import Target
from looplora.shared_loop.penalty import Penalty
from looplora.training import AdapterBank, METHODS


def _module(width, output, rank=2):
    layer = nn.Module()
    layer.a = nn.Parameter(torch.randn(rank, width))
    layer.b0 = nn.Parameter(torch.randn(output, rank))
    layer.b1 = nn.Parameter(torch.randn(output, rank))
    return layer


@torch.no_grad()
def _setup(host, shared=True, dtype=torch.float32, committed=2):
    torch.manual_seed(53)
    sizes = {"q": 5, "v": 3, "q2": 5}
    layers = {key: _module(7, out).to(dtype) for key, out in sizes.items()} if shared else {}
    bank = None
    if host:
        model = nn.ModuleDict({key: nn.Linear(7, out, bias=False, dtype=torch.bfloat16)
                               for key, out in sizes.items()})
        backend = SimpleNamespace(model=model, targets=lambda: [Target(k, model, k) for k in sizes])
        bank = AdapterBank(backend, METHODS[host], 3, 2.)
        # Two nonorthogonal, unequal committed updates exercise all internal cross terms.
        for stage in range(committed + 1):
            covariance = {}
            for key in sizes:
                x = torch.randn(7, 7)
                covariance[key] = x @ x.T
            if stage == committed:
                covariance["v"].zero_()  # InfLoRA may have no available direction on one projection.
            bank.start_task(2, covariances=covariance)
            if stage < committed:
                for p in model.parameters():
                    if p.requires_grad:
                        p.add_(torch.randn_like(p))
                bank.finish_task()
        if dtype == torch.float64:
            model.double()
    moments = {key: torch.tensor(values, dtype=dtype) for key, values in
               zip(sizes, ([2., .8, 1.], [.5, -.2, 1.2], [1.1, .15, .3]), strict=True)}
    params = [p for layer in layers.values() for p in layer.parameters()]
    if bank:
        params += [p for p in bank.backend.model.parameters() if p.requires_grad]
    return layers, bank, moments, params


def _dense(layers, bank, key):
    """Explicit FP64 physical maps independent of the factor implementation."""
    h = 0
    if bank:
        host = bank.layers[key]
        if bank.method.adapter == "inflora":
            h = sum(b.double() @ a.double() for a, b in host.updates)
            if host.output_factor is not None:
                h = h + host.output_factor.double() @ host.input_factor.double()
        else:
            branches = host.parts["all"].branches
            for i, branch in enumerate(branches):
                direction = branch.b.double() @ branch.a.double()
                if bank.method.adapter == "sd_lora":
                    if i == len(branches) - 1:
                        direction = direction / direction.norm()
                    direction = direction * branch.c.double()
                h = h + direction
    if not layers:
        return h, torch.zeros_like(h)
    layer = layers[key]
    return h + layer.b0.double() @ layer.a.double(), layer.b1.double() @ layer.a.double()


def _reference(layers, bank, moments, entry, mode):
    terms = []
    for key, (t0, t1) in entry.items():
        g00, g01, g11 = moments[key].double()
        g = torch.stack([g00, g01, g01, g11]).view(2, 2)
        g += torch.eye(2, dtype=g.dtype) * (g.trace() * .0005)
        if mode == "block":
            g = g.diag().diag()
        m = g[0, 0] * t0.square().sum() + g[1, 1] * t1.square().sum()
        if m > 0:
            u, v = _dense(layers, bank, key)
            j = torch.cat((u - t0, v - t1), dim=1)
            covariance = torch.kron(g, torch.eye(t0.shape[1], dtype=g.dtype))
            terms.append((j @ covariance @ j.T).trace() / m)
    return torch.stack(terms).mean()


@pytest.mark.parametrize("host,shared", [(None, True), ("lora", True), ("sd_lora", True),
                                         ("inflora", True), ("lora", False), ("sd_lora", False),
                                         ("inflora", False)])
@pytest.mark.parametrize("mode", ["joint", "block"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_value_and_each_gradient_match_explicit_joint_covariance(host, shared, mode, dtype):
    layers, bank, moments, params = _setup(host, shared, dtype)
    with torch.no_grad():
        entry = {key: _dense(layers, bank, key) for key in moments}
    penalty = Penalty(layers, bank, moments, mode)
    initial = penalty()
    assert initial == 0
    assert all(torch.count_nonzero(g) == 0 for g in torch.autograd.grad(initial, params))
    with torch.no_grad():
        for p in params:
            p.add_(torch.randn_like(p) * .17)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = penalty()
    assert actual.dtype == dtype
    expected = _reference(layers, bank, moments, entry, mode)
    tolerance = dict(rtol=1e-9, atol=1e-12) if dtype == torch.float64 else dict(rtol=3e-5, atol=2e-7)
    torch.testing.assert_close(actual.double(), expected, **tolerance)
    for a, b in zip(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params), strict=True):
        torch.testing.assert_close(a, b, **tolerance)
    diagnostics = penalty.diagnostics()
    json.dumps(diagnostics, allow_nan=False)
    assert diagnostics["penalty"] == pytest.approx(expected.item(), rel=1e-5)
    assert diagnostics["active"] == len(moments)
    assert diagnostics["skipped"] == 0
    assert diagnostics["joint"] == pytest.approx(diagnostics["block"] + diagnostics["cross"])
    if host == "sd_lora":
        for branches in zip(*(part.branches for part in bank.parts()), strict=True):
            assert all(b.c is branches[0].c for b in branches)
        assert all(not b.a.requires_grad and not b.b.requires_grad for p in bank.parts() for b in p.branches[:-1])


def test_sd_direction_and_shared_amplitudes_match_centered_difference():
    layers, bank, moments, params = _setup("sd_lora", dtype=torch.float64)
    penalty = Penalty(layers, bank, moments)
    with torch.no_grad():
        for p in params:
            p.add_(.2 * torch.randn_like(p))
    grads = torch.autograd.grad(penalty(), params)
    eps = 1e-5
    with torch.no_grad():
        for p, grad in zip(params, grads, strict=True):
            direction = torch.randn_like(p)
            original = p.clone()
            p.copy_(original + eps * direction)
            plus = penalty()
            p.copy_(original - eps * direction)
            minus = penalty()
            p.copy_(original)
            torch.testing.assert_close((plus - minus) / (2 * eps), (grad * direction).sum(),
                                       rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("change", ["old_amplitude", "new_direction", "shared_module"])
def test_sd_isolated_displacements_reach_all_coupled_parameters(change):
    layers, bank, moments, params = _setup("sd_lora", dtype=torch.float64)
    penalty = Penalty(layers, bank, moments)
    with torch.no_grad():
        entry = {key: _dense(layers, bank, key) for key in layers}
        old, _, new = bank.parts()[0].branches
        assert new.c == 0
        if change == "old_amplitude":
            old.c.add_(.3)
        elif change == "new_direction":
            new.c.add_(.4)
            new.b.add_(torch.randn_like(new.b))
        else:
            layers["q"].b1.add_(.1)
    expected = _reference(layers, bank, moments, entry, "joint")
    actual = penalty()
    assert actual > 0
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)
    for a, b in zip(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mode", ["joint", "free"])
@pytest.mark.parametrize("committed,with_history,index", [(0, False, 0), (2, False, 0),
                                                         (2, True, 0), (2, True, -1)])
def test_sd_amplitudes_must_be_shared_even_across_different_projection_shapes(mode, committed, with_history, index):
    layers, bank, moments, _ = _setup("sd_lora", committed=committed)
    branch = bank.layers["v"].parts["all"].branches[index]
    branch.c = nn.Parameter(branch.c.detach().clone())
    with pytest.raises(ValueError, match="amplitudes"):
        Penalty(layers, bank, moments if with_history else {}, mode)


@pytest.mark.parametrize("host,shared", [(None, True), ("lora", False), ("sd_lora", True), ("inflora", False)])
def test_free_and_empty_history_are_device_local_zeros(host, shared):
    layers, bank, moments, params = _setup(host, shared)
    for penalty in (Penalty(layers, bank, {}), Penalty(layers, bank, moments, "free")):
        with torch.no_grad():
            params[0].add_(1)
        loss = penalty()
        assert loss.ndim == 0 and loss == 0 and loss.device == params[0].device
        assert loss.dtype == torch.float32 and not loss.requires_grad
        assert penalty.diagnostics()["penalty"] == 0


def test_skip_empty_projections_and_freeze_raw_moments_at_entry():
    layers, bank, moments, _ = _setup(None)
    moments["v"].zero_()
    with torch.no_grad():
        layers["q2"].b0.zero_()
        layers["q2"].b1.zero_()
    penalty = Penalty(layers, bank, moments)
    diagnostics = penalty.diagnostics()
    assert diagnostics["active"] == 1 and diagnostics["skipped"] == 2
    assert set(diagnostics["zero_denominators"]) == {"q2", "v"}
    with torch.no_grad():
        for layer in layers.values():
            layer.b0.add_(1.)
            layer.b1.sub_(1.)
    before = penalty().detach()
    assert before > 0
    moments["q"].zero_()
    torch.testing.assert_close(penalty(), before)
    empty = Penalty(layers, bank, {k: torch.zeros(3) for k in layers})
    assert empty() == 0
    assert empty.diagnostics()["active"] == 0


@pytest.mark.parametrize("correlation", [0., 1., -1.])
def test_joint_and_block_have_identical_denominators_and_include_damping(correlation):
    layer = _module(1, 1, 1).double()
    with torch.no_grad():
        layer.a.fill_(1)
        layer.b0.fill_(1)
        layer.b1.fill_(-1)
    moments = {"q": torch.tensor([1., correlation, 1.])}
    joint, block = [Penalty({"q": layer}, None, moments, mode) for mode in ("joint", "block")]
    with torch.no_grad():
        layer.b0.add_(1.)
        layer.b1.sub_(1.)
    assert joint.diagnostics()["min_denominator"] == block.diagnostics()["min_denominator"]
    assert block().item() == pytest.approx(1.)
    assert joint().item() == pytest.approx(1. - correlation / 1.001, rel=1e-9)


def test_host_and_module_can_cancel_in_the_same_physical_map():
    layers, bank, moments, params = _setup("lora", dtype=torch.float64)
    with torch.no_grad():
        for key, layer in layers.items():
            layer.a.copy_(bank.layers[key].parts["all"].branches[0].a)
    penalty = Penalty(layers, bank, moments)
    with torch.no_grad():
        for key, layer in layers.items():
            branch = bank.layers[key].parts["all"].branches[0]
            change = torch.randn_like(branch.b)
            layer.b0.add_(change)
            branch.b.sub_(change)
            layer.a.mul_(2.)
            layer.b0.div_(2.)
            layer.b1.div_(2.)
    loss = penalty()
    assert abs(loss.item()) < 1e-12
    assert all(g.abs().max() < 1e-12 for g in torch.autograd.grad(loss, params))


def test_invalid_history_and_mismatch_rejected():
    layers, bank, moments, _ = _setup("lora")
    with pytest.raises(ValueError):
        Penalty(layers, bank, moments, "diagonal")
    with pytest.raises(ValueError):
        Penalty(layers, bank, {"q": moments["q"]})
    with pytest.raises(ValueError):
        Penalty({"q": layers["q"]}, bank, moments)
    for invalid in ([1., 1.], [0., 1., 0.], [1., 0., -1.], [1., float("nan"), 1.]):
        with pytest.raises(ValueError):
            Penalty(layers, bank, moments | {"q": torch.tensor(invalid)})


@pytest.mark.parametrize("residual", [0., 1e-4])
def test_skip_only_exactly_cancelled_physical_entry(residual):
    layers, bank, moments, _ = _setup("lora")
    with torch.no_grad():
        for key, layer in layers.items():
            branch = bank.layers[key].parts["all"].branches[0]
            layer.a.copy_(branch.a)
            layer.b0.copy_(-branch.b + residual)
            layer.b1.zero_()
        entry = {key: _dense(layers, bank, key) for key in layers}
    penalty = Penalty(layers, bank, moments)
    with torch.no_grad():
        for layer in layers.values():
            layer.b0.add_(1e-5)
    if residual:
        assert penalty.diagnostics()["active"] == len(layers)
        expected = _reference(layers, bank, moments, entry, "joint")
        torch.testing.assert_close(penalty().double(), expected, rtol=5e-5, atol=1e-8)
    else:
        assert penalty.diagnostics()["skipped"] == len(layers)
        assert penalty() == 0


def test_batched_low_rank_step_does_not_read_device_scalars_or_build_dense_maps():
    class TraceProducts(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.products = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            out = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
                self.products.append(tuple(out.shape))
            return out

    layers = {str(i): _module(37, 41, 3) for i in range(4)}
    penalty = Penalty(layers, None, {k: torch.tensor([2., -.4, 1.]) for k in layers})
    with torch.no_grad():
        layers["0"].a.add_(1e-5)
    with TraceProducts() as trace:
        loss = penalty()
        loss.backward()
    assert loss > 0
    assert trace.products and all(len(s) == 3 and s[0] == len(layers) for s in trace.products)
    assert all(min(s[-2:]) < 37 for s in trace.products)

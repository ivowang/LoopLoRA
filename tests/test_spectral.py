import pytest
import torch

from looplora.adapters import AdaptedLinear, Basis
from looplora.spectral import SpectralAdapter


def _part(order="descending"):
    return SpectralAdapter(10, 12, Basis("independent", 4, continuation="zero"),
                           device="cpu", order=order)


def _warm(part):
    part.start_task(8)
    with torch.no_grad():
        part.active.b.normal_()
    return part.active.b @ part.active.a


@pytest.mark.parametrize("order", ["descending", "ascending", "free"])
def test_exact_svd_switch_and_hard_band_routing(order):
    torch.manual_seed(1)
    part = _part(order)
    warm = _warm(part)
    inputs = torch.eye(10)
    original_parameters = tuple(part.active.parameters())
    part.begin_spectral()
    assert all(a is b for a, b in zip(original_parameters, part.active.parameters()))
    for step in range(1, 5):
        torch.testing.assert_close(part(inputs, step).T, warm)
    u, s, vh = torch.linalg.svd(warm, full_matrices=False)
    if order == "ascending":
        chosen = torch.arange(7, -1, -1)
    else:
        chosen = torch.arange(8)
    part.set_transition(0.35)
    effective = torch.stack([part(inputs, step).T for step in range(1, 5)])
    torch.testing.assert_close(effective.mean(dim=0), warm)
    part.set_transition(1)
    expected = []
    for step, group in enumerate(chosen.split(2), 1):
        band = (u[:, group] * (4 * s[group])) @ vh[group]
        torch.testing.assert_close(part(inputs, step).T, band, atol=5e-6, rtol=1e-5)
        expected.append(band.norm())
    torch.testing.assert_close(torch.tensor(part.phase_norms()), torch.stack(expected))
    assert part(inputs, 5).count_nonzero() == 0


@pytest.mark.parametrize("order", ["ascending", "descending", "free"])
def test_project_parameters_uses_isotonic_projection_and_orthogonal_factors(order):
    part = _part(order)
    _warm(part)
    part.begin_spectral()
    branch = part.active
    sigma = torch.tensor([-3., 3., 1., 2., 5., 4., 8., 7.])
    if order == "descending":
        sigma = sigma.flip(0)
    with torch.no_grad():
        branch.sigma.copy_(sigma)
        branch.a.add_(torch.randn_like(branch.a) * 0.03)
        branch.b.add_(torch.randn_like(branch.b) * 0.03)
    a, b = branch.a.detach().clone(), branch.b.detach().clone()
    part.project_parameters()
    if order == "free":
        torch.testing.assert_close(branch.sigma, sigma)
        torch.testing.assert_close(branch.a, a)
        torch.testing.assert_close(branch.b, b)
        return
    expected = torch.tensor([0., 2., 2., 2., 4.5, 4.5, 7.5, 7.5])
    torch.testing.assert_close(branch.sigma, expected if order == "ascending" else expected.flip(0))
    torch.testing.assert_close(branch.a @ branch.a.T, torch.eye(8))
    torch.testing.assert_close(branch.b.T @ branch.b, torch.eye(8))


def test_projected_update_only_uses_branches_after_anchor_and_is_differentiable():
    part = _part()
    _warm(part)
    part.begin_spectral()
    part.set_transition(1)
    part(torch.eye(10), 2).square().sum().backward()
    assert part.active.sigma.grad is not None
    part.finish_task()
    assert all(parameter.grad is None for parameter in part.branches[0].parameters())
    frozen = [x.detach().clone() for x in part.branches[0].parameters()]
    newest = _warm(part)
    columns = torch.randn(10, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        projected = part.update_on(columns, step=2, after=1)
    assert projected.dtype == torch.float32
    torch.testing.assert_close(projected, newest @ columns)
    expected_total = part(columns.T, 2).T
    torch.testing.assert_close(part.update_on(columns, step=2, after=0), expected_total)
    assert part.update_on(columns, step=2, after=2).count_nonzero() == 0
    assert part.update_on(columns, step=5, after=0).count_nonzero() == 0
    projected.square().sum().backward()
    assert part.active.b.grad.norm() > 0
    for parameter, before in zip(part.branches[0].parameters(), frozen):
        assert not parameter.requires_grad
        assert parameter.grad is None
        torch.testing.assert_close(parameter, before)


def test_output_probe_uses_shared_projection_and_keeps_tail_zero():
    part = _part()
    part.prepare_output_probe(5, generator=torch.Generator().manual_seed(42))
    assert part.probe.shape == (4, 5, 10)
    inputs, observer = torch.randn(3, 10), torch.randn(3, 12)
    assert part(inputs, 2).count_nonzero() == part(inputs, 5).count_nonzero() == 0
    loss = (part(inputs, 2) * observer).sum() + (part(inputs, 4) * observer).sum()
    grad, = torch.autograd.grad(loss, part.probe)
    expected = part.probe_outputs.T @ observer.T @ inputs
    torch.testing.assert_close(grad[1], expected)
    torch.testing.assert_close(grad[3], expected)
    assert grad[[0, 2]].count_nonzero() == 0
    part.clear_probe()
    assert part.probe is None


def test_folded_bf16_adapted_linear_preserves_history_tail_and_mask():
    torch.manual_seed(9)
    step = 1
    mask = torch.tensor([True, False])
    base = torch.nn.Linear(10, 12, dtype=torch.bfloat16)
    layer = AdaptedLinear(base, Basis("independent", 4, continuation="zero"),
                          lambda: step, read_mask=lambda: mask, part_type=SpectralAdapter)
    part = layer.parts["all"]
    x = torch.randn(2, 3, 10).bfloat16()
    _warm(part)
    part.finish_task()
    historical = {t: base(x) + part(x, t) for t in range(1, 6)}
    _warm(part)
    part.finish_task()
    prior = {}
    for step in range(1, 6):
        prior[step] = layer(x)
        assert prior[step].dtype == x.dtype
        torch.testing.assert_close(prior[step][1], historical[step][1], rtol=0, atol=0)
    assert not torch.equal(prior[1][0], historical[1][0])
    torch.testing.assert_close(prior[5], base(x), rtol=0, atol=0)
    layer.set_folded(True)
    for step in range(1, 6):
        torch.testing.assert_close(layer(x), prior[step], rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(layer(x.float()), base(x.float()), rtol=0, atol=0)
    assert part.active is None


def test_export_restore_preserves_frozen_history_and_active_transition():
    part = _part("ascending")
    _warm(part)
    part.finish_task()
    part.history.append({"basis": torch.randn(40, 3, dtype=torch.float64),
                         "values": torch.tensor([7., 4., 1.]), "trace": 16.})
    _warm(part)
    part.begin_spectral()
    part.set_transition(0.35)
    part.prepare_output_probe(2, generator=torch.Generator().manual_seed(1))
    part.set_folded(True)
    payload = part.export()
    restored = _part("ascending")
    restored.restore(payload)
    assert restored._folded is None and restored.probe is None
    assert restored.active is restored.branches[1]
    assert all(not p.requires_grad for p in restored.branches[0].parameters())
    assert all(p.requires_grad for p in restored.active.parameters())
    inputs = torch.randn(2, 10)
    for step in range(1, 6):
        torch.testing.assert_close(restored(inputs, step), part(inputs, step), rtol=0, atol=0)
    assert restored.history[0]["trace"] == 16.
    for name in ("basis", "values"):
        torch.testing.assert_close(restored.history[0][name], part.history[0][name], rtol=0, atol=0)
        assert restored.history[0][name].data_ptr() != part.history[0][name].data_ptr()

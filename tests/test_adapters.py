import math

import pytest
import torch

from looplora.adapters import AdaptedLinear, Basis, ProjectionAdapter, uniform_gram


def test_endpoint_basis_uses_absolute_depth():
    basis = Basis("exponential", train_depth=4, half_life=2)
    assert basis.weights(1) == (1.0, 0.0)
    assert basis.weights(3) == (0.5, 0.5)
    assert basis.weights(9) == (0.0625, 0.9375)
    assert Basis("independent", train_depth=4).weights(8) == (0., 0., 0., 1.)


def test_stage_start_normalization_and_fold_preserve_output():
    torch.manual_seed(3)
    step = 1
    base = torch.nn.Linear(5, 7)
    layer = AdaptedLinear(base, Basis("exponential", 4), lambda: step, (("q", 0, 3), ("v", 5, 7)))
    layer.start_task(2)
    x = torch.randn(2, 4, 5)
    torch.testing.assert_close(layer(x), base(x))
    with torch.no_grad():
        for p in layer.parts.values():
            p.branches[0].b.normal_()
            p.branches[0].c.copy_(torch.tensor([2., -1.]))
    before = {}
    for step in (1, 2, 4, 9):
        before[step] = layer(x).detach()
    layer.finish_task()
    for step in before:
        torch.testing.assert_close(layer(x), before[step])
    torch.testing.assert_close(layer(x)[..., 3:5], base(x)[..., 3:5])
    layer.set_folded(True)
    for step in before:
        torch.testing.assert_close(layer(x), before[step], atol=4e-6, rtol=1e-5)
    layer.set_folded(False)
    layer.start_task(2)
    for step in before:
        torch.testing.assert_close(layer(x), before[step])
    assert not layer.parts["q"].branches[0].a.requires_grad
    assert layer.parts["q"].branches[0].c.requires_grad


def test_history_quadratic_includes_new_direction_and_restores_checkpoint():
    torch.manual_seed(11)
    p = ProjectionAdapter(6, 4, Basis("exponential", 4), device="cpu")
    references, grams = [], []
    for _ in range(2):
        p.start_task(2)
        with torch.no_grad():
            p.branches[-1].b.normal_()
            p.branches[-1].c.normal_()
        p.finish_task()
        weight = torch.randn(2, 2)
        gram = weight.T @ weight
        references.append(p.dense_endpoints().detach().clone())
        grams.append(gram)
        p.observe(gram)
    p.start_task(2)
    with torch.no_grad():
        p.branches[-1].b.normal_()
    weights = p.dense_endpoints()
    expected = sum(torch.einsum("mn,mij,nij->", g, weights - z, weights - z)
                   for z, g in zip(references, grams))
    torch.testing.assert_close(p.penalty(), expected, atol=1e-4, rtol=1e-5)
    p.penalty().backward()
    assert p.branches[-1].b.grad.norm() > 0
    restored = ProjectionAdapter(6, 4, p.basis, device="cpu")
    restored.restore(p.export())
    torch.testing.assert_close(restored.dense_endpoints(), weights)
    torch.testing.assert_close(restored.penalty(), expected, atol=1e-4, rtol=1e-5)


def test_projected_score_gram_matches_autograd():
    torch.manual_seed(52)
    part = ProjectionAdapter(3, 2, Basis("exponential", 4), device="cpu")
    part.prepare_probe(3)
    x = torch.randn(3, 3)
    observer = torch.randn(3, 2)
    signal = (part(x, 1) * observer).sum()
    grad, = torch.autograd.grad(signal, [part.probe])
    expected = (observer.T @ x @ part.probe_inputs.T).square().sum() / 3
    torch.testing.assert_close(grad[0].square().sum() / 3, expected)
    assert grad[1].count_nonzero() == 0
    part.clear_probe()
    assert part.probe is None


def test_matched_uniform_gram_matches_mean_penalty_in_time_rms():
    basis = Basis("exponential", train_depth=4)
    phi = torch.tensor([basis.weights(t) for t in range(1, 5)])
    q = phi.T @ phi / 4
    g = torch.tensor([[2., -0.1], [-0.1, 0.3]])
    uniform = uniform_gram(g, basis)
    assert math.isclose(float(torch.trace(torch.linalg.solve(q, g))),
                        float(torch.trace(torch.linalg.solve(q, uniform))), rel_tol=1e-6)
    torch.testing.assert_close(uniform / uniform[0, 0], q / q[0, 0])


def test_independent_loops_match_total_rank_and_continue_last_step():
    p = ProjectionAdapter(4, 3, Basis("independent", 4), device="cpu")
    p.start_task(8)
    assert [branch.a.shape[0] for branch in p.branches] == [2] * 4
    with torch.no_grad():
        for index, branch in enumerate(p.branches):
            branch.b.fill_(index + 1)
    x = torch.randn(2, 4)
    torch.testing.assert_close(p(x, 8), p(x, 4))
    assert not torch.allclose(p(x, 3), p(x, 4))
    with pytest.raises(ValueError, match="rank"):
        p.start_task(2)

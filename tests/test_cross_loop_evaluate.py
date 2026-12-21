from importlib import import_module

import numpy as np
import torch

pkg = "experiments.cross-loop-prediction-seed11"
e = import_module(pkg + ".evaluate")


def test_kl_grid_first_crossing_only_and_no_extrapolation():
    assert e.crossing([0.0, 0.12, 0.02, 0.3], 0.06, (0.0, 0.5, 0.7, 1.0)) == (0, 0.25)
    assert e.crossing([0.0, 0.012, 0.02, 0.03], 0.06, (0.0, 0.5, 0.7, 1.0)) is None


def test_heldout_foil_unseen_despite_skewed_task_sizes():
    task = np.array([0] * 12 + [1] * 8 + [2] * 4)
    fold = e.folds_for([f"id{i}" for i in range(24)], task)
    assert (np.bincount(fold) == 6).all()
    fake = np.array([1.0] * 12 + [3.0] * 8 + [5000.0] * 4)
    fake[fold == 2] = 1000.0
    assert e.cost(fake, task, fold, 2) == 2.0
    assert e.cost(fake, task, fold, 3) > 2.0
    grid = np.array([np.zeros(24), 0.001 * fake, 0.01 * fake])

    def silent(alpha, selected):
        assert 2 not in selected
        return alpha * alpha * fake

    match = e.choose(grid, task, fold, 2, silent, (0.0, 0.03, 0.1))
    assert 0.06 < match["alpha"] < 0.08
    np.testing.assert_allclose(match["achieved"], match["alpha"] ** 2 * 2, rtol=1e-14)
    assert 1 <= len(match["trials"]) <= 5


def test_hook_previous_states_reset_per_forward_and_align():
    from types import SimpleNamespace
    from unittest.mock import patch

    proj = torch.nn.Linear(3, 3, bias=False)
    be = SimpleNamespace(step=None)
    spec = {"q": (torch.eye(3), torch.eye(3), torch.eye(3), False)}
    a, b, c = torch.randn(3, 4, 3)
    for h in (a, c):
        ref = proj(h)
        with patch.object(e.directions, "linears", return_value={"q": proj}), e.inject(be, spec, 0.4, 3):
            be.step = 1
            torch.testing.assert_close(proj(h), ref)
            be.step = 2
            torch.testing.assert_close(proj(b), torch.nn.functional.linear(b, proj.weight) + 0.4 * (b - h))
            be.step = 3
            torch.testing.assert_close(proj(c), torch.nn.functional.linear(c, proj.weight) + 0.4 * (c - b))


def test_same_token_energy_matches_explicit_residual():
    torch.manual_seed(42)
    z = torch.randn(2, 3, 4, 5, 8)
    mask = torch.arange(5)[None, :] < torch.tensor([1, 2, 5, 3])[:, None]
    stats = e.regional_grams(z, mask)
    r = torch.randn(2, 8, 8)
    x = z[:, :-1]
    y = z[:, 1:]
    err = (y - x @ r[:, None, None].mT).square().sum(-1)
    expected = (err * mask).sum(-1) / mask.sum(-1)
    torch.testing.assert_close(e.energies(stats, r), expected, atol=1e-4, rtol=1e-5)


def test_small_differences_keep_nonzero_energy():
    torch.manual_seed(75)
    u = torch.randn(2, 1, 2, 2048, 8, dtype=torch.double)
    v = u + torch.randn_like(u) * 1.0e-4
    mask = torch.ones(2, 2048, dtype=torch.bool)
    cov = e.regional_grams(torch.cat([u, v], dim=1), mask)
    expected = (v - u).square().sum(-1).mean(-1)
    torch.testing.assert_close(
        e.energies(cov, torch.eye(8, dtype=u.dtype).expand(2, 8, 8)), expected, rtol=1e-5, atol=1e-12
    )

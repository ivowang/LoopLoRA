from importlib import import_module

import numpy as np
import torch

pkg = "experiments.cross-loop-prediction-seed11"
m = import_module(pkg + ".mechanism")


def test_regression_orientation_projection_and_solve():
    torch.manual_seed(234)
    u = torch.randn(2, 150, 7, dtype=torch.double)
    v = u @ torch.randn(2, 7, 7, dtype=torch.double)
    a = torch.randn(2, 4, 7, dtype=torch.double)
    mm, pm, pp = [x.mT @ y / 150 for x, y in ((u, u), (v, u), (v, v))]
    s = m.compress(mm, pm, 3)
    V = s["v"]
    assert torch.allclose(V.mT @ V, torch.eye(3, dtype=torch.double))
    C = (V * s["e"].unsqueeze(-2)) @ V.mT + s["nu"][:, None, None] * (torch.eye(7) - V @ V.mT)
    x, y = m.reduced(a, s)
    torch.testing.assert_close(x, a @ C @ a.mT)
    torch.testing.assert_close(y, a @ pm @ V @ V.mT @ a.mT)
    q = u @ a.mT
    p = v @ a.mT
    r = m.solve(a @ mm @ a.mT, a @ pm @ a.mT, ridge=0.0)
    torch.testing.assert_close(q @ r.mT, q @ torch.linalg.lstsq(q, p).solution)
    eps = x.diagonal(dim1=1, dim2=2).mean(-1) * 1e-3
    torch.testing.assert_close(m.solve(x, y), y @ torch.linalg.inv(x + eps[:, None, None] * torch.eye(4)))
    assert torch.autograd.gradcheck(lambda b: m.solve(*m.reduced(b, s)), (a.requires_grad_(),))


def test_permutations_keep_regions_samples_offsets_and_marginals():
    rows = [("X", 4, 2), ("B", 4, 2), ("C", 4, 2), ("A", 4, 2)]
    maps, audit = m.derangements(rows, 3, "trace-3")
    assert maps.shape == (3, 4, 24)
    assert len(audit) == 12 and audit[0]["fixed"] == 0
    for ps in maps:
        for p in ps:
            assert sorted(p.tolist()) == list(range(24))
            assert np.all(p != np.arange(24))
            assert np.array_equal(p % 6 >= 4, np.arange(24) % 6 >= 4)
    assert np.array_equal(maps, m.derangements(rows, 3, "trace-3")[0])
    _, audit = m.derangements([("X", 5, 1)], 1, "one")
    assert audit[0]["fixed"] == 1


def test_scalar_prediction_and_observation_only():
    h = torch.tensor([[[1.0]], [[-1.0]]])
    x = torch.ones_like(h)
    a = b = r = torch.eye(1)
    out = torch.full_like(h, 3.0)
    before, state = m.action(h, out, (a, b, r, False), None, 1.0)
    assert torch.equal(before, out)
    now, _ = m.action(x, out, (a, b, r, False), state, 1.0)
    torch.testing.assert_close(now.flatten(), torch.tensor([3.0, 5.0]))
    assert torch.equal(m.action(x, out, (a, b, r, False), state, 0.0)[0], out)
    assert torch.equal(m.action(x, out, (a, b, r, True), None, 1.0)[0], out + 1)
    assert torch.equal(m.action(x, out, (a, b, r * 0, False), state, 1.0)[0], out + 1)


def test_collect_multiple_batches_permutation_matches_explicit_matrices():

    history = import_module(pkg + ".history")
    rows = [("a", 4, 1), ("b", 3, 2), ("c", 4, 2)]
    xs = torch.randn(2, 3, 16, 6, generator=torch.Generator().manual_seed(71))
    p, _ = m.derangements(rows, 2, "cpu")

    # Exact simulation with ragged groups concatenated in production order.
    def replay(accept):
        for lo, hi in [(0, 5), (5, 16)]:
            accept(lo, hi, xs[:, :, lo:hi])

    s, c = history.moments(replay, p, 2, 6, "cpu", q=3)
    u, v = xs[:, :-1].flatten(1, 2), xs[:, 1:].flatten(1, 2)
    torch.testing.assert_close(c["mm"], u.mT @ u / 32)
    torch.testing.assert_close(c["pm"], v.mT @ u / 32)
    torch.testing.assert_close(c["pp"], v.mT @ v / 32)
    torch.testing.assert_close(s["g"], c["pm"] @ s["v"])
    for j in range(4):
        w = torch.cat([xs[:, d, p[d, j]] for d in range(2)], 1)
        torch.testing.assert_close(s[f"shuffle{j + 1}"], v.mT @ w @ s["v"] / 32)

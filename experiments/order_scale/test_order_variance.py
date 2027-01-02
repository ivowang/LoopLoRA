import itertools
import numpy as np
import pytest
from .design import ORDERS, SEEDS
from .order_variance import evaluate, decompose, projection, tables


def test_last_domain_only():
    order = np.array([{"M": -4, "C": 0, "I": 4}[o[-1]] for o in ORDERS])
    y = np.array([50, 48, 52])[:, None] + order
    p = evaluate(y)
    assert len(p) == 4
    for item in p:
        assert item["last"] == item["full"] == 0
        assert item["first"] > 0 and item["first"] < item["none"]
    assert p[-1]["none"] == pytest.approx(np.sqrt(32 / 3))
    r = decompose(y, "last")
    assert len(r) == 8 and all(t["within"] == 0 for t in r)
    assert all(t["total"] == t["between"] for t in r)
    assert evaluate(y[::-1])[-1] == p[-1]


def test_direction_and_manual_leaveout():
    r = np.random.default_rng(501)
    y = r.integers(10, 100, size=(3, 6)).astype(float)
    z = y - y.mean(1)[:, None]
    out = evaluate(y)
    for i, t in enumerate(out[:3]):
        assert t["seed"] == SEEDS[i]
        h = [j for j in range(3) if j != i]
        assert t["full"] == pytest.approx(np.mean((z[h].mean(0) - z[i]) ** 2) ** 0.5)
        for k, v in [("first", 0), ("last", 2)]:
            ref = []
            for j, o in enumerate(ORDERS):
                x = np.mean(
                    [z[q, m] for q in h for m, mv in enumerate(ORDERS) if o[v] == mv[v]]
                )
                ref.append((x - z[i, j]) ** 2)
            assert t[k] == pytest.approx(np.mean(ref) ** 0.5)
    for k in ["first", "last"]:
        u = projection(z, k)
        assert np.allclose(u @ (z - u).T, 0)
        m = decompose(y, k)
        assert all(
            t["within"] + t["between"] == pytest.approx(t["total"], abs=2e-6) for t in m
        )
        avg = np.mean(
            [np.mean(z[i] * z[j]) for i, j in itertools.combinations(range(3), 2)]
        )
        assert m[-1]["total"] == pytest.approx(avg, abs=1e-6)


def test_folds_do_not_floor_effects():
    z = np.array([1, -1, -1])[:, None] * np.arange(6)[None, :]
    d = decompose(50 + z, "first")
    assert d[-1]["total"] < 0
    for x in (z[:1], z[:, 1:], z * np.nan, z + 105):
        with pytest.raises(ValueError):
            evaluate(x)
    with pytest.raises(ValueError):
        decompose(50 + z, "best")


def test_registered_grid():
    from .panels import QuestionPanel, registry, SUITES

    n = len(registry())
    rng = np.random.default_rng(662)
    panels = {
        k: QuestionPanel(
            k, [], [], rng.integers(0, 2, (n, 17)), np.zeros((n, 17)), np.zeros(17)
        )
        for k in SUITES
    }
    f, h = tables(panels)
    assert len(f) == 2 * 8 * 4 and len(h) == 2 * 8 * 2 * 8
    assert all(v["full"] == v["none"] == 0 for v in f if v["readout"] == "A")

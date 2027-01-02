"""Independent decomposition tests on binary decision panels."""

import itertools
import numpy as np
import pytest
from .reproducibility import estimates, reproducibility_tables


def test_equally_many_changes_with_no_net_or_repeated_disagreement():
    a = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 1, 0]], dtype=np.uint8)
    b = np.array([[0, 1, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1]], dtype=np.uint8)
    rows = estimates(a, b)
    assert len(rows) == 4
    t = rows[0]
    assert t["pair"] == "211+307"
    assert t["u"] == 0 and t["matched"] == 50 and t["mean_shift"] == 0
    assert t["between"] == t["within"]
    q = rows[-1]
    assert q["pair"] == "all" and q["matched"] == 50
    assert q["u"] == pytest.approx(50 / 3) and q["same"] == q["u"]


def test_reversal_and_direction():
    a = np.array([[1, 1, 0], [0, 0, 1], [1, 1, 0]])
    b = 1 - a
    z = estimates(a, b)[0]
    assert z["matched"] == 100 and z["u"] == z["lo"] == z["hi"] == -100
    assert z["same"] == 0 and z["opposite"] == 100
    assert z["mean_shift"] == pytest.approx(-100 / 9)
    assert z["heterogeneity"] == pytest.approx(-800 / 9)
    z = estimates(a, a)
    assert all(r["u"] == r["matched"] == r["lo"] == 0 for r in z)


def test_independent_direct_sum_and_strata():
    rng = np.random.default_rng(322)
    a, b = rng.integers(0, 2, (2, 3, 3, 96))
    t = estimates(a, b)
    n = []
    for e, (i, j) in zip(t, itertools.combinations(range(3), 2)):
        dot = np.mean((a[i] - b[i]) * (a[j] - b[j])) * 100
        n.append(dot)
        assert e["u"] == pytest.approx(dot, abs=1e-6)
        assert e["u"] == pytest.approx(e["between"] - e["within"], abs=2e-6)
        assert e["mean_shift"] == pytest.approx(
            100 * np.mean((a[i] - b[i]).mean(1) * (a[j] - b[j]).mean(1)), abs=1e-6
        )
    assert t[-1]["u"] == pytest.approx(np.mean(n), abs=1e-6)
    assert all(e["n"] == 3 * 96 for e in t)
    assert estimates(b, a) == t
    assert t[-1]["lo"] < t[-1]["u"] < t[-1]["hi"]


def test_input_guards():
    a = np.zeros((3, 5))
    for x, y in [
        (a, a + 2),
        (a[:2], a[:2]),
        (a, a[:, :3]),
        (a[:, :0], a[:, :0]),
        (a[:, 0], a[:, 0]),
    ]:
        with pytest.raises(ValueError):
            estimates(x, y)


def test_raw_seed_net_and_matching():
    from .reproducibility import seed_rates

    a = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1]])
    b = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
    results = seed_rates(a, b)
    assert [row["matched"] for row in results] == [100, 0, 50]
    assert [row["net"] for row in results] == [100, 0, -50]


def test_coverage_and_matched_seeds():
    from .panels import registry, QuestionPanel, SUITES
    from .transfer import endpoint_keys, SIZES

    rng = np.random.default_rng(4242)
    n = len(registry())
    p = {
        k: QuestionPanel(
            k, [], [], rng.integers(0, 2, (n, 13)), np.zeros((n, 13)), np.zeros(13)
        )
        for k in SUITES
    }
    y = {k: rng.integers(0, 2, (len(endpoint_keys()), 8)) for k in SIZES}
    r = reproducibility_tables(p, y, y)
    assert len(r) == 4 * 2 * 3 * (3 * 8 + 11)
    assert (
        len(
            [
                z
                for z in r
                if z["pair"] == "all"
                and z["suite"] == "mmlu_pro"
                and z["readout"] == "A"
                and z["budget"] == 192
            ]
        )
        == 6
    )
    assert not any(z["suite"] in SIZES and z["budget"] < 192 for z in r)
    assert len(
        {
            tuple(
                z[k]
                for k in ["pair", "target", "contrast", "suite", "budget", "readout"]
            )
            for z in r
        }
    ) == len(r)

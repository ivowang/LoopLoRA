from itertools import permutations
import numpy as np
import pytest
from .bound import backwards, counts, reversal_bound, summarize, binary_bound


def test_exact():
    for n in range(3, 7):
        m = np.random.default_rng(n).integers(0, 30, size=(n, n))
        np.fill_diagonal(m, 0)
        lower, seq = reversal_bound(m)
        assert lower == min(backwards(m, p) for p in permutations(range(n)))
        assert backwards(m, seq) == lower


def test_cycle():
    m = np.array([[0, 4, 0], [0, 0, 5], [2, 0, 0]])
    assert reversal_bound(m) == (2, (0, 1, 2))
    for bad in [m[:-1], m * 0.25, -m]:
        with pytest.raises(ValueError):
            reversal_bound(bad)


def test_direction():
    g = np.array([0, 2, 1, 2])
    x = np.array([0, 0, 1, 1])
    y = np.array([0, 2, 2, 0])
    obs = counts(3, x, y, g)
    assert obs[0, 2, 1] == 1 and obs[1, 2, 2] == 1
    out = summarize(obs)
    assert out["total"] == 4 and out["changed"] == 3
    assert out["flips"] == 2 and out["net"] == 0
    assert out["a_outside"] == 2
    assert out["a_outside_flips"] == 2
    with pytest.raises(ValueError):
        counts(3, y, g, np.array([0, 1, 3, 1]))


def test_one_shift_is_possible():
    rng = np.random.default_rng(7462)
    x = rng.integers(-2, 3, size=(250, 10))
    b = rng.integers(-1, 2, size=10)
    obs = counts(10, x.argmax(1), (x + b).argmax(1), rng.integers(0, 10, size=len(x)))
    assert summarize(obs)["outside"] == 0
    assert summarize(obs)["outside_flips"] == 0
    assert binary_bound(obs)[0] == 0


def test_binary_outcomes_allow_any_error():
    # Wrong predictions need not identify the wrong letter selected.
    a = np.zeros((3, 3, 4), int)
    a[0, 1, 2] = 5
    a[1, 0, 2] = 6
    assert binary_bound(a)[0] == 0 and summarize(a)["outside_flips"] == 5
    a[2, 0, 2] = 4
    assert binary_bound(a)[0] == 4
    for n in range(3, 7):
        x = np.random.default_rng(n).integers(0, 7, size=(n, n, 4))
        for d in (1, 2):
            np.fill_diagonal(x[:, :, d], 0)
        expected = min(
            backwards(x[:, :, 1], p) + x[p[-1], :, 2].sum()
            for p in permutations(range(n))
        )
        assert binary_bound(x)[0] == expected

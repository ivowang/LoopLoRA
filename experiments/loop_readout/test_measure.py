import numpy as np
import pytest
from .measure import (
    center,
    canonical,
    coordinate,
    state,
    swap,
    comparisons,
    summarize_cross,
    panel_shift,
    choice,
    measure,
)


def toy(n=8, k=10):
    c = np.zeros((n, k))
    c[:, 4] = 2
    vals = np.array([np.stack([np.roll(row, i) for i in range(k)]) for row in c])
    return vals, np.full(n, 4)


def test_center():
    a, g = toy()
    b = np.arange(10)
    z = center(a + b)
    assert np.allclose(z.mean(-1), 0)
    assert np.allclose(canonical(z), canonical(center(a)))
    assert np.all(canonical(z).argmax(-1) == g)
    assert np.allclose(z.mean(1), b - b.mean())
    assert np.array_equal(
        coordinate(g), np.tile([4, 5, 6, 7, 8, 9, 0, 1, 2, 3], (8, 1))
    )


def test_exchange():
    a, g = toy()
    b = np.zeros(10)
    b[0] = 3
    truth = g[2:]
    x, y = state(a + b, 2), state(2 * a, 2)
    assert np.array_equal(choice(swap(x, x)), choice(x.z))
    assert np.allclose(swap(x, y), y.z / y.s)
    assert np.allclose(swap(y, x), x.z / x.s)
    stats = measure(x, truth)
    assert np.allclose(stats["hit"], 0.1)
    assert np.allclose(stats["first"], 1)
    assert np.allclose(stats["canonical_hit"], 1)
    results, d = comparisons(x, y, y, truth)
    assert np.allclose(results["gap"], -0.9) and np.allclose(results["offset"], -0.9)
    assert np.allclose(results["rest"], 0) and np.allclose(results["zero"], 0)
    assert d["x_to_y_exact"] == d["disagree"] == 54 and d["x_to_y_spoil"] == 0


def test_no_information():
    z, g = toy()
    with pytest.raises(ValueError):
        state(0 * z, 2)
    z[:, :, :] = 0
    z[:2, 0, 1] = 1
    a = state(z, 2)
    m = measure(a, g[2:])
    assert np.all(m["tie"] == 1) and np.allclose(m["hit_tied"], 0.1)


def test_tie_and_pure_prior():
    z = np.zeros((2, 10, 10))
    z[:, 1, 9] = -0.5
    z[:, 5, 6] = z[:, 9, 9] = 1.0
    x = state(z, 1)
    assert x.c[0, 0] == x.c[0, 1]
    z[:] = 0.0
    z[..., 0] = 1.0
    with pytest.raises(ValueError):
        state(z, 1)


def test_crossing():
    z, g = toy()
    grid = np.stack([np.roll(z, j, -1) for j in range(10)], axis=2)
    ref = summarize_cross(grid, g)
    assert (
        np.allclose(ref["hit"], 1)
        and np.allclose(ref["slot"], 0.1)
        and np.allclose(ref["letter"], 0.1)
    )
    # Independent of content, always A
    k = np.zeros_like(grid)
    k[..., 0] = 1
    r = summarize_cross(k, g)
    assert (
        np.allclose(r["hit"], 0.1)
        and np.all(r["letter"] == 1)
        and np.allclose(r["slot"], 0.1)
    )
    assert np.allclose(r["odd_slot"], 0)
    # Independent of content, choose the letter at the top of the list.
    m = np.zeros_like(grid)
    for j in range(10):
        m[:, :, j, j] = 1
    r = summarize_cross(m, g)
    assert np.allclose(r["letter"], 0.1) and np.allclose(r["slot"], 1)
    assert np.allclose(r["odd_letter"], 0)


def test_differences():
    a, g = toy()
    e = np.zeros_like(a)
    e[..., 0] = 3
    x, y = state(a + e, 2), state(a, 2)
    panel = panel_shift([x, y], [y, x], [y, y], g[2:])
    assert panel["gap"].shape == (2, 6)
    assert np.allclose(panel["gap"].mean(1), [-0.9, 0.9])
    assert np.allclose(panel["rest"], 0)

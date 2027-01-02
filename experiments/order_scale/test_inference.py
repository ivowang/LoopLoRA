import numpy as np
import pytest
from .inference import point_ci, matrix_ci, percent, histogram, from_hist, clusters


def test_conditional():
    assert point_ci(np.array([1] * 100)) == (1, 1, 1)
    x = np.array([-0.5, 0.25, 0, 0, 0, 0, 0, 0, 0.25])
    stats = point_ci(x)
    assert abs(stats[0]) < 1e-8 and stats[1] < 0 < stats[2]
    assert point_ci(x[::-1]) == stats
    assert point_ci(np.repeat(x, 2)) != stats
    assert stats == from_hist(histogram(x))
    assert percent(stats) == tuple(round(100 * v, 6) for v in stats)


def test_stratify():
    a = np.array([[-1.0, -1.0], [1.0, 1.0]])
    assert point_ci(a) == (0, 0, 0)
    assert point_ci(a.ravel())[1] < 0
    for v in (np.array([]), np.array([float("nan")]), np.zeros((2, 1, 4))):
        with pytest.raises(ValueError):
            point_ci(v)


def test_group_weights():
    x = np.array([1.0, 0, 1, 1, -1])
    ids = np.array([0, 0, 1, 2, 1])
    assert np.array_equal(clusters(x, ids), [0.5, 0.0, 1])
    assert np.array_equal(clusters(np.stack([x, x]), ids), [[0.5, 0, 1], [0.5, 0, 1]])


def test_matrix():
    x = np.random.default_rng(42).normal(size=(128, 3))
    mat = np.column_stack([x, -x, x + 2])
    point, lo, hi = matrix_ci(mat)
    assert np.allclose(point[:3], x.mean(0))
    assert np.allclose(-lo[:3], hi[3:6])
    assert np.allclose(lo[6:], lo[:3] + 2)

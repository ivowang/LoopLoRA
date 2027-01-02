import numpy as np
import pytest
from .closeness import draw, envelope, bands, ARMS


def test_paired_joint_sampling_and_no_independent_duplicate():
    cols = np.arange(50) % 2
    x = np.tile(cols, (8, 1))
    y = draw(x, np.random.default_rng(101), 400)
    assert y.shape == (400, 8) and np.array_equal(y[:, 0], y[:, -1])
    assert 0.4 < y.mean() < 0.6
    widths = bands(np.stack([x, -x, x], axis=1), reps=500)
    assert widths["domains"] > widths["mean"] > 0


def test_multiple_orders_and_joint_conservatism():
    vals = np.ones((3, 8, 3)) * 0.10
    vals[0, 1, 2] = -0.5
    vals[1, 2, 1] = -0.5
    vals[2, 3, 0] = -0.5
    vals[:, -1] = vals[:, :6].mean(1)
    res = envelope(vals, 0.05)
    assert res["six"]["deficit"] == 10 and res["six"]["upper"] == 15
    assert res["six"]["worst_seed_mean"] == 50
    assert res["mean_order"]["deficit"] == 0
    assert res["RR"]["deficit"] == 0 and res["RR"]["absolute"] == 10
    assert res["MCI"]["lower"] == 0 and ARMS[0] == "MCI"
    vals[:, -1] = -0.5
    with pytest.raises(ValueError):
        envelope(vals, 0.05)

import numpy as np
import pytest
from .movement import moved, contrast, check_row, summarize


def test_zero_net_with_many_moves_and_distinct_letters():
    g = np.tile(np.arange(10), (6, 1))
    x = g.copy()
    x[:, 1:3] = 0
    y = g.copy()
    y[:, 4:6] = 3
    u = moved(x, y, g)
    assert (u["gain_from_a"] == 0.2).all()
    assert (u["lost_to_a"] == 0).all()
    assert (u["lost"] == 0.2).all()
    assert (u["gain"] == 0.2).all()
    row = summarize(u)
    assert row["changed"] == 40 and row["net"] == 0
    check_row(row)
    with pytest.raises(ValueError):
        check_row(dict(row, gain=12))
    z = contrast(u, u)
    assert z["gain_hi"] == 0 and z["lost_lo"] == 0
    with pytest.raises(ValueError):
        moved(x, y[:4], g)

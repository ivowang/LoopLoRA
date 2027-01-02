import pytest
import numpy as np
from . import outcome_view as ov


def test_opposite_swaps_should_not_cancel_disagreement():
    a = np.array([[1, 1, 0], [0, 0, 1]])
    b = np.array([[0, 1, 0], [1, 0, 1]])
    # Two seeds switch in opposite directions on the same item.
    v = ov.record(a, b)
    assert v[:4] == [6, 1, 1, 2]
    assert v[4:] == [0.0, 0.0]
    with pytest.raises(ValueError):
        ov.record(a, 1 - b[:, :1])
    with pytest.raises(ValueError):
        ov.record(a + 1, b)
    with pytest.raises(ValueError):
        ov.record(a[:, :0], b[:, :0])


def test_stratified_task_mean_keeps_fixed_ratios():
    a = np.array([[[1, 1], [1, 1], [0, 0]]])
    b = np.array([[[0, 0], [1, 1], [1, 1]]])
    assert ov.record(a, b) == [6, 2, 2, 2, 0.0, 0.0]
    with pytest.raises(ValueError):
        ov.record(a[:, 1:], b[:, 1:])

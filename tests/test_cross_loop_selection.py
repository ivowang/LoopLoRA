from importlib import import_module
import pytest

s = import_module("experiments.cross-loop-prediction-seed11.selection")


def test_first_crossing_keeps_a_zero_even_if_a_later_point_is_closer():
    g = [0.0, 0.25, 0.5]
    y = [0.0, 0.04, 0.011]
    trials = [(0.0625 / 2**j, 0.03) for j in range(5)]
    result = s.replay(g, y, trials)
    assert result[:2] == (0.0, 0.0)
    assert result[2] == (0.5, 0.011)
    for invalid in (trials[:-1], trials + trials[:1], trials[::-1], [(0.0625, 0.01), *trials[1:]]):
        with pytest.raises(ValueError):
            s.replay(g, y, invalid)


def test_no_crossing_remains_unmatched_and_early_stop_has_no_exclusion():
    assert s.replay([0.0, 0.25], [0.0, 0.005], []) == (None, None, None)
    assert s.replay([0.0, 0.25], [0.0, 0.02], [(0.125, 0.0101)]) == (0.125, 0.0101, None)
    for values in ([0.0, float("inf")], [0.0, -1.0], [1.0, 2.0]):
        with pytest.raises(ValueError):
            s.replay([0.0, 0.25], values, [])
    with pytest.raises(ValueError):
        s.replay([0.0, 0.25], [0.0, 0.005], [(0.125, 0.0101)])

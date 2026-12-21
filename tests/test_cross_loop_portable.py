from importlib import import_module
import numpy as np
import pytest

p = import_module("experiments.cross-loop-prediction-seed11.portable")


def test_anonymous_ranks_recover_folds_with_original_within_task_order():
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    a = p.ordinal(labels, ["j", "a", "z", "q", "r", "s", "t", "n"])
    np.testing.assert_array_equal(a, [1, 0, 2, 1, 2, 3, 4, 0])


def test_policy_must_not_count_unreachable_as_zero():
    labels = np.repeat(np.arange(3), 4)
    folds = np.arange(12) % 4
    y = np.zeros((7, 12))
    y[:, 2::4] = np.nan
    m = p.matched(labels, folds, y)
    assert not m.any()
    y[:, 2::4] = 0.0
    assert p.matched(labels, folds, y).all()
    y[0, 2] = np.nan
    with pytest.raises(ValueError):
        p.matched(labels, folds, y)

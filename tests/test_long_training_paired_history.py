"""Controls for comparing exposure budgets from already archived InfLoRA stages."""

import numpy as np
import pytest

from experiments.long_training_retention import paired_history as ph


def test_distinguish_less_immediate_learning_lost_answers_and_less_transfer():
    a = np.array([100.0, 100.0, 0.0, 0.0])
    z = np.array([100.0, 0.0, 100.0, 100.0])
    early, late = ph.components(a, z), ph.components(a, a)
    assert early.mean(0).tolist() == [50.0, 75.0, -25.0, 25.0, 50.0]
    assert late.mean(0).tolist() == [50.0, 50.0, 0.0, 0.0, 0.0]
    diff = (late - early).mean(0)
    assert diff[1] == diff[0] - diff[2] == diff[0] - diff[3] + diff[4] == -25
    with pytest.raises(ValueError):
        ph.components(a, z[:-1])
    with pytest.raises(ValueError):
        ph.components(a, np.array([1.0, -1.0, 50.0, 0.0]))


def test_missing_intermediate_points_never_become_zero_forgetting():
    assert ph.coverage([1, 2, 3], 3)
    assert not ph.coverage([3], 3)
    with pytest.raises(ValueError):
        ph.coverage([1, 2, 2, 3], 3)
    with pytest.raises(ValueError):
        ph.coverage([2, 4], 3)


def test_paired_statistics_are_task_balanced_and_cluster_aligned():
    x = ph.components(np.array([0.0, 100.0]), np.zeros(2))
    y = ph.components(np.zeros(5), np.zeros(5))
    group = [np.array([0, 0]), np.array([0] * 5)]
    pts, draws = ph.estimate([x, y], group, draws=20)
    assert pts.tolist() == [25.0, 0.0, 25.0, 25.0, 0.0]
    np.testing.assert_allclose(draws, np.tile(pts, (20, 1)))
    with pytest.raises(ValueError):
        ph.estimate([x, y], group[:-1], draws=20)


def test_reference_separates_pre_task_and_later_changes_without_adding_positive_clipping():
    a = np.array([100.0, 100.0, 0.0, 0.0])
    p = np.array([100.0, 0.0, 100.0, 0.0])
    m = np.array([0.0, 0.0, 0.0, 100.0])
    pre = np.array([0.0, 0.0, 0.0, 100.0])
    row = ph.diagnose(a, p, m, pre, binary=True)
    assert row["M"] == 25 and row["M_A"] == -25 and row["M_P"] == -25
    assert row["pre"] == 25 and row["learn"] == 25
    assert row["lost"] == row["gained"] == 1
    blank = ph.diagnose(a, p, m, None, binary=False)
    assert blank["pre"] is blank["learn"] is blank["lost"] is blank["gained"] is None
    with pytest.raises(ValueError):
        ph.diagnose(a, p, m[:-1], None, binary=True)
    with pytest.raises(ValueError):
        ph.diagnose(a, p * 0.2, m, None, binary=True)


def test_task_attribution_and_leave_one_out_use_fixed_trajectories():
    deltas = [dict(task=t, A=a, F=f, P=a - f) for t, a, f in [("a", 5, 3), ("b", 4, -2), ("c", 1, 0)]]
    ph.contributions(deltas, ("A", "F", "P"))
    assert deltas[0]["without_P"] == 3.5
    assert deltas[0]["without_F"] == -1
    assert deltas[1]["share_P"] == 2
    with pytest.raises(ValueError):
        ph.contributions(deltas[:1], ("A",))


def test_final_transition_conditions_on_all_four_outputs_and_preserves_pairs():
    early = np.array([[50.0, 30.0, 0, 0], [60.0, 0.0, 1, 0], [100.0, 10.0, 0, 0]])
    late = np.array([[50.0, 10.0, 0, 0], [60.0, 90.0, 0, 0], [100.0, 10.0, 0, 1]])
    out = ph.shift(early, late, [0, 1, 2], True, draws=60)
    assert out["n"] == 1 and out["low_shift"] == -20 and out["high_shift"] == -40
    assert out["change"] == out["lower"] == out["upper"] == -20
    empty = ph.shift(early, late + np.array([0, 0, 1, 0]), [0, 1, 2], True, draws=60)
    assert empty["n"] == 0 and empty["change"] is None
    with pytest.raises(ValueError):
        ph.shift(early, late[:-1], [0, 1, 2], True)


def test_best_after_learning_never_uses_future_task_before_it_was_learned():
    values = {
        i + 1: {"new": np.asarray(v)}
        for i, v in enumerate([[100, 0, 0], [0, 25, 15], [0, 80, 16], [0, 35, 40]])
    }
    np.testing.assert_array_equal(ph.best_after(values, "new", 2, 4), [0, 80, 40])
    np.testing.assert_array_equal(ph.best_after(values, "new", 4, 4), [0, 35, 40])

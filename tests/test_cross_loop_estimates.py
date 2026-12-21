from importlib import import_module
import numpy as np
import pytest

s = import_module("experiments.cross-loop-prediction-seed11.estimates")


def test_bootstrap_reuses_prompt_weights_without_pooling_tasks():
    idx = s.Design(
        "trace",
        ["a", "b", "c"],
        ["z", "f", "u", "v", "g", "h", "m"],
        np.array([0, 0, 1, 1, 1, 2, 2]),
        draws=40,
    )
    shorter = s.Design("trace", ["a", "b"], ["f", "z", "u", "v", "g"], np.array([0, 0, 1, 1, 1]), draws=40)
    np.testing.assert_array_equal(idx.weights[0][:, ::-1], shorter.weights[0])
    np.testing.assert_array_equal(idx.weights[1], shorter.weights[1])
    metric = np.array([4.0, 4.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert np.allclose(idx.aggregate(metric, "old"), 2)
    assert np.allclose(idx.aggregate(metric, "recent"), 0)
    assert np.allclose(idx.aggregate(metric, "new"), 1)
    assert idx.aggregate(metric, "old").shape == (41,)
    assert idx.aggregate(metric, "old", np.array([True, False, True, False, True, True, False])) == 2


def test_retention_divides_after_task_averaging_before_layer_averaging():
    idx = s.Design("test", ["a", "b", "c"], ["1", "2", "3", "4", "5", "6"], np.repeat(range(3), 2), draws=37)
    den = np.repeat([[2, 4], [6, 2], [3, 3]], 2, axis=0).astype(float)
    res = np.repeat([[1, 4], [3, 1], [3, 9]], 2, axis=0).astype(float)
    old, new = idx.retention(res, den)
    assert np.allclose(old, (4 / 8 + 5 / 6) / 2)
    assert np.allclose(new, (1 + 3) / 2)


def test_linear_secondary_target_respects_old_rule_and_never_extrapolates():
    task = np.repeat([0, 1], 4)
    folds = np.tile(range(4), 2)
    kl = np.array([[0.0] * 8, [0.002] * 4 + [99.0] * 4, [0.008] * 4 + [0.0] * 4, [0.0] * 8])
    gain = np.array([[0.0] * 8, [0.015] * 8, [0.055] * 8, [0.09] * 8])
    x = s.interpolate(kl, gain, task, folds, 0.005, grid=[0, 0.1, 0.2, 0.4])
    assert np.allclose(x["gain"], 0.035)
    assert np.allclose(x["kl"][:4], 0.005)
    assert np.allclose(x["alpha"], 0.15)
    kl[2, 0] = 1.1
    changed = s.interpolate(kl, gain, task, folds, 0.005, grid=[0, 0.1, 0.2, 0.4])
    assert changed["alpha"][0] == x["alpha"][0]
    y = s.interpolate(kl, gain, task, folds, 5.0, grid=[0, 0.1, 0.2, 0.4])
    assert np.isnan(y["gain"]).all()


def test_scores_are_paired_changes_and_old_gain_loss_reconcile():
    a = s.effects(
        np.array([1, 0, 0.5]),
        np.array([0.0, 1.0, 0.3]),
        np.array([0.0, 0.01, 0.02]),
        np.array([0.3, 0.2, 0.1]),
    )
    np.testing.assert_allclose(a["gain_pp"] - a["loss_pp"], a["change_pp"])
    np.testing.assert_allclose(a["loss_pp"], [100.0, 0.0, 20.0])
    with pytest.raises(ValueError):
        s.effects(np.array([1.0, 0.0]), np.array([np.nan, 0.0]), np.array([0.1, 0.2]), np.array([0.0, 0.1]))


def test_switch_mean_has_equal_weights_shared_bootstraps_and_jackknife_range():
    x = np.array([[1, 3, 5], [7, 8, 4], [4, 7, 6]], dtype=float)
    center, lo, hi, lower, upper = s.describe(x)
    assert center == 4
    assert lo == pytest.approx(5.025)
    assert hi == pytest.approx(5.975)
    assert lower == pytest.approx(2.5)
    assert upper == pytest.approx(5.5)

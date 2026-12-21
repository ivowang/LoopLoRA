from importlib import import_module

import numpy as np
import pytest

g = import_module("experiments.cross-loop-prediction-seed11.gradient")


def test_current_linear_map_cannot_move_the_column_space():
    rng = np.random.default_rng(11)
    state = rng.normal(size=(32, 8))
    transformed = state @ rng.normal(size=(8, 8))
    assert g.outside(state, transformed, 1e-6) < 1e-23
    with pytest.raises(ValueError):
        g.outside(state, transformed[:-1], 1e-6)


def test_column_residuals_weight_by_gradient_energy_not_mean_of_layer_ratios():
    a = np.array([[1.0], [0.0]])
    b = np.array([[0.0], [1.0]])
    s = g.component(a, b, a + b)
    t = g.component(2 * a, 2 * b, 2 * a)
    assert s["orth_sq"] == pytest.approx(1.0)
    assert t["orth_sq"] < 1e-22
    row = g.aggregate([s, t], 0.5, 0.25)
    assert row["outside"] == pytest.approx(1 / 6)
    assert row["outside_state"] == pytest.approx(1 / 5)
    assert row["relative_norm"] == pytest.approx(np.sqrt(6 / 5))
    assert row["cosine"] == pytest.approx(5 / np.sqrt(5 * 6))
    assert row["slope_ratio"] == pytest.approx(6 * 0.5 / (5 * 0.25))
    assert row["joint"] == pytest.approx(0, abs=1e-24)


def test_singular_cutoff_and_zero_layers():
    s = np.diag([1.0, 1e-7, 0])
    y = np.eye(3)
    assert g.outside(s, y, 1e-8) == pytest.approx(1.0)
    assert g.outside(s, y, 1e-6) == pytest.approx(2.0)
    assert g.outside(s * 0, y, 1e-6) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        g.aggregate([g.component(s, s, s * 0)], 1.0, 1.0)


def test_lag_identity_and_reduced_input_factor():
    rng = np.random.default_rng(22)
    state, lag = rng.normal(size=(2, 16, 4))
    diff = state - lag
    a = rng.normal(size=(4, 24))
    transform = rng.normal(size=(4, 4))
    r = rng.normal(size=(4, 4))
    assert np.allclose(g.rebuild(state, diff, a, a, r, False), state - lag @ r.T)
    assert np.allclose(g.rebuild(state, diff, a, transform @ a, r, True), state @ transform.T)
    with pytest.raises(ValueError):
        g.rebuild(state, diff, a, a + rng.normal(size=a.shape), r, True)

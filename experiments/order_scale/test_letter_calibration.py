"""Small exact examples for subject and seed holdouts."""

import numpy as np
import pytest

from . import letter_calibration as lc


def test_changes_partition_only_wrong_side():
    # First two have gold A. In the last two both models fail, with and without A.
    gold = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    ya = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    yb = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    aa = np.array([1, 0, 0, 1, 0, 0, 1, 0])
    ab = np.array([0, 1, 1, 0, 0, 0, 0, 0])
    r = lc.pieces(ya, yb, aa, ab, gold)
    assert np.array_equal(r["gold_A"], [1, -1, 0, 0, 0, 0, 0, 0])
    assert np.array_equal(r["error_A"], [0, 0, 1, -1, 0, 0, 0, 0])
    assert np.array_equal(r["other"], [0, 0, 0, 0, 1, -1, 0, 0])
    assert np.array_equal(r["total"], ya - yb)
    with pytest.raises(ValueError):
        lc.pieces(ya, yb, 1 - aa, ab, gold)


def test_no_target_scores_or_predictions_of_held_subject_used():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(size=(2, 4, 3, 8))
    n = [10, 12, 16, 22]
    v = lc.forecast(x, y, n)
    u, z = x.copy(), y.copy()
    u[2, :, :] = rng.uniform(size=(3, 8))
    z[2, :, :] = rng.uniform(size=(3, 8))
    z[:, 1, :] = rng.uniform(size=(4, 8))
    w = lc.forecast(u, z, n)
    for metric in ("slope", "frequency", "history", "zero", "input"):
        np.testing.assert_allclose(v[metric][2, 1], w[metric][2, 1], atol=1.0e-12)
    assert not np.allclose(v["observed"][2, 1], w["observed"][2, 1])
    assert not np.allclose(v["labelled"][2, 1], w["labelled"][2, 1])


def test_known_linear_signal_and_degenerate_fallback():
    x = np.random.default_rng(3).uniform(size=(5, 3, 6))
    y = 0.6 - 0.5 * x
    x[:] = x[1]
    y[:] = y[1]
    v = lc.forecast(x, y, [3, 4, 2, 5, 6])
    np.testing.assert_allclose(v["frequency"], v["observed"], atol=1.0e-12)
    np.testing.assert_allclose(v["slope"], -0.5)
    flat = lc.forecast(np.full_like(x, 0.241), y, [3, 4, 2, 5, 6])
    assert (flat["slope"] == 0.0).all()
    assert (flat["frequency"] == 0.0).all()
    with pytest.raises(ValueError):
        lc.forecast(x, y, [3, 4, 0, 5, 6])


def test_topic_weighting_and_pooling_can_differ():
    obs = np.array(
        [[[1.0, -1.0], [0.0, 0.0], [0.0, 0.0]], [[-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]]
    )
    out = lc.errors(obs, np.zeros_like(obs), [1, 3])
    assert np.isclose(out["by_topic"], np.sqrt(1 / 3))
    assert np.isclose(out["pooled"], 0.5 * np.sqrt(1 / 3))
    assert np.isclose(out["by_seed"][0], 1.0)
    assert np.isclose(out["pooled_seed"][0], 0.5)


def test_no_duplicate_family_across_subjects():
    assert lc.subjects(["bio", "law", "bio"], [2, 3, 2]) == ["bio", "law"]
    with pytest.raises(ValueError):
        lc.subjects(["bio", "law"], [2, 2])

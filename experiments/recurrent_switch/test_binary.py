import numpy as np
import pytest
from .binary import readout, compare, folds, calibrate


def test_constant_offset_losses_keep_aurocs():
    y = np.tile([0, 1], 60)
    s = 2 * y - 1.0
    z = s + 3.0
    q = folds([str(i) for i in range(len(y))])
    assert readout(y, s)["balanced"] == 100 and readout(y, z)["balanced"] == 50
    assert readout(y, np.zeros_like(z))["balanced"] == 50
    _, r = calibrate(s, z, q)
    assert np.allclose(r[0], s) and np.allclose(r[1], s)
    a = compare(y, s, z)
    assert a["auc"] == 100 and a["gain"] == a["loss"] == 0
    with pytest.raises(ValueError):
        calibrate(s, np.ones_like(z), q)


def test_reordering_cancelled_pairwise_changes_and_ties():
    y = np.array([1, 1, 0, 0])
    a = np.array([1.0, 2.0, 1.0, 3.0])
    b = np.array([2.0, 1.0, 1.0, 3.0])
    r = compare(y, a, b)
    assert r["auc"] == r["base_auc"] == 37.5
    assert r["gain"] == r["loss"] == 12.5 and r["pairs"] == 4
    assert r["auc_delta"] == 0
    with pytest.raises(ValueError):
        compare(y, a, b[:-1])


def test_scale_treatment_and_no_holdout_feedback():
    g = folds(["q1", "q1"] + [str(i) for i in range(32)])
    assert g[0] == g[1]
    x = np.arange(len(g)) - 4.5
    p, z = calibrate(x, x * 3 + 8, g)
    assert np.allclose(z[1], x)
    a = x.copy()
    a[g == 0] += 20.0
    b, u = calibrate(a, x * 3 + 8, g)
    assert b[0] == p[0] and np.array_equal(u[:, g == 0], z[:, g == 0])


def test_panel_contrasts_keep_the_same_comparisons():
    from .binary import rank_effects, BUDGETS, KEYS

    x = np.eye(2)
    mats = {(n, k): x.copy() for n in BUDGETS for k in KEYS}
    mats[256000, "1111"] = np.zeros_like(x)
    effects = rank_effects(mats)
    assert [r["value"] for r in effects] == [0, 0, -50, 0, -50, -50]
    assert all(r["lo"] == r["hi"] == 0 for r in effects if r["value"] == 0)
    mats[128000, "1100"] = np.zeros((3, 1))
    with pytest.raises(ValueError):
        rank_effects(mats)

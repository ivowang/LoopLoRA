from importlib import import_module
import numpy as np
import pandas as pd
import pytest

s = import_module("experiments.cross-loop-prediction-seed11.response")


def panel():
    task = np.repeat([0, 1, 2], 4)
    fold = np.tile(np.arange(4), 3)
    gen = np.zeros((7, len(task)))
    gen[1:] = 0.2
    half = np.zeros((7, 4))
    half[1:] = 0.1
    return dict(
        task=task,
        fold=fold,
        rank=fold,
        gen=gen,
        half=half,
        held_kl=np.full((6, len(task)), 0.01),
        held_gain=np.full((6, len(task)), 0.2),
        alpha=np.full((6, 4), 0.05),
        calibrated=np.full((6, 4), 0.0101),
    )


def test_zero_folds_are_counted_separately_from_unmatched_folds():
    x = panel()
    x["alpha"][0, :2] = 0.0
    x["calibrated"][0, :2] = 0.0
    mask = x["fold"] < 2
    x["held_kl"][0, mask] = 0
    x["held_gain"][0, mask] = 0
    x["gen"][1, mask] = 0.0
    x["half"][1, :2] = 0.0
    result = s.switch("test", ["a", "b", "c"], x, draws=5)
    assert result["state"][0]["positive_folds"] == 4
    q, obs = result["all"]
    assert q["zero_folds"] == 2 and q["unreachable_folds"] == 0
    assert q["within_band"] == 2
    assert q["old_responded"] == pytest.approx(0.5)
    assert q["new_responded"] == pytest.approx(0.5)
    assert q["old_kl"] == pytest.approx(0.005)
    assert obs["new_change_pp"][0] == pytest.approx(10)
    assert obs["new_half_change_pp"][0] == pytest.approx(5)
    x["gen"][1, 0] = 1
    with pytest.raises(ValueError):
        s.switch("test", ["a", "b", "c"], x, draws=5)


def test_unreachable_fold_has_no_aggregate_score():
    x = panel()
    mask = x["fold"] == 0
    x["alpha"][0, 0] = np.nan
    x["calibrated"][0, 0] = np.nan
    for k in ["held_kl", "held_gain"]:
        x[k][0, mask] = np.nan
    x["gen"][1, mask] = np.nan
    x["half"][1, 0] = np.nan
    q, obs = s.switch("test", ["a", "b", "c"], x, draws=5)["all"]
    assert q["unreachable_folds"] == 1 and q["zero_folds"] == 0
    assert q["new_change_pp"] is None and obs is None


def test_positive_coverage_requires_every_fold_for_both_arms():
    x = panel()
    raw = s.switch("test", ["a", "b", "c"], x, draws=5)
    other = dict(raw)
    other["state"] = (raw["state"][0] | dict(positive_folds=3), raw["state"][1])
    arms = {1: raw, 2: other}
    assert s.pick(arms, "state", False) == [1, 2]
    assert s.pick(arms, "state", True) == [1]
    assert s.pick(arms, "shuffle", True) == [1, 2]


def test_mean_absolute_errors_cannot_cancel_across_folds():
    x = panel()
    x["calibrated"][1, :] = [0.009, 0.009, 0.011, 0.011]
    v = s.switch("test", ["a", "b", "c"], x, draws=5)["state"][0]
    assert v["calibration_mae"] == pytest.approx(0.001)
    assert v["within_band"] == 0


def test_raw_sum_and_unchanged_order():
    df = pd.DataFrame(
        [
            dict(i=2, arm=a, fold=f, alpha=1 if f == 0 else 0.1, calibrated=0.01)
            for a in s.ARMS
            for f in [3, 1, 2, 0]
        ]
    )
    fields = s.fold_values(df, 2)
    assert fields["alpha"].shape == (6, 4) and (fields["alpha"][:, 0] == 1).all()
    with pytest.raises(ValueError):
        s.fold_values(df.iloc[1:], 2)


def test_public_response_recalculation_does_not_import_model_backends():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, importlib; sys.modules['torch'] = None; "
            "importlib.import_module('experiments.cross-loop-prediction-seed11.response')",
        ],
        check=True,
    )

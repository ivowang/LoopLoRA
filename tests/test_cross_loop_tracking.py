from importlib import import_module

import pytest

track = import_module("experiments.cross-loop-prediction-seed11.tracking")


def test_tracker_rejects_bad_step_counts_and_nonfinite_values():
    rows = [dict(i=i, bench="trace", model="ouro", a=i / 7, tokens="not for export") for i in range(1, 8)]
    points = track.calibration("ouro-trace", rows, ["a"])
    assert points[0].values == {"calibration/a": 1 / 7}
    for incomplete in (rows[:-1], rows[:1] + rows[2:] + rows[:1], rows[:-1] + [rows[-1] | dict(a="nan")]):
        with pytest.raises(ValueError):
            track.calibration("ouro-trace", incomplete, ["a"])


def test_only_numerical_response_fields_can_be_uploaded():
    x = [
        dict(
            group="inkling-crg",
            arm=k,
            i=4,
            positive_folds=3,
            zero_folds=1,
            unreachable_folds=0,
            within_band=2,
            old_kl=0.009,
            new_nll_gain=0.025,
            new_change_pp=1.0,
            old_change_pp=0.0,
            new_half_change_pp=-0.025,
            partial_text="omitted",
        )
        for k in track.RULES
    ]
    values = track.measures(x)
    assert values["paired/zero_folds"] == 1
    assert values["state/new_half_change_pp"] == -0.025
    assert all("text" not in k for k in values)
    for y in [
        x[:-1],
        x + [x[0]],
        x[:-1] + [x[-1] | dict(positive_folds=1)],
        x[:-1] + [x[-1] | dict(new_change_pp="NaN")],
    ]:
        with pytest.raises(ValueError):
            track.measures(y)

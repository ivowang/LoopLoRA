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


def test_selected_routing_logs_both_sides_without_exposing_run_metadata():
    rows = [
        dict(
            arm=a,
            side=side,
            kl=0.01,
            gain=-0.002,
            fixed_kl=0.005,
            fixed_gain=-0.03,
            fraction_expert_sets=0.08,
            fraction_qv=0.001,
            questions=80,
            receipt="omitted",
        )
        for a in ["paired", "state"]
        for side in ["old", "new"]
    ]
    x = track.selected_routes(rows)
    assert len(x) == 24
    assert x["selected_paired/old_fixed_kl"] == 0.005
    assert x["selected_state/new_gain"] == -0.002
    for bad in [rows[:-1], rows + [rows[1]], rows[1:] + [rows[0] | dict(kl="nan")]]:
        with pytest.raises(ValueError):
            track.selected_routes(bad)

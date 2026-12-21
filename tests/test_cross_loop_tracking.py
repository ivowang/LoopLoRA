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

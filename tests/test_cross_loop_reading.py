from importlib import import_module

import numpy as np
import pandas as pd
import pytest

read = import_module("experiments.cross-loop-prediction-seed11.reading")


def test_units_and_intervals_do_not_turn_incomplete_comparisons_into_zeros():
    assert read.val(np.nan, 2) == "—"
    assert read.val(-0.00003, 2, signed=True) == "0.00"
    assert read.val(0.001234, 2, 1000, signed=True) == "+1.23"
    q = pd.Series({"mean": 0.05, "lo": -0.1, "hi": 0.12, "n": 2})
    assert read.interval(q, 100) == "+5.00 [−10.00, +12.00]"
    q["n"] = 0
    assert read.interval(q, 100) == "—"


def test_pair_uses_same_complete_switches_for_every_summary():
    rows = [
        dict(i=1, arm="state", complete=1, old_kl=0.01, new_change_pp=2.0),
        dict(i=1, arm="paired", complete=1, old_kl=0.009, new_change_pp=1.0),
        dict(i=2, arm="state", complete=0, old_kl=np.nan, new_change_pp=np.nan),
        dict(i=2, arm="paired", complete=1, old_kl=0.018, new_change_pp=12.0),
    ]
    z = read.pairs(pd.DataFrame(rows), "state")
    assert list(z.index) == [1]
    assert z.loc[1, "delta"] == pytest.approx(-1.0)
    assert z.loc[1, "kl_delta"] == pytest.approx(-0.001)
    assert read.pairs(pd.DataFrame(rows[1:]), "state").empty


def test_tie_and_sign_flips_have_distinct_meanings():
    assert read.counts([0.001, -0.01, 1e-14, 0.0]) == "1 / 2 / 1"
    assert read.counts([]) == "—"
    assert read.reversals([2.0, 0.0, -2.0, 1.0], [-2.0, 1.0, 0.0, 2.0]) == 1


def test_tables_enforce_schema_and_finite_values():
    assert "x | —" in read.table("a|b", [["x", read.val(np.nan)]])
    with pytest.raises(ValueError):
        read.table("a|b", [["x"]])
    with pytest.raises(ValueError):
        read.single(pd.DataFrame([dict(i=1), dict(i=1)]), i=1)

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


def test_positive_summary_counts_zero_unmatched_and_band_separately():
    folds = pd.DataFrame(
        dict(
            alpha=[0.1, 0.0, np.nan, 0.05, 0.02, 0.03, 0.04, 0.05],
            calibrated=[0.0101, 0, np.nan, 0.011, 0.015, 0.01005, 0.01004, 0.01006],
        )
    )
    audit = dict(folds=8, endpoint_zero=1, valid_folds=7)
    assert read.selection_counts(folds, audit) == (6, 1, 1, 4)
    with pytest.raises(ValueError):
        read.selection_counts(folds, audit | {"endpoint_zero": 2})
    with pytest.raises(ValueError):
        read.selection_counts(folds.assign(alpha=0.1), audit)


def test_comparison_of_changes_names_the_common_support_and_keeps_absolute_values():
    values = dict(
        regime="primary",
        condition="positive",
        foil="state",
        n=3,
        total=7,
        treatment=1.2,
        control=1.0,
        mean=0.2,
        lo=-0.1,
        hi=0.5,
    )
    rows = [
        values | dict(metric=k)
        for k in ["new_change_pp", "old_kl", "new_nll_gain", "old_change_pp", "new_half_change_pp"]
    ]
    other = values | dict(regime="expanded", n=7, metric="new_change_pp")
    row = read.positive_row("inkling-trace", pd.DataFrame([*rows, other]))
    assert row[1] == "3/7"
    assert "+1.20" in row and "+1.00" in row
    assert "+0.20 [−0.10, +0.50]" in row
    rows[1]["n"] = 4
    with pytest.raises(ValueError):
        read.positive_row("inkling-trace", pd.DataFrame(rows))


def test_format_table_requires_consistent_counts_and_decomposes_the_original_change():
    fields = dict(
        group="ouro-trace",
        questions=128,
        leading_or_trailing=6,
        same_stripped=124,
        boundary_changes=2,
        same_text=122,
        score=50,
        stripped_score=64,
        same_stripped_gain_pp=0,
        other_gain_pp=0,
    )
    a = fields | dict(arm="zero", score=49.0, same_stripped=128, same_text=128, boundary_changes=0)
    b = fields | dict(arm="paired", same_stripped_gain_pp=1.0)
    c = fields | dict(arm="current", other_gain_pp=1.0)
    for i in [a, b, c]:
        i.update(new="FOMC", i=1)
    rows = read.format_rows(pd.DataFrame([a, b, c]), ("zero", "paired", "current"))
    assert len(rows) == 3
    for change in [dict(boundary_changes=3), dict(other_gain_pp=1), dict(questions=98)]:
        with pytest.raises(ValueError):
            read.format_rows(pd.DataFrame([a, b | change, c]), ("zero", "paired", "current"))

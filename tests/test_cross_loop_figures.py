from importlib import import_module
import numpy as np
import pytest
import pandas as pd

f = import_module("experiments.cross-loop-prediction-seed11.figures")


def test_pairwise_heatmaps_never_impute_missing_cells():
    values = pd.DataFrame(
        [
            dict(i=1, arm="paired", complete=1, new_change_pp=4),
            dict(i=1, arm="state", complete=1, new_change_pp=-1),
            dict(i=2, arm="paired", complete=0, new_change_pp=np.nan),
            dict(i=2, arm="state", complete=1, new_change_pp=-7),
        ]
    )
    d = f.matrix(values, "new_change_pp", ["state"])
    assert d.shape == (2, 1)
    assert d[0, 0] == pytest.approx(5)
    assert np.isnan(d[1, 0])


def test_actual_cost_and_complete_denominator_stay_separate():
    df = pd.DataFrame(
        dict(
            alpha=[0.1, 0.2, np.nan, 0.4],
            calibrated=[0.009, 0.011, np.nan, 0.012],
            old_kl=[0.008, 0.011, np.nan, 0.014],
        )
    )
    q = f.cost_errors(df)
    assert q["available"] == 3
    assert q["total"] == 4
    assert q["median_calibrated_abs"] == pytest.approx(0.001)
    assert q["max_held_abs"] == pytest.approx(0.004)


def test_gradient_figure_requires_every_original_switch():
    df = pd.DataFrame(
        [
            dict(group=m, projection="both", i=i, arm=a, outside=0.22, slope_ratio=0.65)
            for m in f.GROUPS
            for i in range(1, 8 if m.endswith("trace") else 10)
            for a in ("current", "shuffle", "paired", "exact", "diff")
        ]
    )
    with pytest.raises(ValueError):
        f.gradient({"gradient": df.iloc[:-1]})
    fig = f.gradient({"gradient": df})
    assert len(fig.axes) == 2
    f.plt.close(fig)


def test_prompt_answer_pairs_include_the_shuffle_contrast_and_reject_missing_controls():
    data = pd.DataFrame(
        [
            dict(
                group=m,
                region=region,
                arm=a,
                metric="gap",
                mean=mu,
                lo=mu - 0.002,
                hi=mu + 0.002,
                leave_min=mu - 0.004,
                leave_max=mu + 0.004,
            )
            for m in f.GROUPS
            for region in ("prompt", "answer")
            for a, mu in [("paired", 0.03), ("shuffle", 0.05), ("paired-shuffle", -0.02)]
        ]
    )
    with pytest.raises(ValueError):
        f.selectivity({"energy_summary": data.iloc[:-1]})
    with pytest.raises(ValueError):
        f.selectivity({"energy_summary": data.assign(mean=0.05)})
    fig = f.selectivity({"energy_summary": data})
    assert len(fig.axes) == 2
    f.plt.close(fig)


def test_cache_comparison_uses_current_on_the_original_grid_and_marks_eligibility():
    data = pd.DataFrame(
        [
            dict(
                group=g,
                metric=k,
                regime=regime,
                condition=c,
                foil="current",
                n=4,
                total=7,
                treatment=1.0,
                control=0.9,
                mean=0.1 if regime == "primary" else -7.0,
                lo=-1.0,
                hi=1.0,
            )
            for g in f.GROUPS
            for c in ("original", "positive")
            for regime in ("primary", "expanded")
            for k in ("new_change_pp", "new_nll_gain", "old_change_pp", "new_half_change_pp")
        ]
    )
    rows = f.cache_rows(data)
    assert len(rows) == 8 and all(r["new_change_pp"]["mean"] == 0.1 for r in rows)
    with pytest.raises(ValueError):
        f.cache_rows(data.iloc[1:])
    fig = f.cache({"response_contrasts": data})
    assert len(fig.axes) == 4
    f.plt.close(fig)


def test_format_change_partition_can_have_nonzero_terms_that_offset():
    base = dict(group="inkling-trace", i=1, new="FOMC", questions=128)
    data = pd.DataFrame(
        [
            base
            | dict(arm="zero", score=0.0, stripped_score=55.0, same_stripped_gain_pp=0.0, other_gain_pp=0.0),
            base
            | dict(
                arm="paired", score=51.0, stripped_score=54.0, same_stripped_gain_pp=53.0, other_gain_pp=-2.0
            ),
        ]
    )
    point = f.format_change(data, "paired")
    assert point[0].tolist() == [51.0, -1.0, 53.0, -2.0]
    with pytest.raises(ValueError):
        f.format_change(data.assign(other_gain_pp=0.0), "paired")


def test_rebatched_deltas_keep_zero_rows_missing_pairs_and_sign_changes_distinct():
    d = pd.DataFrame([dict(group="ouro-trace", arm="paired", i=i, new=str(i)) for i in [1, 2, 3]])
    z = pd.DataFrame(
        [
            dict(scope="pair", foil="state", group="ouro-trace", i=i, new=str(i), metric=k, diff=v)
            for i, ab in [(1, (-0.7, 0.3)), (3, (0, 0))]
            for k, v in zip(["new_change_pp", "new_half_change_pp"], ab, strict=True)
        ]
    )
    vals = f.batch_points({"paired": z, "switches": d}, "ouro-trace")
    assert vals.index.tolist() == [(1, "1"), (2, "2"), (3, "3")]
    assert np.isnan(vals.iloc[1]).all() and np.all(vals.iloc[2] == 0)
    with pytest.raises(ValueError):
        f.batch_points({"paired": z.iloc[:-1], "switches": d}, "ouro-trace")

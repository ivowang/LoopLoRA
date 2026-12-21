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

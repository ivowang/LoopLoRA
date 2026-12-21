from importlib import import_module

import numpy as np
import pandas as pd
import pytest

r = import_module("experiments.cross-loop-prediction-seed11.supplement")


def selected():
    return pd.DataFrame(
        [
            dict(
                group="inkling-trace",
                i=5,
                fold=f,
                arm=arm,
                alpha=0 if f == 1 and arm == "paired" else 0.3,
                calibrated=0.0 if f == 1 and arm == "paired" else 0.01,
                old_kl=0.0 if f == 1 and arm == "paired" else 0.0125,
            )
            for f in range(4)
            for arm in r.RULES
        ]
    )


def test_fold_audit_rejects_switch_wide_or_selective_triggers_and_reused_measurements():
    primary = selected()
    fine = primary.assign(original=primary.alpha, trigger=(primary.fold == 1).astype(int))
    fine.loc[fine.fold == 1, "alpha"] = 0.1
    fine.loc[fine.fold == 1, ["calibrated", "old_kl"]] = 0.0099
    old, new = r.matched_folds(primary, fine)
    assert len(old) == len(new) == 24
    with pytest.raises(ValueError):
        r.matched_folds(primary, fine.assign(trigger=1))
    with pytest.raises(ValueError):
        r.matched_folds(primary, fine.assign(trigger=(fine.arm == "state").astype(int)))
    with pytest.raises(ValueError):
        r.matched_folds(primary, fine.assign(alpha=0.7))
    with pytest.raises(ValueError):
        r.matched_folds(primary, fine.iloc[:-1])


def test_grid_requires_a_zero_and_all_measured_positive_doses():
    grid = pd.DataFrame(
        [
            dict(
                group="inkling-trace", i=6, new="ds", arm=arm, alpha=x, old_kl=0.09 * x, new_nll_gain=x * 0.06
            )
            for arm in r.RULES
            for x in r.GRID
        ]
    )
    assert len(r.small_grid(grid)) == len(r.RULES) * 12
    with pytest.raises(ValueError):
        r.small_grid(grid.iloc[1:])
    with pytest.raises(ValueError):
        r.small_grid(pd.concat([grid, grid.iloc[:1]]))
    with pytest.raises(ValueError):
        r.small_grid(grid.assign(old_kl=0.1))


def test_replayed_experts_report_weighted_counts_and_compare_unrounded_kl():
    grid = pd.DataFrame(
        [
            dict(
                group="inkling-trace", i=6, new="ds", arm=arm, alpha=x, old_kl=0.09 * x, new_nll_gain=x * 0.06
            )
            for arm in r.RULES
            for x in r.GRID
        ]
    )
    routes = pd.DataFrame(
        [
            dict(
                group="inkling-trace",
                i=6,
                triggered=1,
                side="old",
                arm=arm,
                alpha=x,
                kl=0.09 * x,
                gain=x * 0.06,
                fixed_kl=x * 0.03,
                fixed_gain=x * 0.05,
                changed_sets=12,
                eligible_sets=48,
                changed_scalars=12,
                eligible_scalars=98304,
                fraction_expert_sets=0.25,
                fraction_qv=12 / 98304,
            )
            for arm in ("paired", "state")
            for x in r.DOSES
        ]
    )
    assert len(r.route_check(grid, routes)) == 6
    for bad in [
        routes.assign(kl=0.0),
        routes.assign(eligible_sets=47),
        routes.assign(fraction_qv=0.01),
        routes.assign(changed_sets=49),
        routes.iloc[1:],
        routes.assign(fixed_kl=np.nan),
    ]:
        with pytest.raises(ValueError):
            r.route_check(grid, bad)

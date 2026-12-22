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
    report = r.diagnostic_rows(old, new)
    assert report[0][2:7] == [23, 1, 0, 23, 0]
    assert report[1][2:7] == [24, 0, 0, 24, 6]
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


def test_task_exposure_uses_the_flat_score_on_each_prompt_before_the_task_mean():
    panel = dict(
        arms=np.array(["paired", "state"]),
        task=np.array([0, 0, 0, 0, 1, 1, 2, 2]),
        gen=np.array(
            [
                [1, 0, 0, 1, 1, 1, 0, 0],
                [0, 1, 0, 1, 0, 1, 0, 1],
                [1, 0, 0, 1, 1, 1, 0, 0],
            ]
        ),
        held_kl=np.array([[0.0, 0.004, 0.008, 0.004, 0.016, 0.016, 0.06, 0.02], [0.0] * 8]),
        text_difference=np.array([[1, 1, 1, 0, 1, 0, 0, 1], [0] * 7 + [1]], dtype=bool),
        held_gain=np.zeros((2, 8)),
    )
    result = r.by_task("inkling-trace", 2, ["oldA", "oldB", "next"], panel)
    old = result[(result.arm == "paired") & (result.side == "old")]
    assert old.task.tolist() == ["oldA", "oldB"]
    assert old.questions.tolist() == [4, 2]
    assert old.changed.tolist() == [2, 1]
    assert old.text_changed.tolist() == [3, 1]
    assert result[result.side == "new"].text_changed.tolist() == [1, 1]
    assert result[result.side == "new"].text_only.tolist() == [0, 1]
    assert result[result.side == "new"].changed.tolist() == [1, 0]
    assert old.kl.mean() == pytest.approx(0.01)
    assert old.responded.tolist() == [0.75, 1]
    assert old.loss_pp.tolist() == [25, 50]
    assert old.change_pp.tolist() == [0, -50]
    assert old.gain_pp.tolist() == [25, 0]
    assert result[result.side == "new"].change_pp.tolist() == [50, 0]
    for bad in [
        dict(task=np.array([0] * 6 + [2] * 2)),
        dict(arms=np.array(["paired", "paired"])),
        dict(text_difference=np.ones((2, 7), dtype=bool)),
        dict(text_difference=np.zeros((2, 8), dtype=int)),
        dict(held_kl=np.ones((2, 7))),
        dict(held_gain=np.full((2, 8), np.nan)),
    ]:
        with pytest.raises(ValueError):
            r.by_task("inkling-trace", 2, ["oldA", "oldB", "next"], panel | bad)


def test_selected_expert_table_displays_both_rates_and_distinguishes_held_gain():
    rows = []
    task = []
    for arm in ("paired", "state"):
        for side in ("old", "new"):
            rows.append(
                dict(
                    group="inkling-trace",
                    i=5,
                    arm=arm,
                    side=side,
                    alpha_min=1e-5,
                    alpha_max=6e-5,
                    kl=0.01,
                    gain=-0.001,
                    fixed_kl=0.003,
                    fixed_gain=0.002,
                    fraction_expert_sets=0.105 if side == "old" else 0.012,
                    fraction_qv=0.0001,
                )
            )
            task.append(dict(group="inkling-trace", i=5, arm=arm, side=side, kl=0.01, nll_gain=-0.001))
    f = pd.DataFrame(rows)
    t = pd.DataFrame(task)
    result = r.matched_rows(f, t)
    assert len(result) == 2 and result[0][4:6] == ["10.500", "1.200"]
    assert result[0][-2:] == ["−1.0000", "+2.0000"]
    with pytest.raises(ValueError):
        r.matched_rows(f, t.assign(nll_gain=0.001))


def test_join_selectivity_with_scores_preserves_unreached_and_distinguishes_layout():
    e = pd.DataFrame(
        [
            dict(group="g", i=i, new=str(i), region="answer", arm=a, gap=v)
            for a, v in [("paired", 0.03), ("shuffle", 0.02)]
            for i in (1, 2)
        ]
    )
    y = pd.DataFrame(
        [
            dict(
                group="g",
                i=i,
                new=str(i),
                arm=a,
                regime=h,
                unreachable_folds=int(i == 2),
                new_change_pp=v if i == 1 else np.nan,
                new_half_change_pp=(-v if h == "primary" else v) if i == 1 else np.nan,
            )
            for a, v in [("paired", 3.0), ("shuffle", 4.0)]
            for i in (1, 2)
            for h in ("primary", "expanded")
        ]
    )
    d = r.link_switches(e, y)
    assert d.selectivity_pp.tolist() == pytest.approx([1.0, 1.0])
    assert d.iloc[0][["primary", "primary_half", "expanded", "expanded_half"]].tolist() == [-1, 1, -1, -1]
    assert np.isnan(d.iloc[1].expanded)
    for x, z in [
        (e.iloc[1:], y),
        (e, y.iloc[:-1]),
        (e, y.assign(unreachable_folds=0)),
        (e, y.assign(new="invalid")),
    ]:
        with pytest.raises(ValueError):
            r.link_switches(x, z)

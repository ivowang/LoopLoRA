from importlib import import_module
import numpy as np
import pandas as pd
import pytest

d = import_module("experiments.cross-loop-prediction-seed11.supplement")
v = import_module("experiments.cross-loop-prediction-seed11.resolution_figures")


def data():
    keys = [("inkling-crg", 4), ("inkling-trace", 5), ("inkling-trace", 6), ("inkling-trace", 7)]
    grid = pd.DataFrame(
        [
            dict(
                group=g,
                i=i,
                new=f"task{i}",
                arm=arm,
                alpha=a,
                old_kl=0 if a <= 2.0**-24 else 0.04 * a**0.09,
                new_nll_gain=0.0,
            )
            for g, i in keys
            for arm in d.RULES
            for a in d.GRID
        ]
    )
    routes = pd.DataFrame(
        [
            dict(
                group=g,
                i=i,
                side="old",
                arm=arm,
                alpha=a,
                kl=a / 10,
                fixed_kl=0.0,
                fraction_expert_sets=a / 2,
                fraction_qv=a / 200,
            )
            for g, i in [("inkling-crg", 1), ("inkling-trace", 1), *keys]
            for arm in ("paired", "state")
            for a in d.DOSES
        ]
    )
    contrasts = pd.DataFrame(
        [
            dict(
                group=g,
                regime=h,
                condition=c,
                foil="state",
                metric=m,
                n=4 if c == "positive" else 7,
                total=9 if g.endswith("crg") else 7,
                treatment=0.012,
                control=0.01,
                mean=0.002,
                lo=-0.01,
                hi=0.08,
            )
            for g in ("inkling-trace", "inkling-crg")
            for h, c, _ in d.SCOPE
            for m in ("old_kl", "new_change_pp", "new_nll_gain", "old_change_pp", "new_half_change_pp")
        ]
    )
    return dict(lines=d.small_grid(grid), traffic=routes, response_contrasts=contrasts)


@pytest.mark.parametrize(
    ("attribute", "fn", "axes"),
    [("lines", v.grid, 4), ("traffic", v.routing, 9), ("response_contrasts", v.effects, 4)],
)
def test_views_require_every_condition_and_share_an_explicit_panel(attribute, fn, axes):
    f = data()
    with pytest.raises(ValueError):
        fn(f | {attribute: f[attribute].iloc[:-1]})
    fig = fn(f)
    assert len(fig.axes) == axes
    v.p.plt.close(fig)


def test_routing_axis_includes_a_real_zero_and_covers_the_maximum():
    fig = v.p.plt.figure()
    ax = fig.subplots()
    v.rate_axis(ax, np.array([0, 1e-5, 1, 32.0]), 1e-4)
    assert ax.get_xlim()[0] <= 0 and ax.get_xlim()[1] >= 32.0
    assert 10 in ax.get_xticks()
    assert 0 in ax.get_xticks() and len(ax.get_xticks()) <= 7
    v.p.plt.close(fig)


def test_old_task_breakdown_uses_six_rules_and_the_same_tasks_on_each():
    df = pd.DataFrame(
        [
            dict(
                group=g,
                i=i,
                task=f"task{t}",
                arm=a,
                kl=0.002 * t,
                responded=0.5,
                change_pp=-0.01 * t,
                loss_pp=0.01 * t,
                side="old",
            )
            for g, i in [("inkling-crg", 4), ("inkling-trace", 5), ("inkling-trace", 6), ("inkling-trace", 7)]
            for a in d.RULES
            for t in range(i)
        ]
    )
    for bad in (df.iloc[1:], df.assign(task="same")):
        with pytest.raises(ValueError):
            v.tasks({"tasks": bad})
    fig = v.tasks({"tasks": df})
    assert len(fig.axes) == 4
    assert len(fig.axes[0].get_yticks()) == 22
    v.p.plt.close(fig)


def test_matched_panel_compares_same_amplitude_within_every_arm_and_stresses_signs():
    sample = pd.DataFrame(
        [
            dict(
                group=g,
                i=i,
                arm=a,
                side=z,
                alpha_min=1.3e-5,
                alpha_max=3.5e-5,
                fraction_expert_sets=0.02,
                fraction_qv=0.00002,
                kl=0.010 + i * 0.0001,
                fixed_kl=0.0003,
                gain=-0.01 * (i - 5),
                fixed_gain=0.004,
            )
            for g, i in [("inkling-crg", 4), ("inkling-trace", 5), ("inkling-trace", 6), ("inkling-trace", 7)]
            for a in ("paired", "state")
            for z in ("old", "new")
        ]
    )
    fig = v.matched({"matched": sample})
    assert len(fig.axes) == 4
    v.p.plt.close(fig)
    for wrong in [sample.iloc[1:], sample.assign(alpha_min=0), sample.assign(side="new")]:
        with pytest.raises(ValueError):
            v.matched({"matched": wrong})


def test_joint_response_keeps_a_column_for_every_switch():
    f = pd.DataFrame(
        [
            dict(
                group=g,
                i=i,
                selectivity_pp=1 if i == 1 else -2,
                primary=0.0,
                primary_half=-1.0,
                expanded=0.0,
                expanded_half=1.0,
            )
            for g in v.p.GROUPS
            for i in range(1, 8 if g.endswith("trace") else 10)
        ]
    )
    fig = v.joint({"joint": f})
    assert [ax.images[0].get_array().shape for ax in fig.axes] == [(5, 7), (5, 9), (5, 7), (5, 9)]
    v.p.plt.close(fig)
    with pytest.raises(ValueError):
        v.joint({"joint": f.iloc[1:]})

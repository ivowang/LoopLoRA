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
    v.p.plt.close(fig)

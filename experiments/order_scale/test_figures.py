import numpy as np
import pytest

pytest.importorskip("matplotlib")
from .figures import (
    order_grid,
    order_table,
    budget_data,
    timeline,
    index,
    effects_matrix,
    pair_grid,
    forecasts,
)
from .design import ORDERS
from .panels import BUDGETS, SUITES, OBJECTIVES


def toy():
    means = []
    effects = []
    changes = []
    for obj in OBJECTIVES:
        for n in BUDGETS:
            for i, arm in enumerate(
                ["MIX", "RR", "MCI"] + (["blocked", *ORDERS[1:]] if n == 192 else [])
            ):
                mean = {k: 55 + i for k in SUITES}
                means.append(
                    dict(objective=obj, budget=n, schedule=arm, mean=55 + i, **mean)
                )
                if arm == "MIX":
                    continue
                for k in (*SUITES, "mean"):
                    for other in ("MIX", "RR") if arm == "MCI" else ("MIX",):
                        value = i - int(other == "RR")
                        effects.append(
                            dict(
                                objective=obj,
                                budget=n,
                                contrast=f"{arm}-{other}",
                                task=k,
                                difference=value,
                                lo=value - 1,
                                hi=value + 1,
                            )
                        )
        for pos in range(1, 4):
            for k in SUITES[:3]:
                a, b = pos - 2, 0 if pos == 3 else -1
                changes.append(
                    dict(
                        objective=obj,
                        task=k,
                        position=pos,
                        own=a,
                        after=b,
                        gap=a + b,
                        after_lo=b - 0.5,
                        after_hi=b + 0.5,
                    )
                )
    return means, effects, changes


def test_inputs():
    means, effects, changes = toy()
    grid = order_grid(means, effects, "sft")
    assert grid.shape == (9, 6) and np.all(grid[-1] == 55)
    assert np.all(grid[-2] == 1) and np.all(grid[-3] == 3)
    assert budget_data(effects, "sft", "math").shape == (3, 3, 3)
    assert np.allclose(budget_data(effects, "rl", "mean")[:, :, 0], [[2, 1, 1]] * 3)
    time = timeline(changes, "rl", "if")
    assert time.shape == (3, 5) and time[-1, 1] == 0
    assert time[0, 2] == -2
    with pytest.raises(ValueError):
        timeline(changes[1:], "sft", "math")
    changes[0]["after"] = 0
    with pytest.raises(ValueError):
        timeline(changes, "sft", "math")
    with pytest.raises(ValueError):
        order_grid(means + means, effects, "rl")
    effects[0]["difference"] = 4
    with pytest.raises(ValueError):
        budget_data(effects, "sft", "math")


def test_checks():
    with pytest.raises(ValueError):
        index([dict(key="a")] * 2, ("key",))
    rows = [
        dict(suite=k, contrast=c, seed="all", target="sft", diff=1, lo=-1, hi=2)
        for k in ("a", "b")
        for c in ("MCI-MIX", "RR-MIX")
    ]
    assert effects_matrix(rows, "sft", ["a", "b"]).shape == (2, 2, 3)
    with pytest.raises(ValueError):
        effects_matrix(rows[:-1], "sft", ["a", "b"])
    with pytest.raises(ValueError):
        pair_grid([], "rl", "MCI-MIX")
    with pytest.raises(ValueError):
        forecasts([], "rl")


def test_figure_ready():
    import matplotlib.pyplot as plt
    from experiments.exposure_dynamics.figures import style

    means, effects, _ = toy()
    with plt.rc_context(style()):
        fig = order_table(means, effects)
        assert len(fig.axes) >= 2
        plt.close(fig)


def test_branch_plot_input_guard():
    from .figures import branch_arrays
    from .branches import tables
    from .test_compare import example
    from .compare import Study
    from .panels import registry, QuestionPanel

    s = example()
    keys = registry()

    def f(x):
        return np.repeat(x[:1], len(keys), 0)

    p = {
        k: QuestionPanel(k, z.categories, z.ids, f(z.success), f(z.aux), z.first_gold)
        for k, z in s.panels.items()
    }
    _, hist, d = tables(Study(keys, p))
    z, v = branch_arrays(hist, d)
    assert z.shape == (6, 4) and v.shape == (6, 2, 3)
    assert not v.any()
    for r in hist:
        r["n_paths"] += 1
    with pytest.raises(ValueError):
        branch_arrays(hist, d)

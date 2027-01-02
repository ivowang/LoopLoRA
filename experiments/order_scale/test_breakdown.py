import numpy as np
from .compare import effects
from .test_compare import example
from .breakdown import (
    trajectories,
    panels,
    breakdown,
    grouped,
    preferences,
    key_positions,
    per_schedule,
    averaging,
)


def test_warm_identities():
    s = example()
    z = breakdown(s, intervals=False)
    raw = next(
        r
        for r in effects(s, False)
        if (r["contrast"], r["budget"], r["task"]) == ("blocked-MIX", 192, "mmlu_pro")
    )
    b = [
        r
        for r in z
        if (r["task"], r["schedule"], r["budget"]) == ("mmlu_pro", "blocked", 192)
    ]
    assert len(b) == 3
    assert np.isclose(sum(x["difference"] for x in b), raw["difference"], atol=3e-6)
    assert sum(x["questions"] for x in b) == 72
    assert all(
        np.isclose(x["wins"] - x["losses"], x["difference"], atol=3e-6) for x in b
    )
    internal = [
        r for r in z if (r["task"], r["schedule"], r["budget"]) == ("mean", "MCI", 48)
    ]
    assert sum(x["questions"] for x in internal) == 108


def test_schedules():
    s = example()
    stages = trajectories(s)
    assert len(stages) == 3 * 8 * 4
    assert len(per_schedule(s)) == 3 * (12 + 6)
    assert len(averaging(s)) == 18
    for r in stages:
        assert np.isclose(
            r["mean"], np.mean([r[k] for k in ("math", "code", "if")]), atol=1.1e-6
        )
    rows = key_positions(s, False)
    assert len(rows) == 3 * 3
    for row in rows:
        assert abs(row["gap"] - row["own"] - row["after"]) < 2e-6
        if row["position"] == 3:
            assert row["after"] == 0


def test_subgroups():
    s = example()
    z = grouped(s, False)
    assert any(r["category"] == "b" for r in z)
    q = preferences(s, False)
    assert all(
        abs(r["a_share"] - r["mixed_a_share"] - r["difference"]) <= 2e-6 for r in q
    )
    assert len(panels(s)) > 0

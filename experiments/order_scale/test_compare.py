import numpy as np
import pytest
from .design import ORDERS
from .panels import SUITES, MMLU, registry, QuestionPanel
from .compare import (
    Study,
    schedules,
    effects,
    development,
    positions,
    CORE,
    MACRO,
    ALL,
    window,
    transition,
    aggregates,
)


def example():
    rng = np.random.default_rng(2)
    seeds = (211, 307, 401)
    keys = registry(seeds, ("rl",))
    m = len(keys)
    panels = {}
    for s in SUITES:
        n = 72 if s == MMLU else 36
        success = rng.integers(0, 2, (m, n))
        aux = rng.integers(0, 2, (m, n))
        category = ["all"] * n
        if s == MMLU:
            category = ["a", "b"] * (n // 2)
        ids = np.arange(n)
        first = np.zeros(n, int)
        if s == MMLU:
            ids[1] = 0
            aux[success == 1] = 0
        panels[s] = QuestionPanel(s, category, ids, success, aux, first)
    return Study(keys, panels, seeds, ("rl",))


def test_shapes():
    s = example()
    assert s.Y[MACRO].shape == (82, 3, 36)
    assert s.Y[MMLU].shape == (82, 72)
    assert s.Y["mmlu_grouped"].shape == (82, 71)
    assert set(s.Y) == set(ALL)
    assert len(schedules(192)) == 12
    assert len(schedules(48)) == 3
    a = s.mean("rl", 211, "blocked", 192)
    b = sum(s.mean("rl", 211, x, 192) for x in ORDERS) / 6.0
    assert np.allclose(a, b)
    with pytest.raises(ValueError):
        s.mean("rl", 211, "CIM", 48)


def test_pairs():
    s = example()
    rows = effects(s, intervals=False)

    def select(k, n):
        return next(
            r
            for r in rows
            if r["budget"] == n and r["task"] == k and r["contrast"] == "MCI-MIX"
        )

    for k in ALL:
        a, mid, b, d = (select(k, n) for n in (48, 96, 192, "192-48"))
        assert np.isclose(b["difference"] - a["difference"], d["difference"], atol=2e-6)
        assert np.isclose(
            mid["difference"], np.mean([mid[str(t)] for t in s.seeds]), atol=2e-6
        )
    assert np.isclose(
        select(MACRO, 192)["difference"],
        np.mean([select(k, 192)["difference"] for k in CORE]),
        atol=2e-6,
    )


def test_transitions():
    x = np.array([0, 1, 0, 1])
    y = np.array([1, 0, 0, 1])
    assert transition(x, y) == dict(lost=1, gained=1, kept=1, neither=1)
    assert window("IMC", "math") == 2
    assert window("ICM", "math") == 3
    s = example()
    z = development(s)
    assert len(z) == 3 * 6 * 3
    for row in z:
        assert row["after"] + row["gained"] - row["lost"] == row["final"]
        assert row["after"] - row["before"] == row["gain"]
        if row["position"] == 3:
            assert row["after"] == row["final"]


def test_aggregates():
    s = example()
    q = aggregates(s)
    assert len(q) == 3 * 2 * 3
    assert all(x["n"] == 108 for x in q)
    assert all(x["final"] - x["immediate"] == x["gained"] - x["lost"] for x in q)
    assert len(positions(s)) == 9

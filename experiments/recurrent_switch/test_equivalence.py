"""A global coefficient, a per-task coefficient and an item oracle have nested support."""

import numpy as np
import pytest


def test_same_rates_do_not_imply_same_questions():
    from .equivalence import assess

    target = np.array([[1, 0], [1, 0]])
    u = np.stack([1 - target, np.ones_like(target)], axis=-1)
    d, p = assess(target, u, (0, 1))
    assert (d["fixed"], d["task"], d["item"]) == (2, 2, 2)
    assert d["best_score"] == 0 and d["score_L1"] == 0 and d["score_hamming"] == 4
    assert d["cancelled"] == 4 and d["best_fixed"] == 1
    assert d["none_correct"] == 0 and d["all_correct"] == 2
    assert p[0]["old_gain"] == 1 and p[0]["old_loss"] == 1


def test_task_and_item_relaxations():
    from .equivalence import assess

    target = np.array([[1, 1, 1], [0, 0, 0]])
    u = np.stack([np.zeros_like(target), np.ones_like(target)], axis=-1)
    d, _ = assess(target, u, (0, 8))
    assert d["fixed"] == 3 and d["task"] == 0 and d["item"] == 0
    assert d["best_fixed"] == 0 and d["old_best"] == 8 and d["new_best"] == 0
    target = np.array([[0, 0, 1], [1, 0, 1]])
    d, _ = assess(target, u, (0, 8))
    assert (d["fixed"], d["task"], d["item"]) == (3, 2, 0)
    assert d["fixed"] == d["shared_cost"] + d["task_cost"] + d["item"]


def test_item_oracle_failure_signs_and_tie():
    from .equivalence import assess

    target = np.array([[1, 0], [1, 0]])
    u = np.repeat((1 - target)[:, :, None], 2, axis=2)
    d, _ = assess(target, u, (2, 6))
    assert d["fixed"] == d["item"] == 4
    assert d["none_correct"] == d["all_correct"] == 2
    assert d["best_fixed"] == d["best_score"] == 2
    assert d["old_none_correct"] == d["new_all_correct"] == 1


@pytest.mark.parametrize("bad", ["shape", "values", "duplicates", "size", "empty", "unsorted"])
def test_invalid_inputs(bad):
    from .equivalence import assess

    y = np.zeros((2, 3), int)
    u = np.zeros((2, 3, 2), int)
    grid = (0, 8)
    if bad == "shape":
        y = y[:1]
    if bad == "values":
        u[0, 0, 0] = 2
    if bad == "duplicates":
        grid = (0, 0)
    if bad == "size":
        grid = (0, 1, 2)
    if bad == "empty":
        u = u[:, :, :0]
        grid = ()
    if bad == "unsorted":
        grid = (8, 0)
    with pytest.raises(ValueError):
        assess(y, u, grid)


def test_controls_excluded_and_endpoints_shared():
    from .equivalence import tables
    from .frontier_math import SHAPE, U

    y = np.zeros(SHAPE, np.int8)
    y[:, :, :, U[4]] = 1
    y[:, :, :, 12] = 1
    result = tables(y)
    assert len(result["equivalence-full"]) == 3 * 16
    assert len(result["equivalence-grid"]) == 3 * (7 + 14)
    assert len(result["equivalence-pairs"]) == 3 * (16 * 9 + 21 * 8)
    (full,) = [
        r for r in result["equivalence-full"] if r["mask"] == "1100" and r["budget"] == 16000
    ]
    assert full["fixed"] == 0 and full["best_fixed"] == 4
    leave = [
        r
        for r in result["equivalence-grid"]
        if r["omitted"] == 4 and r["mask"] in ("u4", "1100")
    ]
    assert len(leave) == 6 and all(r["fixed"] == r["item"] == 512 for r in leave)
    assert all(r["eighths"] != r["omitted"] for r in result["equivalence-pairs"])
    assert all(
        r["fixed"] == 0 for r in result["equivalence-full"] if r["mask"] in ("0000", "1111")
    )


def test_nested_minima_match_brute_force():
    from .equivalence import assess
    from itertools import product

    rng = np.random.default_rng(71)
    for _ in range(10):
        y = rng.integers(2, size=(2, 3))
        u = rng.integers(2, size=(2, 3, 3))
        row, _ = assess(y, u, (0, 4, 8))

        def compare(p):
            return sum(u[j, i, p[3 * j + i]] != y[j, i] for j in range(2) for i in range(3))

        assert row["fixed"] == min(compare([a] * 6) for a in range(3))
        assert row["task"] == min(
            compare([a] * 3 + [b] * 3) for a, b in product(range(3), repeat=2)
        )
        assert row["item"] == min(compare(p) for p in product(range(3), repeat=6))

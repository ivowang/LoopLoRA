import numpy as np
import pytest
from .panels import QuestionPanel, MMLU
from .transfer import (
    packed,
    unpacked,
    base_rows,
    paired,
    natural,
    endpoint_keys,
    SIZES,
    ART,
    positions,
)


def test_frequency_lossless_without_item_ids():
    y = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [1, 0, 1, 0]])
    a = np.array([[1, 1, 1, 0], [1, 0, 1, 0], [0, 0, 0, 0]])
    r = packed("math500", y, a)
    assert len(r) == 3 and sorted(x["n"] for x in r) == [1, 1, 2]
    z, v = unpacked("math500", r, 3, 4)
    assert packed("math500", z, v) == r
    assert sorted(zip(*y, *a)) == sorted(zip(*z, *v))
    for bad in (
        r[:-1],
        r + r[:1],
        [dict(r[0], n=0), *r[1:]],
        [dict(r[0], aux="ff"), *r[1:]],
    ):
        with pytest.raises(ValueError):
            unpacked("math500", bad, 3, 4)
    with pytest.raises(ValueError):
        packed("math500", y, a[:2])
    assert len(SIZES) == 10 and ART == "arc_challenge_test"


def test_fixed_subset_and_counts():
    keys = endpoint_keys()
    assert len(keys) == len(set(keys)) == 19 and keys[0] == "start"
    assert all(q.endswith("@192") for q in keys[1:])
    assert [keys[i] for i in positions(keys, "rl", "MIX")] == [
        f"{s}-rl-MIX@192" for s in (211, 307, 401)
    ]
    y = np.zeros((19, 4), dtype=np.uint8)
    y[0] = [1, 0, 0, 1]
    y[positions(keys, "sft", "MCI")] = [[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 0]]
    y[positions(keys, "sft", "MIX")] = [[0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 0, 0]]
    stats = base_rows(keys, "gsm8k", y)
    assert len(stats) == 25
    assert (stats[0]["hit"], stats[0]["n"]) == (2, 4)
    staged = next(
        r
        for r in stats
        if r["target"] == "sft" and r["order"] == "MCI" and r["seed"] == "all"
    )
    assert (
        staged["hit"] == 5
        and staged["n"] == 12
        and staged["lost"] == 4
        and staged["gained"] == 3
    )
    effects = paired(keys, "gsm8k", y)
    assert len(effects) == 24
    one = next(
        r
        for r in effects
        if r["target"] == "sft" and r["contrast"] == "MCI-MIX" and r["seed"] == "all"
    )
    assert (one["wins"], one["losses"], one["n"]) == (4, 3, 12)
    assert (
        one["diff"] == pytest.approx(100 / 12) and one["lo"] < one["diff"] < one["hi"]
    )
    assert one["questions"] == 4
    assert one["warm_right_net"] + one["warm_wrong_net"] == 1
    assert all(r["lo"] == r["hi"] == 0 for r in effects if r["target"] == "rl")


def test_existing_choice_reorder():
    y = np.array([[1, 0, 1, 0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 1, 0, 0, 0, 0]])
    a = np.array([[0, 0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0, 0]])
    g = np.array([0, 0, 1, 0, 1, 0, 0, 0, 0])
    p = QuestionPanel(MMLU, ["a"] * 9, [3, 8, 8, 3, 9, 9, 6, 6, 7], y, a, g)
    rows = natural(["start", "test"], p, 4, 2)
    assert len(rows) == 6
    first = next(r for r in rows if r["key"] == "test" and r["subset"] == "A")
    assert (first["both"], first["one"], first["neither"]) == (0, 2, 0)
    assert first["a_correct"] == first["other_correct"] == 1 and first["diff"] == 0
    first = next(r for r in rows if r["key"] == "start" and r["subset"] == "non-A")
    assert first["one"] == 2 and first["diff"] == ""
    with pytest.raises(ValueError):
        natural(["start", "test"], p, 4, 3)
    with pytest.raises(ValueError):
        natural(["start", "test"], p, 5, 2)


def test_paired_shape_and_negative():
    k = endpoint_keys()
    y = np.zeros((19, 4), dtype=np.uint8)
    y[positions(k, "sft", "MIX")] = 1
    row = next(
        r
        for r in paired(k, "a", y)
        if r["contrast"] == "MCI-MIX" and r["target"] == "sft"
    )
    assert row["diff"] == row["lo"] == row["hi"] == -100
    with pytest.raises(ValueError):
        paired(k, "x", y[:2])
    with pytest.raises(ValueError):
        base_rows(k, "x", y + 1)

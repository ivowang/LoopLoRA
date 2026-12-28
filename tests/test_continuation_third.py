"""Strict readouts at the *observed* error are different from an exit anchor."""
import pytest


@pytest.mark.parametrize("gap,tied,same,expected", [
    (1, False, False, "correct"), (-1, False, True, "same"),
    (-2, False, False, "different"), (0, True, False, "tie"),
    (-1, True, False, "tie"),
])
def test_classes_at_error(gap, tied, same, expected):
    from experiments.loop_continuation.third import classify
    assert classify(gap, tied, same) == expected


@pytest.mark.parametrize("gap,tied,same", [
    (1, True, False), (1, False, True), (-2, True, True), (0, False, False),
    (float("nan"), False, True), (float("inf"), False, False),
])
def test_invalid_top_or_tie(gap, tied, same):
    from experiments.loop_continuation.third import classify
    with pytest.raises(ValueError):
        classify(gap, tied, same)


def test_summary_requires_call_eight_strictly_positive_and_complete_partition():
    from experiments.loop_continuation.third import count
    x = count([("correct", 1, 0), ("same", 0, 1), ("same", 2, -1), ("different", 1, 2), ("tie", -2, -2)])
    assert (x["n"], x["restored"], x["same"], x["restored_same"]) == (5, 2, 2, 1)
    assert x["restored_correct"] == x["restored_tie"] == 0
    assert x["restored_different"] == 1
    assert x["prefix"] == 3 and x["both"] == 1
    assert x["prefix_same"] == 1 and x["both_same"] == 0
    assert x["prefix_different"] == x["both_different"] == 1
    assert count([])["n"] == 0
    with pytest.raises(ValueError):
        count([("other", 1, 1)])

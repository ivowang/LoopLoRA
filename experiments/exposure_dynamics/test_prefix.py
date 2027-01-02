"""Each of the sixteen before/after verdict transitions has a unique interpretation."""

from itertools import product
import pytest


def test_each_transition_uses_the_progress_matched_control():
    from .prefix import describe

    for s, m, f, g in product((0, 1), repeat=4):
        d = describe({(s, m, f, g): 5})
        assert d["questions"] == 5
        assert d["first_gap"] == 5 * (s - m)
        assert d["serial_change"] == 5 * (f - s)
        assert d["mixed_change"] == 5 * (g - m)
        assert d["final_gap"] == 5 * (f - g)
        assert d["serial_up"] - d["serial_down"] == d["serial_change"]
        assert d["mixed_up"] - d["mixed_down"] == d["mixed_change"]
        if f != g:
            side = "serial" if f else "mixed"
            source = (
                "stable"
                if (s, m) == (f, g)
                else "both"
                if (s != f and m != g)
                else "serial"
                if s != f
                else "mixed"
            )
            assert d[f"{side}_via_{source}"] == 5
            assert d["created"] == 5 * (s == m)
        else:
            assert d["disputes"] == 0 and d["resolved"] == 5 * (s != m)


def test_balanced_score_can_have_asymmetric_sources():
    from .prefix import describe

    d = describe({(1, 1, 1, 0): 4, (0, 0, 0, 1): 3, (1, 1, 0, 1): 1})
    assert d["final_gap"] == 0
    assert d["serial_via_mixed"] == 4 and d["mixed_via_mixed"] == 3
    assert d["created"] == 8 and d["serial_down"] == 1
    assert d["created_mixed_pct"] == 87.5


def test_reversal_cannot_count_as_new_disagreement():
    from .prefix import describe

    d = describe({(1, 0, 0, 1): 3, (1, 1, 1, 1): 2})
    assert d["created"] == 0 and d["mixed_via_both"] == 3 and d["created_mixed_pct"] is None


def test_history_does_not_count_transient_disagreements_as_new_at_the_end():
    from .prefix import summarize_paths, describe

    freq = {("101", "011"): 3, ("100", "110"): 1}
    c = summarize_paths(freq, -1)
    assert c == {(1, 0, 1, 1): 3, (1, 1, 0, 0): 1}
    assert describe(c)["resolved"] == 3
    assert describe(summarize_paths(freq, 1))["mixed_via_both"] == 3


@pytest.mark.parametrize(
    "bad", ["tasks", "duplicate", "count", "length", "wrongcode", "anchor", "version"]
)
def test_unmatched_paths_rejected(bad):
    from .prefix import validate_paths
    from .schema import FULL, TASKS, METHODS

    rows = [
        dict(method=m, budget=b, task=t, serial="0" * (10 - i), mixed="0" * (10 - i), count=256)
        for b in FULL
        for i, t in enumerate(TASKS)
        for m in METHODS
    ]
    validate_paths(rows)
    if bad == "tasks":
        rows.pop()
    elif bad == "duplicate":
        rows.append(rows[-1].copy())
    elif bad == "count":
        rows[10]["count"] = 255
    elif bad == "length":
        rows[2]["serial"] = "0"
    elif bad == "wrongcode":
        rows[4]["serial"] = "4" * 8
    elif bad == "anchor":
        rows[0]["serial"] = "1" * 10
    elif bad == "version":
        rows[3]["mixed"] = "1" * 9
    with pytest.raises(ValueError):
        validate_paths(rows)


def test_original_mixed_and_two_serials_align():
    from .prefix_source import histories
    from .prefix import build

    tables = build(histories())
    assert len(tables["prefix-gap"]) == 120
    assert len(tables["prefix-cells"]) == 1920
    for r in tables["prefix-gap"]:
        if r["task"] == "ab":
            assert r["mixed_change"] == r["serial_change"] == r["created"] == r["resolved"] == 0
        if r["task"] == "binary_alternation" and r["budget"] == 128000:
            assert r["mixed_first"] == 174 and r["mixed_last"] == 91
        if r["task"] == "first9" and r["budget"] == 256000 and r["method"] == "inflora":
            assert r["final_gap"] == 3 and r["disputes"] == 249


def test_triple_anchor_and_inclusion_exclusion():
    from .prefix import unanimous

    # From a common success, each of the eight terminal verdict combinations occurs once.
    h = {(1, 1, 1, *end): 1 for end in product((0, 1), repeat=3)}
    h[1, 0, 0, 1, 0, 1] = 5
    result = unanimous(h, 1)
    assert result["questions"] == 8
    assert result["plain_change"] == result["inflora_change"] == result["mixed_change"] == 4
    assert result["mixed_alone"] == result["plain_alone"] == result["inflora_alone"] == 1
    assert result["plain_disputes"] == result["inflora_disputes"] == 4
    assert unanimous(h, 0)["questions"] == 0


def test_agreement_denominator_and_intersection_are_accounted_for():
    from .prefix import describe

    r = describe(
        {(1, 1, 0, 1): 8, (1, 1, 1, 0): 2, (0, 0, 1, 1): 4, (1, 0, 0, 1): 1, (1, 0, 0, 0): 2}
    )
    assert r["agreed"] == 14
    assert r["serial_on_agreed"] == 12 and r["mixed_on_agreed"] == 6
    assert r["both_on_agreed"] == 4
    assert r["created"] == 10 and r["created_mixed_pct"] == 20

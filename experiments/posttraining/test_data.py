from collections import Counter
from .data import CodeIndex
import pytest

from .data import fingerprint, Similarity, turns, split_verified, schedule_hashes, prepared_prompt


def test_visible_input_drops_assistant():
    row = {
        "messages": [
            {"role": "user", "content": "a math question"},
            {"role": "assistant", "content": "GOLD"},
        ]
    }
    assert turns(row) == "a math question"
    assert "GOLD" not in prepared_prompt("math", turns(row))
    row["messages"].append({"role": "user", "content": "More"})
    with pytest.raises(ValueError):
        turns(row)


def test_code_semantics_conservative_exclusion():
    index = CodeIndex(["goHome"])
    assert index.match_or_add(dict(function="Go_home", inputs=[[]], outputs=[2])) == "public/function"
    assert index.match_or_add(dict(function="add", inputs=["1", "2"], outputs=["3", "4"])) is None
    assert index.match_or_add(dict(function="add", inputs=["5"], outputs=["4"])) == "pilot/function"
    assert (
        index.match_or_add(dict(function="different", inputs=["2", "1"], outputs=["4", "3"]))
        == "pilot/tests"
    )
    assert index.match_or_add(dict(function=None, inputs=["1", "2"], outputs=["2", "3"])) is None
    assert index.match_or_add(dict(function=None, inputs=["1", "2"], outputs=["3", "5"])) is None


def test_multiple_different_tests_required():
    index = CodeIndex([])
    for inputs, outputs in [(["1"], ["2"]), (["1", "3"], ["2", "2"]), (["1", "3"], ["2", " 2\n"])]:
        assert (
            index.match_or_add(dict(function=None, inputs=inputs, outputs=outputs)) == "constant_tests"
        )


def test_exclusion_ignores_presentation_and_overlap():
    assert fingerprint(" Quiz  $4 + 5$! ") == fingerprint("QuIz 4 \\+  5")
    q = "An ant moves from the top of a large house to the edge of the garden"
    ix = Similarity()
    ix.add(q, "public")
    assert ix.match(q.upper() + "!") == "public"
    assert ix.match("Solve this: " + q + " in one paragraph.") == "public"
    assert not ix.match("An ant at the edge of the forest is trying to lift a rock")
    ix.add("Two plus two", "private")
    assert ix.match("TWO + Plus two!") == "private"


def test_strata_produce_exact_counts():
    rows = [
        dict(domain="code", source="s" + str(i % 2), rate=(i % 3) * 0.5, uid=str(i)) for i in range(1280)
    ]
    sets = split_verified(rows)
    assert {k: len(v) for k, v in sets.items()} == dict(train=768, warm=384, dev=96, check=32)
    assert len({r["uid"] for s in sets.values() for r in s}) == len(rows)
    assert split_verified(rows) == sets
    assert all(
        abs(Counter(r["source"] for r in items)["s1"] - len(items) // 2) <= 2 for items in sets.values()
    )


def test_schedules():
    source = {d: [{"uid": f"{d}-{i}"} for i in range(768)] for d in ("math", "code", "if")}
    hashes = schedule_hashes(source)
    assert hashes["mixed"] != hashes["seq"]
    source["code"][0]["uid"] = "math-0"
    with pytest.raises(ValueError):
        schedule_hashes(source)

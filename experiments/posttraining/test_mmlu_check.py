import pytest
from copy import deepcopy

from .mmlu_check import (
    assign,
    rotate,
    decode_tokens,
    screened_out,
    clean_rows,
    validate_slots,
)
from .mmlu_stats import measurements, split_on_a


def raw(k, g):
    return {
        "options": [f"text {x}" for x in range(k)],
        "answer": chr(65 + g),
        "question": "example",
        "answer_index": g,
    }


def test_rotate_and_align():
    for k in range(3, 11):
        for g in range(k):
            x = raw(k, g)
            original = deepcopy(x)
            for j in range(k):
                row = rotate(x, j)
                assert x == original
                assert row["options"][row["answer_index"]] == x["options"][g]
                assert row["answer_index"] == (g + j) % k and row["answer"] == chr(
                    65 + (g + j) % k
                )
                assert rotate(row, (-j) % k) == x
    with pytest.raises(ValueError):
        rotate(raw(4, 1), 4)
    with pytest.raises(ValueError):
        rotate(dict(raw(4, 1), answer="D"), 1)


def test_screening():
    x = raw(4, 0)
    assert not screened_out(x)
    for option in ("Any of the Above", "A and B", "the last one", "first", " text 2 "):
        assert screened_out(dict(x, options=[option, *x["options"][1:]]))


def test_shards_and_rows():
    ids = [assign(j) for j in range(12032)]
    assert [ids.count(i) for i in range(4)] == [3072] * 3 + [2816]
    assert assign(2047) == 3 and assign(2048) == 0
    row = {"p": [1], "allow": [22, 24, 29], "uid": "toy", "truth": 42}
    assert clean_rows([row]) == [{"p": [1], "allow": [22, 24, 29]}]
    assert decode_tokens([row], [24]) == [1]
    with pytest.raises(ValueError):
        decode_tokens([row], [1])
    with pytest.raises(ValueError):
        decode_tokens([row], [])


def test_validation():
    mask = [1, 2, 3]
    lengths = [3, 3, 4, 3]
    slots = [[1, 2, 3], [1, 2, 3], [1, 2, 3], [2]]
    validate_slots(mask, lengths, slots)
    for bad in (slots[:-1], [*slots, []], [*slots[:-1], [1]], [[2, 1, 3], *slots[1:]]):
        with pytest.raises(ValueError):
            validate_slots(mask, lengths, bad)


def test_choices_by_question():
    # A content-following prediction, always-A, and permanently wrong content.
    rows = measurements([1, 1, 0], [[1, 2, 0], [0, 0, 0, 0], [1, 2, 0]])
    assert list(rows["original"]) == [1, 0, 0]
    assert list(rows["accuracy"]) == [1, 0.25, 0]
    assert list(rows["choose_A"]) == pytest.approx([1 / 3, 1, 1 / 3])
    assert list(rows["wrong_A"]) == [0, 1, 0.5]
    assert list(rows["invariant"]) == [1, 0, 1]
    assert list(rows["always_correct"]) == [1, 0, 0]
    for bad in [[1, -1, 0], [1, 2, 3], [0, 0]]:
        with pytest.raises(ValueError):
            measurements([1], [bad])
    with pytest.raises(ValueError):
        measurements([2], [[1, 0, 0], [1, 1, 1]])


def test_a_counts():
    s = [0, 1, 0, 2, 0]
    m = [2, 0, 0, 1, 1]
    gt = [2, 1, 0, 1, 0]
    out = {r["stratum"]: r for r in split_on_a(gt, s, m)}
    assert out["only_seq"]["n"] == 2 and out["only_seq"]["net"] == 0
    assert out["both"]["n"] == out["neither"]["n"] == 1
    assert out["gold_A"]["net"] == 1 and out["gold_nonA"]["net"] == -1
    assert out["only_mixed"]["net"] == 1


def test_fixed_reference_checks_each_public_hash(tmp_path, monkeypatch):
    from . import mmlu_report as report

    expected = dict(
        point="start",
        suite="mmlu_pro",
        mode="external",
        depth="4",
        draw_sha="fixed-generations",
        score_sha="fixed-scores",
    )
    monkeypatch.setattr(report, "root", lambda: tmp_path)
    monkeypatch.setattr(report, "read", lambda path: {"settings": {}})
    monkeypatch.setattr(report, "uncompress", lambda path: [])
    monkeypatch.setattr(
        report,
        "table",
        lambda name: [
            expected if name == "fixed-decode" else dict(expected, score_sha="primary")
        ],
    )
    monkeypatch.setattr(report, "panel_scores", lambda path: ([], dict(expected)))
    assert report.reference([], "start", "fixed") == []
    for field in ("draw_sha", "score_sha"):
        altered = dict(expected)
        altered[field] = "other-file"
        monkeypatch.setattr(report, "panel_scores", lambda path: ([], altered))
        with pytest.raises(ValueError):
            report.reference([], "start", "fixed")


def test_validate_and_reject_incomplete_choices():
    from .mmlu_report import verify_lengths, collect_shard

    raw_items = [raw(4, 0), raw(3, 2)]
    original = [[0, 1, 2, 3], [2, 0, 1]]
    verify_lengths(raw_items, original)
    for pred in ([[0, 1, 2], [2, 0, 1]], [[0, 1, 2, 3]], [[1, 2, 3, 4], [2, 0, 1]]):
        with pytest.raises(ValueError):
            verify_lengths(raw_items, pred)
    choices = [[], []]
    slots = [[0, 1], [0, 1], [0, 1], [0]]
    parts = [[dict(allow=[5, 6, 7, 8], uid=str(i)) for i in active] for active in slots]
    record = dict(
        tokens=[[5, 7], [6, 5], [7, 6], [8]], elapsed=[1.0] * 4, point="start", qkv="ok"
    )
    collect_shard(choices, parts, slots, record, {"point": "start", "qkv": "ok"})
    assert choices == original
    with pytest.raises(ValueError):
        collect_shard(choices, parts, slots, record, {"point": "start", "qkv": "ok"})
    for bad in (
        dict(record, qkv="other"),
        dict(record, elapsed=[1.0, 0.0, 1.0, 1.0]),
        dict(record, point="other"),
        dict(record, tokens=record["tokens"][:-1]),
    ):
        with pytest.raises(ValueError):
            collect_shard([[], []], parts, slots, bad, {"point": "start", "qkv": "ok"})


def test_grouping_weights_and_matched_deltas():
    from .mmlu_stats import grouping, average, contrasts

    items = [raw(3, 0), rotate(raw(3, 0), 1), raw(4, 2)]
    buckets = grouping(items, "grouped")
    assert len(buckets) == 2
    f = average({"x": [1.0, 0.0, 0.0]}, buckets)
    assert list(f["x"]) == [0.5, 0.0]
    a = measurements([0, 1, 2], [[0, 1, 2], [0, 0, 0], [2, 0, 1, 2]])
    b = measurements([0, 1, 2], [[0, 1, 2], [1, 2, 0], [2, 0, 1, 2]])
    effects = contrasts(average(a, buckets), average(b, buckets))
    assert effects["original"]["diff"] == pytest.approx(-25)
    assert effects["accuracy"]["diff"] == pytest.approx(-100 / 6)
    assert effects["gap_change"]["diff"] == pytest.approx(100 / 12)
    assert len(grouping(items, "all")) == 3
    with pytest.raises(ValueError):
        grouping(items, "unknown")


def test_position_recovery():
    from .mmlu_stats import positions

    out = positions([1, 2], [[1, 2, 0], [0, 0, 0]], 3)
    assert [(row["hit"], row["select"], row["wrong"]) for row in out] == [
        (2, 4, 2),
        (1, 1, 0),
        (1, 1, 0),
    ]
    assert all(row["n"] == 2 for row in out)
    with pytest.raises(ValueError):
        positions([1, 2], [[1, 2, 0], [0, 0]], 3)


def test_grouped_representation_does_not_create_win():
    from .mmlu_stats import average, contrasts

    grouped = [[0, 1]]
    a = average(dict(original=[0, 0], accuracy=[0.1, 0.2]), grouped)
    b = average(dict(original=[0, 0], accuracy=[0.3, 0]), grouped)
    for x in contrasts(a, b).values():
        assert x["win"] == x["loss"] == 0 and x["tie"] == 1


def test_mmlu_plot_units_and_table_checks():
    from .mmlu_publish import position_curves, contrasts_line

    pop = [
        {"letter": chr(65 + j), "n": 20, "hit": 10, "select": 20, "wrong": 10}
        for j in range(10)
    ]
    c = position_curves(pop)
    assert list(c[0]) == [50] * 10
    assert list(c[1]) == pytest.approx([100 / 18] * 10)
    with pytest.raises(ValueError):
        position_curves(pop[:-1])
    with pytest.raises(ValueError):
        position_curves([dict(pop[0], select=25), *pop[1:]])
    with pytest.raises(ValueError):
        position_curves([pop[0], *pop[:-1]])
    rows = [
        dict(metric=k, diff=d, first=d + s, second=s, n=100, low=d - 2, high=d + 2)
        for k, d, s in [("original", 1, 40), ("accuracy", 3, 38), ("gap_change", 2, -2)]
    ]
    assert "−1.00" in contrasts_line("例", rows)
    with pytest.raises(ValueError):
        contrasts_line("例", [*rows[:2], dict(rows[2], diff=4)])

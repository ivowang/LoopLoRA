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

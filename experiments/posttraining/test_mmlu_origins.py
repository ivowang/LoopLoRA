from collections import Counter

import pytest

from .mmlu_origins import patterns, summarize, verify


def test_wrong_a_on_each_side_and_common_start():
    gold = [2, 2, 1, 0, 1, 2]
    options = [3] * len(gold)
    values = [
        [2, 2, 0, 2, 0, 1],
        [2, 1, 0, 0, 1, 0],
        [0, 2, 1, 0, 1, 2],
    ]
    rows = patterns(gold, options, *[[[x] for x in v] for v in values])
    p = summarize(rows, len(gold), False)
    assert p["hit"]["share"] == pytest.approx(100 / 3)
    assert p["hit"]["diff"] == 0
    assert p["hit"]["wrong_a"] == pytest.approx(100 / 6)
    assert p["error_a"]["seq_only"] == 0
    assert p["error_a"]["mix_only"] == pytest.approx(100 / 6)
    assert p["error_a"]["wrong_a"] == pytest.approx(-100 / 6)
    assert p["error_other"]["diff"] == pytest.approx(-100 / 6)
    assert p["error_other"]["first"] == pytest.approx(100 / 6)
    verify(p, 100 / 3, 50, 500 / 6)
    with pytest.raises(ValueError):
        verify(p, 100 / 3, 50, 66)


def test_rotate_inside_each_question_and_zero_pad_groups():
    # Question 1's warm prediction is always A. Question 2 is always correct.
    args = (
        [1, 2],
        [3, 4],
        [[0, 0, 0], [2, 3, 0, 1]],
        [[0, 0, 0], [2, 3, 0, 1]],
        [[1, 2, 0], [0, 0, 0, 0]],
    )
    rows = patterns(*args)
    p = summarize([{k: str(v) for k, v in x.items()} for x in rows], 2, True)
    verify(p, 200 / 3, 200 / 3, 62.5)
    assert p["hit"]["diff"] == 37.5
    assert p["hit"]["low"] == 0 and p["hit"]["high"] == 75
    assert p["error_a"]["diff"] == pytest.approx(-100 / 3)
    assert p["error_a"]["low"] == pytest.approx(-200 / 3)
    assert p["error_a"]["high"] == 0
    assert p["error_other"]["share"] == 0
    assert p["error_other"]["tie"] == 2
    assert sum(r["diff"] for r in p.values()) == pytest.approx(25 / 6)
    assert Counter(r["start"] for r in rows) == dict(hit=2, error_a=2, error_other=2)
    with pytest.raises(ValueError):
        summarize(rows, 2, False)
    with pytest.raises(ValueError):
        summarize(rows[:-1], 2, True)
    with pytest.raises(ValueError):
        summarize([dict(rows[0], mix_wrong_a=99), *rows[1:]], 2, True)
    with pytest.raises(ValueError):
        summarize(rows + [rows[-1]], 2, True)


def test_anonymous_counts_collapse_identical_questions():
    rows = patterns([1] * 25, [4] * 25, [[0]] * 25, [[1]] * 25, [[2]] * 25)
    assert len(rows) == 3
    assert all(i["questions"] == 25 for i in rows)
    p = summarize(rows, 25, False)
    assert p["error_a"]["win"] == 25
    assert p["error_a"]["diff"] == p["error_a"]["low"] == 100
    assert p["error_a"]["wrong_a"] == 0


def test_record_two_matching_objectives_and_reconstruct_raw_counts():
    from .mmlu_origins import records, check_primary

    bits = {
        "start": [0, 1, 2, 0],
        "seq-sft-192": [0, 1, 2, 1],
        "mixed-sft-192": [1, 0, 1, 1],
    }
    bits.update(
        {k.replace("sft", "rl"): v for k, v in list(bits.items()) if "sft" in k}
    )
    data = records("primary", [1, 1, 2, 1], [3] * 4, bits)
    target = dict(seq_only_new=0, mix_only_new=1, seq_only_kept=2, mix_only_kept=0)
    for obj in ("sft", "rl"):
        x = summarize([r for r in data if r["objective"] == obj], 4, False)
        check_primary(x, target)
        with pytest.raises(ValueError):
            check_primary(x, dict(target, mix_only_new=0))
    with pytest.raises(ValueError):
        records(
            "cyclic",
            [1, 1, 2, 1],
            [3] * 4,
            {k: [[u] for u in v] for k, v in bits.items()},
        )


@pytest.mark.parametrize(
    "bad", [[[]], [[-1]], [[3]], [[1, 2]], [[0, 1, 2, 0]], [], [[0], [0]]]
)
def test_reject_missing_or_illegal_views(bad):
    with pytest.raises(ValueError):
        patterns([0], [3], [[0]], [[0]], bad)


def test_public_reconstruction():
    from .mmlu_origins import records
    from .mmlu_publish import collect_origins, NAMES

    bits = {p: [0, 1, 2] for p in NAMES}
    saved = []
    raw = []
    for version in ("primary", "fixed", "unshifted"):
        saved.extend(records(version, [0, 1, 2], [3] * 3, bits))
        raw += [dict(point=p, version=version, n=3, correct=3) for p in bits]
    saved.extend(
        records("cyclic", [0, 1, 2], [3] * 3, {p: [bits[p]] * 3 for p in bits})
    )
    rows = [dict(point=p, subset="all", accuracy=100 / 3, n=3) for p in bits]
    sources = [
        dict(
            objective=o,
            suite="mmlu_pro",
            seq_only_new=0,
            mix_only_new=0,
            seq_only_kept=0,
            mix_only_kept=0,
        )
        for o in ("sft", "rl")
    ]
    assert len(collect_origins(saved, rows, raw, sources, n=3)) == 24
    with pytest.raises(ValueError):
        collect_origins(saved[:-1], rows, raw, sources, n=3)
    with pytest.raises(ValueError):
        collect_origins(saved, rows, [dict(raw[0], correct=2), *raw[1:]], sources, n=3)


def test_components_share_total_and_preserve_ci():
    from .mmlu_publish import origin_intervals

    contrasts = [
        dict(start=h, diff=y, low=y - 1, high=y + 2)
        for h, y in zip(("error_a", "error_other", "hit"), (-3.5, -0.5, 0.5))
    ]
    joint = dict(diff="-3.5", low="-3.9", high="-2.7")
    low, d, high = origin_intervals(contrasts, joint)
    assert list(low) == [-3.9, -0.5, -4.5, -1.5]
    assert list(d) == [-3.5, 0.5, -3.5, -0.5]
    assert list(high) == [-2.7, 2.5, -1.5, 1.5]
    for x in [dict(joint, diff="-3.4"), dict(joint, low="-3")]:
        with pytest.raises(ValueError):
            origin_intervals(contrasts, x)
    with pytest.raises(ValueError):
        origin_intervals(contrasts[:2], joint)

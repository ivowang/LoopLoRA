import pytest

from .repeat_report import summarize, history_row
from .records import DEV


def fixture():
    return [
        dict(
            version=v,
            point=f"{a}-sft-192",
            suite=k,
            n=297 if k == DEV[-1] else 96,
            success=(11 if a == "seq" and v == "forward" else 10),
            seconds=1,
            judge_s=2,
            scores_changed=int(a == "seq" and v == "forward"),
            gained=int(a == "seq" and v == "forward"),
            lost=0,
        )
        for v in ("primary", "forward")
        for a in ("seq", "mixed")
        for k in DEV
    ]


def test_no_changes_to_original_scores():
    import copy

    a = fixture()
    b = copy.deepcopy(a)
    rows = summarize(a)
    assert a == b
    forward = next(x for x in rows if x["version"] == "forward")
    assert forward["gap"] == pytest.approx(100 / 96)
    assert forward["seq"] == pytest.approx(1100 / 96)
    assert forward["mixed"] == pytest.approx(1000 / 96)
    assert forward["discordant_from_primary"] == 3
    assert forward["arc_gap"] == pytest.approx(100 / 297)
    with pytest.raises(ValueError):
        summarize(a + [a[0]])
    with pytest.raises(ValueError):
        summarize(a[:-1])
    a[-1]["gained"] = 1
    with pytest.raises(ValueError):
        summarize(a)


def test_drop_empty_finished_batches_only_for_drawing_summary():
    r = dict(
        requests=[3, 2, 0],
        batch_tokens=[100, 10, 0],
        action="fresh",
        point="seq-rl-128",
        schedule="x",
        qkv="a",
        tf32=False,
        answers=5,
        seconds=1,
        vs_first=0,
        vs_repeat=1,
        output_digest="abc",
    )
    out = history_row("arc-history", r)
    assert out["batches"] == 2 and out["tokens"] == 110 and out["answers"] == 5
    with pytest.raises(ValueError):
        history_row("arc-history", dict(r, requests=[2, 2]))

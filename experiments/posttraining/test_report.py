from .report import flip_summary, sampling_rows, paired_effects, breakdown
from .report import depth_effects
from .records import DEV


def fake(scores):
    return [
        dict(
            uid=str(i),
            score=bool(x),
            end="stop",
            status="pass" if x else "wrong",
            sample=0,
            n_tokens=7,
            empty=False,
        )
        for i, x in enumerate(scores)
    ]


def test_flip():
    stats = flip_summary(fake([1, 0, 0]), fake([0, 1, 0]))
    assert stats["lost"] == stats["gained"] == 1 and stats["both_wrong"] == 1
    assert stats["net"] == 0


def test_sampling():
    rows = [
        dict(
            uid=str(i // 8),
            sample=i % 8,
            status="pass" if i == 0 else "wrong",
            score=i == 0,
            end="stop",
            rate=0.2 if i < 8 else 1.0,
            empty=False,
            n_tokens=3,
        )
        for i in range(16)
    ]
    m = sampling_rows({("start", 1, "sample", "math"): rows})
    assert len(m) == 3
    assert m[0]["groups"] == 2 and m[0]["pass8"] == 50.0
    assert [r["groups"] for r in m[1:]] == [1, 1]
    panels = {
        ("start", 1, "sample", "math"): rows,
        ("start", 2, "sample", "math"): [dict(z, score=True) for z in rows],
    }
    results = depth_effects(panels)
    selected = {x["metric"]: x for x in results}
    assert selected["pass1"]["n"] == 2
    assert selected["pass1"]["diff"] == 93.75
    assert selected["pass8"]["diff"] == 50.0
    assert selected["variable"]["diff"] == -50.0


def test_partial_reporting():
    panels = {("start", d, "dev", k): fake([0, 1]) for k in DEV for d in range(1, 5)}
    for k in DEV:
        for arm in ("seq-sft", "mixed-sft"):
            for j in ("064", "128", "192"):
                panels[(f"{arm}-{j}", 4, "dev", k)] = fake([1, 1 if arm == "mixed-sft" else 0])
    results = paired_effects(panels)
    assert len(results) == 5 and all(r["diff"] == -50.0 for r in results)
    stages, deltas = breakdown(panels)
    assert len(stages) == 6 and len(deltas) == 3
    assert all(r["final_diff"] == -50 for r in deltas)


def test_instruction_denominators():
    import pytest
    from .report import instruction_metrics

    rows = fake([1, 0])
    rows[0]["fraction"] = 1
    rows[1]["fraction"] = 1 / 3
    p = {("start", 4, "dev", "if"): rows}
    a = instruction_metrics(p, {"0": 1, "1": 3})[0]
    assert a["constraint_count"] == 4 and a["passed_constraints"] == 2
    assert a["pooled"] == 50 and a["per_question"] == pytest.approx(100 * 2 / 3)
    with pytest.raises(ValueError):
        instruction_metrics(p, {"0": 1, "1": 2})
    for x in rows:
        x.update(flags=[bool(x["score"])], fraction=float(x["score"]))
    assert instruction_metrics({("start", 4, "external", "ifbench"): rows}, {})[0]["pooled"] == 50

from itertools import product
import pytest
from .design import FULL, training, Run
from .evaluate import (
    points,
    alias,
    parse,
    collect_draw,
    validate_samples,
    grade_samples,
    panel_identity,
    compare_reference,
    review_engine,
)


def test_plan():
    all_p = points(["start", *[x.key for x in training()]])
    assert len(set(all_p)) == len(all_p) == 163
    for p in all_p:
        if p == "start":
            continue
        run, t = parse(p)
        assert t > run.shared
        assert alias(run, t) == p
    for o, n in product(FULL, (64, 128, 192)):
        r = Run(211, "rl", o)
        assert alias(r, n) in all_p
    assert alias(Run(211, "rl", "CMI"), 64) == "211-rl-CIM@064"
    assert len(points(["211-rl-MIX", "211-rl-RR", "211-rl-MCI", "211-rl-MIC"])) == 15
    assert points(["211-sft-ICM@192", "start", "211-sft-ICM@192"]) == [
        "211-sft-ICM@192",
        "start",
    ]
    for p in [
        "211-rl-RR@48",
        "211-rl-MCI@048",
        "211-sft-ICM@064",
        "211-rl-MCI32@032",
        "211-rl-ICM@200",
        "bad",
    ]:
        with pytest.raises(ValueError):
            points([p])


class Decoder:
    def __init__(self):
        self.calls = []

    def choose(self, rows):
        self.calls.append(("mc", len(rows)))
        return [
            dict(ids=[row["allow"][idx % 2]], end="choice")
            for idx, row in enumerate(rows)
        ]

    def generate(self, rows, mode, group, limit, temp):
        self.calls.append(("open", len(rows), mode, group, limit, temp))
        return [dict(ids=[327, 0], end="stop") for _ in rows]


def mc():
    return [
        dict(uid=str(i), p=[i], allow=[5, 6], domain="general", truth=dict(answer=0))
        for i in range(513)
    ]


def test_decode():
    d = Decoder()
    rows = mc()
    a = collect_draw(d, "mmlu_pro", rows)
    assert d.calls == [("mc", 512), ("mc", 1)]
    assert [x["uid"] for x in a] == [r["uid"] for r in rows]
    validate_samples("mmlu_pro", rows, a)
    g = grade_samples(None, "mmlu_pro", rows, a)
    assert (
        len(g) == 513
        and sum(x["score"] for x in g) == 257
        and all(x["n_tokens"] == 1 for x in g)
    )
    assert all(set(x) == {"uid", "sample", "end", "ids"} for x in a)
    compare_reference(a, a)
    for broken in [
        a[:-1],
        a[::-1],
        [dict(a[0], ids=[7]), *a[1:]],
        [dict(a[0], end="length"), *a[1:]],
    ]:
        with pytest.raises(ValueError):
            validate_samples("mmlu_pro", rows, broken)
        with pytest.raises(ValueError):
            compare_reference(a, broken)
    d = Decoder()
    b = collect_draw(d, "math", rows[:129])
    assert d.calls == [
        ("open", 128, "dev", 1, 1024, 0.0),
        ("open", 1, "dev", 1, 1024, 0.0),
    ]
    validate_samples("math", rows[:129], b)
    with pytest.raises(ValueError):
        validate_samples("math", rows[:129], [dict(b[0], ids=[32, 343]), *b[1:]])


def test_identity():
    a = mc()
    assert panel_identity(a) != panel_identity(a[::-1])
    assert panel_identity(a) != panel_identity([dict(a[0], allow=[6, 5]), *a[1:]])
    assert panel_identity(a) == panel_identity([dict(a[0], truth={}), *a[1:]])


def test_engine_proof(monkeypatch):
    from . import evaluate as ev
    from experiments.posttraining.common import digest

    monkeypatch.setattr(ev, "reference_events", lambda: [])
    monkeypatch.setattr(ev, "verify_events", lambda *args: None)
    proof = {
        "request": {
            "device": "0",
            "points": ["start"],
            "time_ns": 1,
            "version": ev.version(),
        },
        "events": [dict(k=1, verified_at_exit=True)],
        "receipts": {"start": "sha"},
    }
    draws = dict(session=digest(proof["request"]), choices=digest([dict(k=1)]))
    review_engine(proof, "start", "sha", draws)
    revised = dict(proof["request"], version="wrong")
    with pytest.raises(ValueError):
        review_engine(
            dict(proof, request=revised),
            "start",
            "sha",
            dict(draws, session=digest(revised)),
        )
    for bad in [
        dict(proof, receipts={"start": "changed"}),
        dict(proof, events=[dict(k=1)]),
        dict(proof, events=[dict(k=2, verified_at_exit=True)]),
        dict(proof, request={}),
    ]:
        with pytest.raises(ValueError):
            review_engine(bad, "start", "sha", draws)

import pytest
from experiments.posttraining.common import digest
from experiments.posttraining.tracking import series
from .design import Run
from .audit import summarize_groups, validate_sessions, start_hash, snapshot
from .tracking import metrics


def test_replica_scope(tmp_path, monkeypatch):
    from .tracking import scope

    monkeypatch.setenv("OS_ROOT", str(tmp_path))
    assert scope(False) == "ouro-order-scale"
    with pytest.raises(ValueError):
        scope(True)
    monkeypatch.setenv("OS_ROOT", str(tmp_path / "technical-repeat"))
    assert scope(True) == "ouro-order-repeat"
    with pytest.raises(ValueError):
        scope(False)


def test_reconstruct():
    prompts = [
        {"uid": "x", "domain": "math", "p": [42]},
        {"uid": "y", "domain": "if", "p": [43]},
    ]
    replies = [
        dict(
            uid=p["uid"],
            sample=i,
            ids=[34, 2],
            old=[-0.1, -0.02],
            score=i < 2 + 6 * j,
            status="pass" if i < 2 + 6 * j else "fail",
            end="stop",
            empty=False,
        )
        for j, p in enumerate(prompts)
        for i in range(8)
    ]
    row = dict(
        prompts=["x", "y"],
        reward=10 / 16,
        mixed=0.5,
        all_right=0.5,
        all_wrong=0,
        tokens=32,
        inputs=32,
        empty=0,
        malformed=0,
        truncation=0,
        domains=dict(
            math=dict(reward=0.25, mixed=1.0, all_right=0, all_wrong=0),
            **{"if": dict(reward=1.0, mixed=0.0, all_right=1.0, all_wrong=0)},
        ),
    )
    gs = summarize_groups(prompts, replies, row)
    assert [g["wins"] for g in gs] == [2, 8]
    assert [g["tokens"] for g in gs] == [16, 16]
    assert all(g["limit"] == 0 for g in gs)
    for key in (
        "mixed",
        "tokens",
        "inputs",
        "truncation",
        "malformed",
        "reward",
        "domains",
    ):
        with pytest.raises(ValueError):
            summarize_groups(prompts, replies, dict(row, **{key: -1}))


def test_sessions():
    cfg = dict(arm="211-rl-RR")
    ev = [dict(t=1, verified_at_exit=True)]
    d = digest([dict(t=1)])
    s = dict(device="0", start=1, settings=digest(cfg), choices=d)
    s1 = dict(s, start=3)
    rows = [
        dict(step=i, session=digest(s if i < 3 else s1), choices=d) for i in [1, 2, 3]
    ]
    lookup = {digest(s): s, digest(s1): s1}
    assert validate_sessions(rows, cfg, lookup, ev) == 2
    for change in (dict(step=4), dict(session=digest(s)), dict(choices="wrong")):
        with pytest.raises(ValueError):
            validate_sessions([*rows[:2], dict(rows[2], **change)], cfg, lookup, ev)
    with pytest.raises(ValueError):
        validate_sessions(rows, cfg, lookup, [dict(t=2, verified_at_exit=True)])
    s["device"] = "2"
    with pytest.raises(ValueError):
        validate_sessions(rows, cfg, lookup, ev)


def test_adapter_hash():
    import torch
    from types import SimpleNamespace
    from experiments.posttraining.train import fingerprint

    p = SimpleNamespace(a=torch.randn(4), b=torch.randn(5))
    assert snapshot(vars(p)) == fingerprint(p)
    assert start_hash(211) != start_hash(401)


def test_shared_stream():
    r = Run(211, "sft", "MCI16")
    rows = [
        dict(step=i, tokens=i, counts={"code": 12}, prompts=["private"], arm=r.key)
        for i in range(1, 49)
    ]
    stream = metrics(r, rows)
    assert sum(v["schedule/shared"] for v in stream.values()) == 16
    assert "private" not in str(stream)
    assert all(
        stream[k]["learn/tokens"] == x["learn/tokens"] for k, x in series(rows).items()
    )
    with pytest.raises(ValueError):
        metrics(r, rows[:-1])

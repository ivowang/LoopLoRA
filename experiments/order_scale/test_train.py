from types import SimpleNamespace

import torch
import pytest
from experiments.posttraining.common import write, digest
from .design import Run, spec, sampling, fork_at
from .train import (
    check_state,
    restore,
    token_stream,
    shared_prefix,
    verify_rows,
    read_journal,
)


def state(run, step):
    settings = spec(run)
    cfg = dict(arm=run.key, settings=settings)
    weight = torch.ones(3)
    opt = {
        "state": {
            i: dict(step=torch.tensor(step), exp_avg=weight, exp_avg_sq=weight)
            for i in (0, 1)
        }
    }
    return dict(
        signature=cfg, step=step, optimizer=opt, adapter={"a": weight, "b": weight}
    )


def test_optim_state():
    run = Run(211, "rl", "MCI")
    s = state(run, 16)
    check_state(s, s["signature"], 16)
    for x in (
        dict(s, step=18),
        dict(s, signature={}),
        dict(s, optimizer={"state": {}}),
    ):
        with pytest.raises(ValueError):
            check_state(x, s["signature"], 16)
    t = state(run, 16)
    t["optimizer"]["state"][0]["step"] = torch.tensor(15)
    with pytest.raises(ValueError):
        check_state(t, s["signature"], 16)
    t = state(run, 16)
    t["optimizer"]["state"][0]["exp_avg"][1] = float("nan")
    with pytest.raises(ValueError):
        check_state(t, s["signature"], 16)
    calls = []
    p = SimpleNamespace(restore=lambda st: calls.append(tuple(st)))
    o = SimpleNamespace(load_state_dict=lambda st: calls.append(tuple(st)))
    restore(s, p, o)
    assert calls == [("a", "b"), ("state",)]


def test_sampling_key_is_used():
    prompts = [("u1", [2, 3, 4]), ("u2", [3, 4, 5])]
    for seed in (211, 307, 401):
        calls = []

        class D:
            def generate(self, *args, **kwargs):
                calls.append((args, kwargs))
                return "ok"

        decoder = token_stream(seed, D())
        assert (
            decoder.generate(prompts, "rl", group=8, limit=1024, temp=1.0, logps=True)
            == "ok"
        )
        assert calls[0][0] == (prompts, sampling(seed))
        with pytest.raises(ValueError):
            decoder.generate(prompts, "wrong")
        with pytest.raises(ValueError):
            decoder.generate(prompts, "rl", group=4, limit=1024, logps=True)


def test_prefix_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("OS_ROOT", str(tmp_path))
    r = Run(211, "sft", "MCI16")
    assert fork_at(r) == set() and fork_at(r.parent) == {16, 32, 64}
    s = state(r.parent, 16)
    rows = [dict(arm=r.parent.key, step=j, prompts=[str(j)]) for j in range(1, 17)]
    for row in rows:
        write(r.parent.folder / "steps" / f"{row['step']:03d}.json", row)
    prim = read_journal(r, 16)
    assert prim == rows
    actual = [row["prompts"] for row in rows] + [["suffix"]] * 32
    cfg = dict(s["signature"], order="a", trajectory=1)
    s.update(ledger=digest(rows), signature=cfg)
    for k in ("warm", "initial", "corpus", "model", "verifier", "code"):
        cfg[k] = "same"
    child = dict(cfg, order="b", arm=r.key)
    shared_prefix(r, s, child, actual)
    for bad in (
        dict(child, warm=0),
        dict(child, settings={}),
        dict(child, initial="different"),
    ):
        with pytest.raises(ValueError):
            shared_prefix(r, s, bad, actual)
    rows[-1]["prompts"] = ["wrong"]
    write(r.parent.folder / "steps" / "016.json", rows[-1])
    with pytest.raises(ValueError):
        shared_prefix(r, s, child, actual)


def test_ledger_integrity():
    r = Run(307, "rl", "ICM")
    p = [["s"]] * 192
    rows = [
        dict(arm=r.parent.key if i <= 64 else r.key, step=i, prompts=p[i - 1])
        for i in range(1, 193)
    ]
    verify_rows(r, rows, p)
    for key, v in [("step", 19), ("arm", r.key), ("prompts", ["x"])]:
        with pytest.raises(ValueError):
            verify_rows(r, [dict(rows[0], **{key: v}), *rows[1:]], p)


def test_engine_receipt_must_cover_actual_session(tmp_path, monkeypatch):
    from . import train

    monkeypatch.setenv("OS_ROOT", str(tmp_path))
    events = [dict(verified_at_exit=True)]
    monkeypatch.setattr(train, "reference_events", lambda: [])
    monkeypatch.setattr(train, "verify_events", lambda x, y, z: None)
    cfg = dict(version="alpha")
    rows = [dict(session="real")]
    proof = dict(
        settings=digest(cfg),
        session="real",
        events=events,
        steps=digest(rows),
        device="1",
    )
    train.verify_engine(proof, cfg, rows)
    for bad in (
        dict(proof, session="no-updates"),
        dict(proof, steps=""),
        dict(proof, events=[{}]),
        dict(proof, settings=""),
    ):
        with pytest.raises(ValueError):
            train.verify_engine(bad, cfg, rows)


def test_engine_finalization_order():
    from .train import restart_name

    r = Run(211, "rl", "MCI")
    assert restart_name(r, 192) == "pending.pt"
    assert restart_name(r, 191) == "latest.pt"
    assert restart_name(Run(211, "sft", "MCI"), 192) == "latest.pt"

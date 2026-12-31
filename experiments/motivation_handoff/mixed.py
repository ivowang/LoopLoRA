"""Replicate the first cut of the original *continuous* mixed training plans."""
from argparse import ArgumentParser
import os
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import torch
from experiments.inflora_scaling import evaluate as ev
from experiments.inflora_scaling import protocol as p
from experiments.inflora_scaling.baseline import entry
from experiments.inflora_scaling.engine import identity
from experiments.ouro_crg_full_sft.common import digest, lock, log, read, sha, write
from experiments.peft_replication.evidence import chain
from checkpoint import decode

N = 1000


def original_scale():
    """Keep original schedule/signature intact and release just after the first durable export."""
    from experiments.ouro_peft_scaling import train
    from experiments.ouro_peft_scaling.protocol import MIX, STEPS, run
    stop = STEPS[N]

    class FirstCut(Exception):
        pass

    def at_snapshot(event, **kwargs):
        log(event, **kwargs)
        if event == "snapshot":
            p.check((kwargs["step"], kwargs["examples"]) == (stop, N), "Unexpected first checkpoint")
            raise FirstCut

    with lock(run() / "locks" / "train-mixed"):
        if train.locations(MIX, stop)[0].exists():
            return
        with patch.object(train, "log", at_snapshot):
            try:
                train.train(MIX)
            except FirstCut:
                return
    raise RuntimeError("Missing first checkpoint")


def artifact(tag):
    """Check the native optimizer state, inputs, factors and journal before use."""
    step = 60 if tag.endswith("crg") else 64
    root = Path(os.environ["REP_ROOT"])
    if tag == "ouro-crg":
        from experiments.ouro_peft_scaling import train
        from experiments.ouro_peft_scaling.protocol import MIX, locations, plan, run, signature
        spec = read(run() / "train/mixed/manifest.json")
        sig = signature(MIX, spec["version"])
        data = train.restored(MIX, sig)
        path, weights, _, backup = locations(MIX, step)
        p.check(spec["signature"] == sig and data == read(path), "First cut not the last commit")
        state = torch.load(backup, weights_only=True, map_location="cpu")
        p.check(state["signature"] == sig and state["step"] == step and
                train.hashes(state["bank"]) == data["branches"], "Resume identity")
        states = state["optimizer"]["state"]
        p.check(len(states) == 96 and all(int(s["step"]) == step and
                all(torch.isfinite(s[k]).all() for k in ("exp_avg", "exp_avg_sq")) for s in states.values()),
                "AdamW state")
        batches = plan(MIX)[:step]
        p.check(len(data["updates"]) == step and all(u["step"] == i and
                u["batch"] == digest(b) and u["examples"] == len(b) and u["penalty"] == 0
                for i, (u, b) in enumerate(zip(data["updates"], batches, strict=True), 1)), "CRG schedule")
        key = data["sha256"]
    else:
        points = chain(tag, "mixed", recovery=True, tensors=True)
        path = root / f"training/{tag}/mixed/records/{step:06}.json"
        weights = root / f"training/{tag}/mixed/models/{N}.pt"
        data = points[N]
        p.check(set(points) == {N} and data == read(path) and
                read(path.parent.parent / "latest.json")["step"] == step, "Unexpected paired budget")
        key = data["model"]
    p.check(data["step"] == data["optimizer_step"] == step and data["examples"] == N and
            data["arm"] == "mixed" and data["calibration"] is None and sha(weights) == key, "Endpoint")
    rec = dict(model=key, step=step, examples=N, factors=data["branches"], record=sha(path),
               tokens=sum(u["tokens"] for u in data["updates"]), signature=data["signature"])
    p.check(rec["tokens"] == p.target(tag, N), "Supervised token mismatch")
    return weights, rec


def evaluate(tag, kind, home):
    p.check(kind == "check" or (tag == "ouro-crg") == (kind != "seal"), "Wrong evaluation entry")
    weights, rec = artifact(tag)
    task_names = p.settings(tag)[2]
    # The original jobs have two different file naming conventions. Use a local alias
    # so the frozen evaluator can load either journal without editing the decoder.
    alias = home / f"models/{rec['step']:06}.pt"
    if not alias.exists() and kind != "check":
        alias.parent.mkdir(exist_ok=True, parents=True)
        os.link(weights, alias)
    p.check(alias.samefile(weights), "Mixed adapter alias does not refer to the training cut")
    if tag != "ouro-crg":
        return native_report(tag, task_names, rec, home, kind == "seal")
    if kind == "check":
        ev.load_weights(home, rec, True)
        backend = key = None
        audit(tag, home, task_names, rec, kind, backend, key)
    else:
        with ev.prepared(tag, home, rec, True, kind) as (backend, key):
            audit(tag, home, task_names, rec, kind, backend, key)


def native_report(tag, names, rec, home, seal):
    """Original full-set loaders and per-batch provenance checks for the replication suite."""
    from experiments.peft_replication.audit import verify
    from experiments.peft_replication.ledger import dependencies
    dependencies(tag, archived=False, full=True)
    placement = []
    if tag == "inkling-trace":
        from experiments.peft_replication.trace_provenance import receipt
        for kind in ev.KINDS:
            item = receipt("mixed", N, kind)
            p.check(item["model_sha256"] == rec["model"], "TRACE vocabulary")
            placement.append(item)
    scores = []
    for task, rows in zip(names, p.inputs(tag, "dev"), strict=True):
        both = [verify(tag, N, "mixed", rec, task, rows, kind=mode)[0] for mode in ev.KINDS]
        p.check(both[0] == both[1], "Primary and replay differ")
        scores.append(entry(tag, N, task, rows, both[0], rec["model"], rec["step"]))
    evidence = dict(scores=scores, merged=None, placement=placement, **rec)
    path = home / "evidence.json"
    if seal and not path.exists():
        write(path, evidence)
    p.check(read(path) == evidence, "Changed native evidence")
    print(tag, "mixed verified", len(scores), fmean(r["score"] for r in scores))


def audit(tag, home, task_names, rec, kind, backend, key):
    scores = []
    primary = ev.directory(home, rec["step"], "primary")
    folder = ev.directory(home, rec["step"], "replay" if kind == "check" else kind)
    for task, rows in zip(task_names, p.inputs(tag, "dev"), strict=True):
        src = ev.source(tag, N, len(task_names), True, rec, "replay" if kind == "check" else kind, task, rows)
        if kind != "primary":
            first, _ = ev.verified(primary, dict(src, kind="primary"), rows, rec["signature"])
            p.check(kind == "check" or first["projection_sha256"] == key, "Wrong independent merge")
        if kind != "check" and not (folder / f"{task}.json").exists():
            log("mixed_evaluation", tag=tag, kind=kind, task=task)
            decode(backend, key, src, rows, folder, rec["signature"])
        meta, answers = ev.verified(folder, src, rows, rec["signature"])
        if kind != "primary":
            ev.match(first, meta)
        if key is None:
            key = meta["projection_sha256"]
        p.check(meta["projection_sha256"] == key, "Changed projection")
        scores.append(entry(tag, N, task, rows, answers, rec["model"], rec["step"]))
    if kind != "primary":
        evidence = dict(scores=scores, merged=key, **rec)
        file = home / "evidence.json"
        if not file.exists() and kind == "replay":
            write(file, evidence)
        p.check(read(file) == evidence, "Stale mixed training evidence")
    print(tag, "mixed", kind, len(scores), fmean(r["score"] for r in scores), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=p.TAGS)
    cli.add_argument("action", choices=("train-scale", "primary", "replay", "seal", "check"))
    args = cli.parse_args()
    home = p.root() / f"mixed/{args.tag}/{N}"
    expected = dict(REP_ROOT=home / "original", SCALE_RUN=home / "original/run",
                    SCALE_STORE=home / "original/store")
    p.check(all(Path(os.environ[name]).resolve() == path for name, path in expected.items()) and
            p.root().resolve() == Path(os.environ["WORK"]) / "reproduction-runs" and
            p.REPO == Path(os.environ["WORK"]) / "reproduction", "Expected private reproduction directories")
    identity(args.tag)
    if args.action == "train-scale":
        p.check(args.tag == "ouro-crg", "Unexpected scale training")
        original_scale()
        artifact(args.tag)
    else:
        with lock(home / "native-eval.lock"):
            evaluate(args.tag, args.action, home)

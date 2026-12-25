"""Train the standalone method on a pinned serial curriculum with native terminal CE."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from .check import load, probe, detach
from .prefix import SOURCE, root, load_prefix, load_backend, save, validate_steps


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, item):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def write_tip(where, signature, end, payload):
    path = where / f"restart-{end:06}.pt"
    tmp = path.with_suffix(".part")
    torch.save(dict(payload, signature=signature, g=end), tmp)
    tmp.replace(path)
    write(where / "tip.json", dict(file=path.name, sha=sha(path), signature=signature, g=end))
    for prev in sorted(where.glob("restart-*.pt"))[:-2]:
        prev.unlink()


def read_tip(where, signature):
    if not (where/"tip.json").exists():
        return None
    tip = json.loads((where/"tip.json").read_text())
    file = where / tip["file"]
    if tip["signature"] != signature or sha(file) != tip["sha"]:
        raise ValueError("Stale or corrupt resume checkpoint")
    payload = torch.load(file, map_location="cpu", weights_only=True)
    if payload["signature"] != signature or payload["g"] != tip["g"]:
        raise ValueError("Resume mismatch")
    return payload


def audit_boundary(g, examples, tokens, task, groups, cal, ref):
    order = [j for group in groups for _, j in group]
    if ((g, examples, tokens) != tuple(int(ref[k]) for k in ("step", "cumulative_examples", "target_tokens"))
            or task != ref["task"] or digest(order) != ref["indices_sha256"]
            or digest(cal) != ref["calibration_sha256"]):
        raise ValueError("Baseline schedule mismatch")


def validate_probes(r):
    if (not 0. <= r["direct_ce_error"] <= 1e-5 or not 0. <= r["gradient_relative"] <= 1e-4
            or not all(r[k] for k in ["replay_exact", "calls_ok", "plain_equal", "nonzero_c_grad"])):
        raise ValueError("Failed gradient, static equivalence or checkpoint probe")


def seal(where, signature, steps, batches, n, target, ends):
    if validate_steps(steps, batches) != (n, target):
        raise ValueError("Final budget mismatch")
    for end, k in ends.items():
        stage = json.loads((where / f"stage-{k}.json").read_text())
        if (stage["signature"] != signature or stage["g"] != end or
                stage["weights"] != sha(where / f"stage-{k}.pt")):
            raise ValueError("Unverified boundary")
    write(where / "complete.json", dict(signature=signature, examples=n, tokens=target,
          g=len(steps), steps=digest(steps), elapsed=steps[-1]["elapsed"]))


def journal(where, steps):
    # A crash can leave a partial line or valid updates past the saved optimizer.
    tmp = where / "events.part"
    with tmp.open("w") as f:
        for step in steps:
            if "stage" in step:
                f.write(json.dumps(step, allow_nan=False)+"\n")
    tmp.replace(where / "events.jsonl")
    return (where / "events.jsonl").open("a")


def sources():
    base = Path(__file__).resolve().parents[2]
    paths = ["experiments/loop_correction/"+n+".py" for n in ["prefix", "train", "check", "learn"]]
    paths += ["looplora/correction.py", "looplora/correction_solve.py",
              "experiments/loop-interventions-seed11/directions.py"]
    return {p: sha(base/p) for p in paths}


def spec(tag, n, mode, plan, info):
    return dict(method=mode, tag=tag, budget=n, rank=8, lr=.0003, seed=101, depth=4 if tag.startswith("ouro") else 3,
                upstream=SOURCE, optimizer="continuous_adamw", objective="terminal_ce", clip_theta=1.,
                groups=4, cal_cap=128, metric="identity", rms_limit=.10, total_steps=len(plan.batches),
                schedule=plan.key, prefix=info["state_sha"], dependencies=digest(info["dependencies"]),
                sources=sources())


def checks(tag, plan, data, backend, native, directory, signature):
    path = directory / "check.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["signature"] != signature:
            raise ValueError("Stale probe")
    else:
        record = dict(probe(tag, backend, native, plan, data), signature=signature)
        validate_probes(record)
        write(path, record)
    validate_probes(record)
    torch.cuda.empty_cache()


def run(tag, n, mode="ours", *, pilot=False, stop=0, retain=0):
    from experiments.inflora_scaling import protocol as p, engine
    from experiments.ouro_crg_full_sft.common import lock, log
    plan = p.plan(tag, n)
    tasks = p.settings(tag)[2]
    refs = [r for r in p.read_csv(p.DOC/"stages.csv") if r["tag"] == tag and int(r["budget"]) == n]
    info, native = load_prefix(tag, n)
    p.check(info["dependencies"] == engine.identity(tag), "Changed environment")
    cfg = spec(tag, n, mode, plan, info)
    if retain:
        p.check(tag.startswith("ouro") and 0 < retain <= 65536, "Unsupported activation budget")
        cfg["retained_token_layers"] = retain
    signature = digest(cfg)
    where = root() / mode / tag / str(n)
    with lock(where/"train.lock"):
        manifest = where / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != cfg:
            raise ValueError("Training manifest mismatch")
        write(manifest, cfg)
        tip = read_tip(where, signature)
        if tip and tip["g"] == len(plan.batches):
            seal(where, signature, tip["steps"], plan.batches, n, p.target(tag, n), plan.ends)
            log("already_complete", tag=tag, budget=n)
            return
        with load_backend(tag) as backend:
            data = engine.train_data(tag, backend)
            checks(tag, plan, data, backend, native, where, signature)
            log("probe_passed", tag=tag, budget=n)
            if pilot:
                return
            if tip is None:
                start = next(iter(plan.ends))
                trainer = load(tag, backend, native, mode=mode)
                steps = info["steps"]
                examples, tokens = info["examples"], info["tokens"]
                prior_end = 0
            else:
                start = tip["g"]
                trainer = load(tag, backend, tip["native"], tip["extra"], mode)
                steps, prior_end = tip["steps"], tip["prior_end"]
                examples, tokens = validate_steps(steps, plan.batches[:start])
                if (examples, tokens) != (tip["examples"], tip["tokens"]):
                    raise ValueError("Checkpoint budget drift")
            del native, tip
            trainer.retain = retain
            torch.cuda.reset_peak_memory_stats()
            last_time = steps[-1]["elapsed"]
            start_time = time.monotonic()
            with journal(where, steps) as stream:
                for g in range(start, len(plan.batches)+1):
                    if g > start:
                        batch = plan.batches[g-1]
                        t = batch[0][0]
                        compare = bool(retain and g == prior_end+1)
                        record = trainer.step([data[i][j] for i, j in batch], compare=compare)
                        if compare:
                            record["exact_gradient"] = True
                        examples += len(batch)
                        tokens += record["tokens"]
                        step = dict(record, g=g, stage=t+1, rows=len(batch), batch=digest(batch),
                                    correction_seconds=trainer.correction_seconds,
                                    elapsed=time.monotonic()-start_time+last_time)
                        steps.append(step)
                        if g % 25 == 0 or g == start+1 or g in plan.ends:
                            log("train", tag=tag, budget=n, stage=t+1, step=g, total=len(plan.batches),
                                elapsed=round(step["elapsed"], 2), ce=record["ce"],
                                c_rms=record["c_rms"], conflicts=record["conflicts"])
                        stream.write(json.dumps(step, allow_nan=False)+"\n")
                        stream.flush()
                    if g == start and prior_end:
                        continue
                    if g in plan.ends:
                        k = plan.ends[g]
                        audit_boundary(g, examples, tokens, tasks[k-1], plan.batches[prior_end:g],
                                       plan.cal[k-1], refs[k-1])
                        trainer.e.check_base()
                        prior_end = g
                        active = sum(s.get("conflicts", 0) > 0 for s in steps if s.get("stage") == k)
                        p.check(int(trainer.e.opt.state[trainer.e.params[0]]["step"]) == g,
                                "Adam did not advance exactly once")
                        path = where / f"stage-{k}.pt"
                        save(path, trainer.weights())
                        t0 = time.monotonic()
                        calibration = []
                        if k < len(tasks):
                            calibration = trainer.calibrate([data[k-1][j] for j in plan.cal[k-1]])
                        err = trainer.audit()
                        h = trainer.history
                        meta = dict(g=g, stage=k, task=tasks[k-1], examples=examples, tokens=tokens,
                                    weights=sha(path), signature=signature, conflicts=active,
                                    calibration=calibration, cal_seconds=time.monotonic()-t0,
                                    cal_ids=digest(plan.cal[k-1]) if calibration else None,
                                    peak_bytes=torch.cuda.max_memory_allocated(), rho=h.rho,
                                    b=h.b.tolist(), audit=err, elapsed=steps[-1]["elapsed"])
                        write(where / f"stage-{k}.json", meta)
                        log("boundary", stage=k, task=tasks[k-1], step=g, examples=examples, tokens=tokens,
                            audit=err, conflicts=active, rho=h.rho)
                    if g in plan.ends or g % 250 == 0 or g == stop:
                        write_tip(where, signature, g, dict(native=trainer.e.snapshot(), extra=trainer.state(),
                                  steps=steps, examples=examples, tokens=tokens, prior_end=prior_end))
                    if g == stop and g < len(plan.batches):
                        return
            seal(where, signature, steps, plan.batches, n, p.target(tag, n), plan.ends)
            log("complete", tag=tag, budget=n, method=mode)
            detach(trainer.e)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("n", type=int)
    cli.add_argument("--mode", choices=["ours", "shared", "plain"], default="ours")
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--retain", type=int, default=0, help="Optional Ouro padded-token × block budget")
    run(**vars(cli.parse_args()))

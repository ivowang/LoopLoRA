"""Exact serial LoRA before any task has left the stream, with the native optimizer."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time

SOURCE = "56da0881bb3b1119746452cff5ddea658d1acd22"


def root():
    return Path(os.environ["LOOP_CORRECTION_ROOT"])


def boundaries(plans):
    ref, cuts = [], {}
    for n, plan in sorted(plans.items()):
        end = next(iter(plan.ends))
        groups = plan.batches[:end]
        if (end <= len(ref) or plan.ends[end] != 1 or groups[:len(ref)] != ref
                or len(groups) != end or any(not b or any(i != 0 for i, j in b) for b in groups)):
            raise ValueError("Requested budgets lack an identical ordered first-task prefix")
        ref = groups
        cuts[end] = n
    return ref, cuts


def validate_steps(steps, batches):
    rows = tokens = 0
    for g, (r, group) in enumerate(zip(steps, batches, strict=True), 1):
        key = hashlib.sha256(json.dumps(group, separators=(",", ":")).encode()).hexdigest()
        if (r["g"] != g or len(group) != r["rows"] or r["batch"] != key or
                not 0 < r["micro"] <= len(group) or r["tokens"] <= 0 or
                not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("ce", "norm"))):
            raise ValueError(f"Invalid update {g}")
        rows += len(group)
        tokens += r["tokens"]
    return rows, tokens


@contextmanager
def load_backend(tag):
    """Use the native replica loaders with a local single-device allocation."""
    from experiments.inflora_scaling.engine import old, validate_model, inkling, driver, check
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    check(gpu in ("0", "1", "2", "3"), "Only the first four local GPUs are allocated")
    if tag.startswith("ouro"):
        backend = old.initialize(tag)
        validate_model(backend)
        backend.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        check(all(block.gradient_checkpointing for block in backend.model.model.layers), "Ouro checkpoints")
        yield backend
    else:
        with inkling.session():
            yield driver.initialize(tag)


def save(path, state):
    import torch
    from experiments.ouro_crg_full_sft.common import atomic
    with atomic(path) as tmp:
        torch.save(state, tmp)


def load_prefix(tag, n):
    import torch
    from experiments.inflora_scaling import protocol as p
    from experiments.ouro_crg_full_sft.common import sha, read
    base = root() / "prefix" / tag / str(n)
    info = read(base / "receipt.json")
    plan = p.plan(tag, n)
    batches = plan.batches[:next(iter(plan.ends))]
    if (info["tag"] != tag or info["budget"] != n or info["schedule"] != plan.key
            or info["source"] != SOURCE or info["state_sha"] != sha(base / "state.pt")
            or validate_steps(info["steps"], batches) != (info["examples"], info["tokens"])):
        raise ValueError("First-task provenance mismatch")
    return info, torch.load(base / "state.pt", map_location="cpu", weights_only=True)


def run(tag, budgets):
    import torch
    from experiments.inflora_scaling import engine, protocol as p
    from experiments.ouro_crg_full_sft.common import write, sha, digest, lock, log
    plans = {n: p.plan(tag, n) for n in budgets}
    groups, cuts = boundaries(plans)
    where = root() / "prefix" / tag
    recipe = engine.identity(tag)
    log("loading", tag=tag, cuts=cuts, source=SOURCE)
    with lock(where / "train.lock"), load_backend(tag) as backend:
        e = engine.Learner(tag, backend, mixed=True)
        data, = engine.train_data(tag, backend, count=1)
        opening = e.begin()
        steps = []
        t0 = time.monotonic()
        for g, group in enumerate(groups, 1):
            s = e.step([data[j] for _, j in group])
            steps.append(dict(g=g, rows=len(group), batch=digest(group), **s,
                              elapsed=time.monotonic() - t0))
            if g in (1, 2) or g % 25 == 0 or g in cuts:
                log("prefix", tag=tag, step=g, end=len(groups), **s,
                    elapsed=round(time.monotonic() - t0, 3))
            if g in cuts:
                n = cuts[g]
                dest = where / str(n)
                if (dest / "receipt.json").exists():
                    ref, _ = load_prefix(tag, n)
                    if ref["factors"] != engine.fingerprints(e.weights(), True):
                        raise ValueError("First-task rerun differs")
                    continue
                examples, tokens = validate_steps(steps, groups[:g])
                r = next(r for r in p.read_csv(p.DOC/"stages.csv")
                         if r["tag"] == tag and int(r["budget"]) == n and int(r["stage"]) == 1)
                p.check((g, examples, tokens) == tuple(int(r[k]) for k in
                        ("step", "cumulative_examples", "target_tokens")), "Stage-one budget")
                snapshot = e.snapshot()
                save(dest / "state.pt", snapshot)
                write(dest / "receipt.json", dict(tag=tag, budget=n, schedule=plans[n].key,
                      state_sha=sha(dest / "state.pt"), steps=steps, source=SOURCE,
                      method="lora", optimizer="continuous_adamw", lr=0.0003, rank=8, seed=101,
                      examples=examples, tokens=tokens, opening=opening, dependencies=recipe,
                      factors=engine.fingerprints(snapshot["weights"], True), elapsed=time.monotonic()-t0,
                      peak_bytes=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name()))
                log("saved", tag=tag, budget=n, step=g, examples=examples, tokens=tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("budgets", type=int, nargs="+")
    args = parser.parse_args()
    run(args.tag, args.budgets)

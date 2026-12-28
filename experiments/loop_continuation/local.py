"""Offline reproduction of one archived update on a disposable copy. No new training."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.loop_adam.report import HERE, verified_events
from . import generate

START, END = 15600, 15601
# Pin the actual frozen restarts. The training tip only identifies the last step.
RESTART = {
    "lora-adam": "9435bdc34d2400c7e21d515d9c915330b0c0a4105bf564d9cc869b57b704c4c5",
    "lora-penalty": "335cfabc2fdfb779dd4ef044a63aed3b2d5edf4a252feecc126e0d7eb4eee5b1",
    "inflora-adam": "4a105c5c93ac55eac3a2950ec128c5f1fee83e5bd741853f9b71948e584c91a6",
    "inflora-penalty": "7e89cfc57b2e36bd0560c45f5cee33a521ada2995db6dd0777f2245ba249090d",
}


def target(arm):
    require(arm in generate.ARMS, "Unknown arm")
    out = generate.root().resolve() / "local" / arm
    require(out.resolve() == out and not out.is_relative_to(Path(os.environ["LOOP_ADAM_ROOT"]).resolve()),
            "Replay would write outside the continuation directory or into training records")
    return out


def reference(arm):
    require(arm in generate.ARMS, "Unknown arm")
    tr = generate.archive(arm)["training"]
    events = verified_events(HERE / "records", arm, tr)
    return dict(arm=arm, kind="offline_reproduction", start=START, end=END,
                program=sha(__file__), signature=digest(tr["manifest"]), restart=RESTART[arm],
                prefix=digest(events[:START]), event=events[START], journal=tr["complete"]["records"],
                weights=tr["stages"][-1]["weights"])


def read(path, expected):
    require(sha(path) == expected, f"Unexpected hash for {path.name}")
    return torch.load(path, map_location="cpu", weights_only=True)


def endpoint(arm, ref):
    return read(Path(os.environ["LOOP_ADAM_ROOT"]) / arm / "stage-10.pt", ref["weights"])


def freeze(exported, active=None):
    """Copy train.export's ordered Q/V factors, including the open InfLoRA task."""
    if active is not None:
        require(list(active) == list(exported), "Unexpected active projection order")
    state = {}
    for key, layer in exported.items():
        pairs = list(layer["updates"])
        if active is not None and active[key].active_rank:
            pairs.append((active[key].input_factor, active[key].output_factor))
        state[key] = dict(layer)
        state[key]["updates"] = [(a.detach().to("cpu", copy=True), b.detach().to("cpu", copy=True))
                                 for a, b in pairs]
    return state


def one_step(snapshot, step, group, expected):
    before = snapshot()
    event = dict(g=END, stage=10, rows=len(group), batch=digest(group), **step())
    require(event == expected, f"Replay mismatch at step {END}")
    return before, snapshot()


def verify_pair(before, after, endpoint, plain, expected_motion):
    """Check the stage-10 schema, frozen InfLoRA factors and the logged parameter displacement."""
    require(list(before) == list(after) == list(endpoint), "Changed Q/V order")
    squares = []
    for key, template in endpoint.items():
        old, new = before[key], after[key]
        for layer in (old, new):
            require(list(layer) == list(template) and layer["subspace"] is None and
                    len(layer["updates"]) == len(template["updates"]), "Wrong factor layout")
        for i, pairs in enumerate(zip(old["updates"], new["updates"], template["updates"], strict=True)):
            for j, (x, y, ref) in enumerate(zip(*pairs, strict=True)):
                require(all(t.shape == ref.shape and t.dtype == torch.float32 and
                            t.device.type == "cpu" and not t.requires_grad and torch.isfinite(t).all()
                            for t in (x, y)), "Invalid factor")
                if plain or (i == len(template["updates"])-1 and j == 1):
                    squares.append(float((x.double()-y.double()).square().sum()))
                else:
                    require(torch.equal(x, ref) and torch.equal(y, ref), "Changed frozen InfLoRA factor")
    motion = math.sqrt(math.fsum(squares))
    require(motion > 0 and math.isclose(motion, expected_motion, rel_tol=2e-5),
            "Factor displacement disagrees with journal")
    return motion


def load(arm):
    """Return the verified, ordered pair of CPU factor dictionaries for g=15600 and g=15601."""
    out = target(arm)
    raw = json.loads((out / "complete.json").read_bytes())
    checksum = raw.pop("checksum")
    ref = reference(arm)
    require(digest(raw) == checksum and all(raw[k] == v for k, v in ref.items()),
            "Changed local replay or provenance")
    before, after = (read(out / f"{k}.pt", raw[k]) for k in ("before", "after"))
    motion = verify_pair(before, after, endpoint(arm, ref), arm.startswith("lora-"), ref["event"]["motion"])
    require(motion == raw["motion"], "Changed local replay motion")
    return before, after


def reproduce(arm, ref, out):
    """Restore the native optimizer and history in memory and discard them after the logged step."""
    from experiments.inflora_scaling import engine, protocol
    from experiments.loop_adam import optimizer, train
    host, mode = arm.split("-")
    plain = host == "lora"
    folder = train.root() / arm
    plan = protocol.plan(train.TAG, train.N)
    cfg = train.configuration(host, mode, plan.key, engine.identity(train.TAG))
    require(digest(cfg) == ref["signature"] and cfg == json.loads((folder / "manifest.json").read_bytes()),
            "Changed native program or course")
    require(digest(train.records(folder / "events.jsonl", 0, 16000)) == ref["journal"],
            "Different training journal")
    state = read(folder / f"restart-{START:06}.pt", ref["restart"])
    require(state["signature"] == ref["signature"] and state["g"] == START and
            state["records"] == ref["prefix"], "Restart does not match the archived prefix")
    group = plan.batches[START]
    require(digest(group) == ref["event"]["batch"], "Changed replay batch")
    torch.cuda.reset_peak_memory_stats()
    with train.load_backend(train.TAG) as backend:
        data = engine.train_data(train.TAG, backend)
        learner = engine.Learner(train.TAG, backend, mixed=plain)
        learner.restore(state["native"])
        require(learner.opt is not None and learner.stage == (1 if plain else 10), "Wrong active task")
        trainer = None
        if mode == "penalty":
            trainer = optimizer.Trainer(learner, mode, out, state["custom"])
            trainer.begin(10)
        del state
        rows = [data[i][j] for i, j in group]

        def snapshot():
            return freeze(train.export(learner.weights(), plain), None if plain else learner.layers)

        torch.cuda.synchronize()
        start = time.monotonic()
        before, after = one_step(snapshot, lambda: train.native_step(learner, rows, trainer),
                                 group, ref["event"])
        torch.cuda.synchronize()
        cost = dict(step_seconds=time.monotonic()-start, peak=torch.cuda.max_memory_allocated(),
                    gpu=str(torch.cuda.get_device_properties(0).uuid), torch=str(torch.__version__))
        learner.check_base()
    return before, after, cost


def run(arm):
    start = time.monotonic()
    out = target(arm)
    if (out / "complete.json").exists():
        load(arm)
        print(arm, "verified existing offline reconstruction")
        return
    ref = reference(arm)
    template = endpoint(arm, ref)
    before, after, cost = reproduce(arm, ref, out)
    motion = verify_pair(before, after, template, arm.startswith("lora-"), ref["event"]["motion"])
    out.mkdir(parents=True, exist_ok=True)
    receipt = dict(ref, **cost, motion=motion)
    for name, state in (("before", before), ("after", after)):
        path = out / f"{name}.pt"
        with path.open("xb") as fp:
            torch.save(state, fp)
        receipt[name] = sha(path)
    receipt["elapsed"] = time.monotonic()-start
    with (out / "complete.json").open("x") as fp:
        json.dump(dict(receipt, checksum=digest(receipt)), fp, sort_keys=True, allow_nan=False)
    load(arm)
    print(arm, "verified offline reconstruction", START, END, cost)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=generate.ARMS)
    run(**vars(cli.parse_args()))

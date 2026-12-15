"""Offline checks for the published preflight and the lock used by all formal runs."""

import argparse
from functools import reduce
import hashlib
import json
import math
from operator import add
from pathlib import Path
import tarfile

from looplora.crg_scoring import score_crg_example
from .analysis import SEEDS
from .audit import CAPS, audit_source, check_selection, require
from .common import (ACTIVE, DEPTHS, GATES, HERE, MANIFEST_SHA, RATES, SEED, SNAPSHOT_SHA, TASKS,
                     WEIGHT_SHA, digest, log, pilot_dir, read, rows, sha, stage_seed, training_identity)


def gradient_check(x):
    require(x["gradient_parameters"] == ACTIVE and x["gradient_tensors"] == x["nonzero_gradients"] == 267
            and x["inactive"] == list(GATES) and 0 < x["global_grad_after_clip"] <= 1.00001,
            "Wrong gradient coverage or clipping")


def controls(folder, d, expected_inputs):
    api = read(folder/f"d{d}.json")
    bptt = read(folder/f"bptt-d{d}.json")
    greedy = read(folder/f"greedy-d{d}.json")
    # The initial API checks predate the final training harness. Compare their inputs, not later code.
    require(api["device"]["inputs"] == expected_inputs, "Wrong preflight inputs")
    audit_source(bptt["environment"], ("common.py", "model.py", "verify_gradients.py"))
    audit_source(greedy["device"], ("common.py", "model.py", "parity.py", "decode.py"))
    require(api["depth"] == bptt["depth"] == greedy["depth"] == d, "Mismatched control depth")
    require(api["api_max_abs_error"] == 0 and api["restore_identical"]
            and abs(api["reference_nll"]-api["teacher_nll"]) <= 1e-3
            and [x["task"] for x in api["steps"]] == [TASKS[i] for i in (0, 2, 8)], "Readout mismatch")
    for x in [*api["steps"], bptt["audit"]]:
        gradient_check(x)
    require(len(bptt["gradients_by_round"]) == d and
            all(0 < g < math.inf for g in bptt["gradients_by_round"])
            and bptt["fp32_restored"] == bptt["bf16_synced"] == 267, "Incomplete recurrent gradients")
    require(greedy["batch_size"] == 50 and sorted(x["task"] for x in greedy["checks"]) == sorted(TASKS)
            and all(x["count"] == x["matched"] == 50 and x["actual"] == x["reference"]
                    and x["limit"] == CAPS[x["task"]] for x in greedy["checks"]), "Greedy parity failure")


def predictions(blob, task, dev, root):
    require(hashlib.sha256(blob).hexdigest() == dev["predictions_sha256"], "Changed dev predictions")
    data = json.loads(blob)
    require(len(data) == dev["count"] == 256 and digest([x["id"] for x in data]) == dev["ids_sha256"]
            and all(x["tokens"] > 0 and 0 <= x["nll_sum"] < math.inf for x in data)
            # Rebuild the exact left-to-right sum used on the Python 3.11 training machine.
            and reduce(add, (x["nll_sum"] for x in data), 0.)/sum(x["tokens"] for x in data) == dev["nll"]
            and dev["score"] == dev["correct"]/256, "Development IDs, likelihoods or totals changed")
    if root is not None:
        outcomes = [score_crg_example(task, x["prediction"], ref)
                    for x, ref in zip(data, rows(root, task, "dev"), strict=True) if x["id"] == ref["id"]]
        require(len(outcomes) == 256 and sum(v for v, _ in outcomes) == dev["format_valid"]
                and sum(c for _, c in outcomes) == dev["correct"], "Development scores changed")


def trace(record, point, root, schedules):
    steps = record.pop("step_records")
    require(record == point and record["pilot"] and record["train_examples"] == 512
            and record["example_exposures"] == 1024 and record["seed"] == SEED
            and record["shuffle_seed"] == stage_seed(SEED, record["stage"])
            and record["updates"] == len(steps) == 64 and 0 < record["weight_norm"] < math.inf,
            "Wrong pilot training protocol")
    gradient_check(steps[0])
    require(all(x["step"] == i+1 and x["epoch"] == i//32+1 and x["tokens"] > 0
                and 0 <= x["loss"] < math.inf and 0 <= x["grad_norm"] < math.inf for i, x in enumerate(steps))
            and sum(x["grad_norm"] > 1 for x in steps) == record["clipped_steps"]
            and sum(x["tokens"] for x in steps) == record["tokens"]
            and sum(x["padded"] for x in steps) == record["padded_tokens"], "Pilot trace changed")
    for i, epoch in enumerate(record["epochs"]):
        part = steps[32*i:32*(i+1)]
        require(i < 2 and epoch["epoch"] == i+1 and sum(x["tokens"] for x in part) == epoch["tokens"]
                and reduce(add, (x["tokens"]*x["loss"] for x in part), 0.)/epoch["tokens"] == epoch["loss"],
                "Pilot epoch loss mismatch")
    time_series = [(x["tokens"], x["padded"]) for x in steps]
    key = (record["train_ids_sha256"], record["schedule_sha256"], time_series)
    require(len(record["epochs"]) == 2 and schedules.setdefault(record["stage"], key) == key,
            "Unpaired pilot schedules")
    if root is not None:
        require(digest([x["id"] for x in rows(root, record["task"], "train")[:512]]) == key[0],
                "Wrong pilot training prefix")


def verify(root=None):
    folder = HERE/"preflight"
    choice = folder/"selection.json"
    best, locked = check_selection(choice), read(choice)
    inputs = dict(archive=MANIFEST_SHA, weights=WEIGHT_SHA, model_code=SNAPSHOT_SHA)
    require(locked["identity"]["inputs"] == inputs, "Pilot used different data or model")
    for s in SEEDS:
        run = read(HERE/f"report/seed{s}/summary.json")
        require(run["selection_sha256"] == sha(choice) and run["lr"] == best, "Formal selection mismatch")
    for d in DEPTHS:
        controls(folder, d, inputs)
    files, schedules = {}, {}
    with tarfile.open(folder/"pilot.tar.gz", "r:gz") as archive:
        for item in archive:
            require(item.isfile() and item.size < 2**20 and item.name not in files and len(files) < 63,
                    "Unexpected pilot archive layout")
            files[item.name] = archive.extractfile(item).read()
    for lr, candidate in zip(RATES, locked["candidates"], strict=True):
        require(candidate["stable"], "Incomplete published pilot")
        for d in DEPTHS:
            prefix = pilot_dir(Path(), d, lr)
            pilot = json.loads(files.pop(str(prefix/"pilot.json")))
            require((pilot["depth"], pilot["lr"], pilot["seed"]) == (d, lr, SEED)
                    and training_identity(pilot["env"]) == locked["identity"] and pilot["stable"]
                    and len(pilot["stages"]) == 3, "Inconsistent pilot run")
            for i, point in enumerate(pilot["stages"], 1):
                task = TASKS[i-1]
                require((point["stage"], point["task"], point["depth"], point["lr"]) == (i, task, d, lr)
                        and dict(depth=d, task=task, **point["dev"]) == candidate["cells"][(d-2)*3+i-1],
                        "Pilot cell differs from selection lock")
                trace(json.loads(files.pop(str(prefix/f"train-{i:02d}.json"))), point, root, schedules)
                predictions(files.pop(str(prefix/f"dev-{task}.json")), task, point["dev"], root)
    require(not files, "Extra pilot entries")
    log("verified_pilot", rescore=root is not None, dev_generations=6912, steps=1728,
        parity=1500, correct=[c["correct"] for c in locked["candidates"]], lr=best)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, help="Parent of crg/ for optional re-scoring of development predictions")
    verify(cli.parse_args().root)

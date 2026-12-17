"""Measure terminal decoding variation in two independent engines per benchmark."""

import argparse
from functools import partial
from importlib import import_module
import json
from pathlib import Path
import signal
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import torch

from looplora import deferred, run
from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.scoring import score_task
from . import evaluation, results, runner

BASE = runner.BASE
ROOT = runner.ROOT / "retest"
PASSES = {"a": tuple(results.LABELS), "b": tuple(reversed(results.LABELS))}
REPLAY = import_module("experiments.mixed-lora-seed11.replay")


def collapse(item, n):
    """One concatenated BA for the independent on-device projection check."""
    branches = item["all"]["branches"]
    if len(branches) != n or any(x["a"].shape[0] != 8 or x["b"].shape[1] != 8 for x in branches):
        raise ValueError("Expected all rank-eight task branches.")
    pair = {k: torch.cat([x[k] for x in branches], dim) for k, dim in (("a", 0), ("b", 1))}
    return {"all": {"branches": [pair]}}


def job(bench, key):
    directory = ROOT / bench / key
    inputs = tuple(results.REPORT / bench / f"{a}.json" for a in runner.ARMS)
    cmd = (sys.executable, "-m", f"{__package__}.retest", "worker", "--bench", bench, "--pass-name", key)
    return BASE.Job(f"{bench} terminal replay {key}", cmd, runner.ROOT / bench / "without-fisher" / "config.json",
                    directory / "vllm.log", 1, (directory / "data" / "receipt.json",), inputs)


def check_deployment(digests, receipts):
    if (set(receipts) != set(PASSES) or set(digests) != set(results.LABELS)
            or any(set(r) != set(digests) for r in receipts.values())):
        raise ValueError("Missing a terminal checkpoint or repeat.")
    weights = set()
    for arm, digest in digests.items():
        unique = set()
        for record in receipts.values():
            state = record[arm]
            if state["checkpoint"] != digest or state["before"] != state["after"] or len(state["before"]) != 64:
                raise ValueError("Changed checkpoint or weights during test generation.")
            unique.add(state["before"])
        if len(unique) != 1 or unique & weights:
            raise ValueError("Unmatched or duplicated effective Q/V projections.")
        weights.update(unique)


def source(bench, arm):
    data = results.read(bench, arm)
    cfg = (runner.main_recipe(bench) if arm == results.MAIN
           else runner.recipe(runner.ROOT, bench, arm))
    ref = evaluation.check_protocol(bench, cfg)
    end = len(ref.order)
    target = data["run"]["artifacts"]["checkpoints"][str(end)]["sha256"]
    return data, ref, end, target


def worker(bench, key):
    item = job(bench, key)
    gpu = runner.leased_gpu(item)
    directory = item.log.parent
    engine, checks = None, {}
    # Publish only complete passes. A restart always initializes a new engine.
    with TemporaryDirectory(prefix="pass-", dir=directory) as temp:
        folder = Path(temp)
        for arm in PASSES[key]:
            _, ref, n, digest = source(bench, arm)
            checkpoint = require_digest(ref.checkpoint(n), digest)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            ref.check_protocol(saved, checkpoint, checkpoint=True)
            if saved["done"] != n or len(saved["bank"]) != 24:
                raise ValueError("Invalid terminal checkpoint.")
            if engine is None:
                engine = deferred._vllm_backend(ref.config, 3, n)
            engine.config = ref.config
            engine.restore(saved["bank"])
            folded = {name: collapse(part, n) for name, part in saved["bank"].items()}
            verify = partial(REPLAY.deployed, backbone="inkling", weights=engine.weights, bank=folded)
            before, = engine.engine.apply_model(verify)
            run.evaluate_scores(ref.config, ref.manifest, ref.plans[n], engine.predict_details,
                                journal=folder / f"{arm}.json", prediction_dir=folder / arm)
            after, = engine.engine.apply_model(verify)
            if before != after:
                raise ValueError("Effective weights changed during generation.")
            checks[arm] = dict(checkpoint=digest, before=before, after=after,
                               journal=run.dataset_hash(folder / f"{arm}.json"))
        run.write_json(folder / "receipt.json", dict(bench=bench, order=list(PASSES[key]), gpu=gpu, arms=checks,
                                                     worker=run.dataset_hash(Path(__file__))))
        folder.rename(directory / "data")


def journal_scores(directory, arm, state):
    path = require_digest(directory / f"{arm}.json", state["journal"])
    return _read_json(path)["3"]


def differences(task, examples, first, second):
    delta = REPLAY.diff(first, second)
    if "wrong_to_correct" in delta:
        up, down = delta["wrong_to_correct"], delta["correct_to_wrong"]
    else:
        up = down = 0
        for row, a, b in zip(examples, first, second, strict=True):
            if a["prediction"] == b["prediction"]:
                continue
            old, new = [score_task(task, [r["prediction"]], [row]) for r in (a, b)]
            up += int(new > old)
            down += int(new < old)
    return delta | dict(score_up=up, score_down=down, score_same=len(first) - up - down)


def audit(bench):
    directories = {k: job(bench, k).outputs[0].parent for k in PASSES}
    proofs = {k: _read_json(d / "receipt.json") for k, d in directories.items()}
    if any(v["bench"] != bench or v["gpu"] not in BASE.PHYSICAL_GPUS or v["order"] != list(PASSES[k])
           or v["worker"] != run.dataset_hash(Path(__file__)) for k, v in proofs.items()):
        raise ValueError("Wrong test, config order or worker.")
    records, digests = {}, {}
    for arm in results.LABELS:
        data, ref, end, digests[arm] = source(bench, arm)
        rows = {"official": data["run"]["matrix"][str(end)]}
        paths = {"official": ref.predictions(end, 3)}
        for k, d in directories.items():
            rows[k] = journal_scores(d, arm, proofs[k]["arms"][arm])
            paths[k] = d / arm
        if any(set(r) != set(ref.order) for r in rows.values()):
            raise ValueError("Missing test tasks.")
        contrasts = {"official_a": ("official", "a"), "official_b": ("official", "b"), "a_b": ("a", "b")}
        changes = {pair: {} for pair in contrasts}
        for task in ref.order:
            examples = run.evaluation_records(ref.config, ref.manifest, task, 3)
            predictions = {}
            for label, directory in paths.items():
                path = directory / f"{task}.json"
                BASE.MAIN.audit_predictions(path, task, examples, rows[label][task])
                predictions[label] = json.loads(path.read_bytes())
            for pair, (a, b) in contrasts.items():
                changes[pair][task] = differences(task, examples, predictions[a], predictions[b])
        totals = {p: {f: sum(x[f] for x in r.values()) for f in next(iter(r.values()))} for p, r in changes.items()}
        averages = {k: mean(x["score"] for x in row.values()) for k, row in rows.items()}
        records[arm] = dict(scores=rows, averages=averages, changes=changes, totals=totals)
    check_deployment(digests, {k: v["arms"] for k, v in proofs.items()})
    folder = results.REPORT / "retest"
    folder.mkdir(exist_ok=True, parents=True)
    write_if_unset(folder / f"{bench}.json", dict(bench=bench, passes=proofs, arms=records))
    for arm, record in records.items():
        print(bench, arm, record["averages"], flush=True)


def schedule(benches, gpus):
    queue = [job(b, k) for b in benches for k in PASSES]
    for task in queue:
        task.log.parent.mkdir(parents=True, exist_ok=True)
    with BASE.SCHEDULER.supervisor(ROOT):
        BASE.schedule(runner.ROOT, queue, _read_json(runner.ROOT / "preparation.json"), gpus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "audit"))
    parser.add_argument("--bench", choices=BASE.TASKS)
    parser.add_argument("--pass-name", choices=PASSES)
    parser.add_argument("--gpus", type=int, choices=range(4), nargs="+", default=list(range(4)))
    args = parser.parse_args()

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if args.mode == "worker":
        worker(args.bench, args.pass_name)
    else:
        selected = [args.bench] if args.bench else list(BASE.TASKS)
        if args.mode == "run":
            schedule(selected, set(args.gpus))
        for name in selected:
            audit(name)

"""Repeat the original Inkling TRACE first checkpoint without changing any scores."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from looplora import deferred, run
from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from . import evaluation, results, retest, runner

ROOT = retest.ROOT / "first-stage"
BASE = runner.BASE
FIELDS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")


def job():
    return BASE.Job("TRACE first-stage replay", (sys.executable, "-m", f"{__package__}.first_stage", "worker"),
                    runner.ROOT / "trace/without-fisher/config.json", ROOT / "vllm.log", 1,
                    (ROOT / "data/receipt.json",), retest.job("trace", "a").inputs)


def comparisons(records, observed):
    ref = evaluation.main_result("trace")
    if set(records) != set(results.LABELS) or set(observed) != set(ref["order"]):
        raise ValueError("Expected the four complete stage-one grids.")
    different = {}
    for arm, record in records.items():
        row = record["matrix"]["1"]
        different[arm] = [t for t in ref["order"] if row[t]["predictions_sha256"] != observed[t]["predictions_sha256"]]
    official = records[results.MAIN]
    replacement = results.metrics(official["matrix"] | {"1": observed}, ref["frozen_scores"], ref["order"])
    return dict(different=different, metrics_changed=[k for k in FIELDS if replacement[k] != official["metrics"][k]])


def worker():
    gpu = runner.leased_gpu(job())
    data, ref, n, _ = retest.source("trace", results.MAIN)
    digest = data["run"]["artifacts"]["checkpoints"]["1"]["sha256"]
    file = require_digest(ref.checkpoint(1), digest)
    saved = torch.load(file, map_location="cpu", weights_only=True)
    ref.check_protocol(saved, file, checkpoint=True)
    if saved["done"] != 1 or len(saved["bank"]) != 24:
        raise ValueError("Expected the original first-stage checkpoint.")
    engine = deferred._vllm_backend(ref.config, 3, n)
    engine.restore(saved["bank"])
    verify = partial(retest.REPLAY.deployed, backbone="inkling", weights=engine.weights, bank=saved["bank"])
    with TemporaryDirectory(prefix="first-", dir=ROOT) as temp:
        directory = Path(temp)
        before, = engine.engine.apply_model(verify)
        run.evaluate_scores(ref.config, ref.manifest, ref.plans[1], engine.predict_details,
                            journal=directory / "scores.json", prediction_dir=directory / "predictions")
        after, = engine.engine.apply_model(verify)
        if before != after:
            raise ValueError("Effective weight change.")
        run.write_json(directory / "receipt.json", dict(gpu=gpu, before=before, after=after, checkpoint=digest,
                                                       worker=run.dataset_hash(Path(__file__)),
                                                       journal=run.dataset_hash(directory / "scores.json")))
        directory.rename(ROOT / "data")


def audit():
    item = job()
    state = _read_json(item.outputs[0])
    records = {a: results.read("trace", a)["run"] for a in results.LABELS}
    first = records[results.MAIN]["artifacts"]["checkpoints"]["1"]["sha256"]
    if (state["worker"] != run.dataset_hash(Path(__file__)) or state["checkpoint"] != first
            or state["before"] != state["after"] or state["gpu"] not in BASE.PHYSICAL_GPUS):
        raise ValueError("Changed first-stage replay receipt.")
    scores = retest.journal_scores(ROOT / "data", "scores", state)
    differences = comparisons(records, scores)
    changes = {}
    for task, point in scores.items():
        rows = run.load_rows(BASE.MANIFESTS["trace"], task, "test")
        file = ROOT / "data/predictions" / f"{task}.json"
        BASE.MAIN.audit_predictions(file, task, rows, point)
        original = runner.main_directory("trace", False) / "predictions/stage-1-depth-3" / file.name
        BASE.MAIN.audit_predictions(original, task, rows, records[results.MAIN]["matrix"]["1"][task])
        changes[task] = retest.differences(task, rows, json.loads(original.read_bytes()), json.loads(file.read_bytes()))
    out = results.REPORT / "retest/trace-first-stage.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    write_if_unset(out, dict(receipt=state, comparison=differences, changes=changes, scores=scores))
    print(differences, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker", "audit"))
    parser.add_argument("--gpus", type=int, choices=range(4), nargs="+", default=list(range(4)))
    options = parser.parse_args()
    if options.mode == "worker":
        worker()
    else:
        if options.mode == "run":
            ROOT.mkdir(parents=True, exist_ok=True)
            with BASE.SCHEDULER.supervisor(ROOT):
                BASE.schedule(runner.ROOT, [job()], _read_json(runner.ROOT / "preparation.json"), set(options.gpus))
        audit()

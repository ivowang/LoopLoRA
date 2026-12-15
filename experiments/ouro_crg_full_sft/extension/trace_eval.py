"""Evaluate committed TRACE stages. Independent workers can drain the same queue."""

import argparse
from contextlib import ExitStack
import gc
from pathlib import Path
import time

import torch

from ..analysis import SEEDS
from ..audit import require
from ..common import lock, log, read, run_dir, sha, stage_file, verify_model, weights, write
from ..model import load, load_stage
from ..storage import operate
from .trace_audit import verify_point
from .trace_data import DEPTHS, ORDER, STAGES, TEST_N, rows, verify_data
from .trace_io import check_runtime, identity, metrics, runtime, write_examples
from .trace_pilot import selection
from .trace_protocol import EVAL_FILES, checked_prefix, evaluation_spec
from .trace_runtime import EVAL_BATCH, EVAL_CAPACITY, score_predictions


def evaluate(root, seed, d, stage, dest, env, refs):
    _, hashes = checked_prefix(root, seed, d)
    spec = evaluation_spec(root, seed, d, stage, hashes[stage])
    require((spec["batch"], spec["capacity"]) == (EVAL_BATCH, EVAL_CAPACITY), "Wrong decode layout")
    keys = dict(seed=seed, depth=d, stage=stage)
    log("begin_evaluation", **keys, sha256=hashes[stage])
    start = time.monotonic()
    # The layer hooks close over the previous backend in a long-lived evaluation worker.
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if stage:
        path = weights(root, seed, d, stage)
        if not path.exists():
            operate(root, seed, d, stage, "restore")
        require(sha(path) == hashes[stage], "Incorrect checkpoint for evaluation")
    backend = load(d)
    if stage:
        load_stage(backend, path)
    evidence = read(root/"trace-inputs.json")
    scores, proofs = {}, {}
    for task in ORDER:
        manifest, output = dest/f"{task}.json", dest/f"{task}.jsonl.gz"
        if manifest.exists():
            receipt = read(manifest)
            check_runtime(receipt["environment"], *EVAL_FILES)
            require(receipt["task"] == task and receipt["spec"] == spec
                    and identity(receipt["environment"]) == identity(env), "Wrong partial evaluation")
            point = verify_point(task, output, receipt, evidence["tasks"][task]["test"], refs[task])
        else:
            started = time.monotonic()
            answers, batches = score_predictions(backend, d, task, refs[task])
            point = metrics(task, answers, refs[task])
            signature = write_examples(output, answers)
            elapsed = time.monotonic()-started
            receipt = dict(spec=spec, environment=env, task=task, metrics=point, batches=batches,
                           predictions_sha256=signature, seconds=elapsed)
            verify_point(task, output, receipt, evidence["tasks"][task]["test"], None)
            write(manifest, receipt)
            log("trace_test", **keys, task=task, seconds=elapsed, **point)
        scores[task], proofs[task] = point, sha(manifest)
    require(sum(r["count"] for r in scores.values()) == TEST_N, "Incomplete TRACE test data")
    write(dest/"result.json", dict(spec=spec, proofs=proofs, scores=scores, environment=env,
                                   peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start))
    log("evaluation_committed", **keys, seconds=time.monotonic()-start)


def claim(root, seeds, depths, stages, env, refs):
    # Prefer longer jobs. A task is resumable, a whole checkpoint is the unit of GPU ownership.
    for seed in seeds:
        for d in depths:
            folder = run_dir(root, seed, d)
            if not (folder/"config.json").is_file():
                continue
            for k in stages:
                dest = folder/"eval"/f"{k:02d}"
                if (k and not stage_file(folder, k).is_file()) or (dest/"result.json").exists():
                    continue
                with ExitStack() as stack:
                    try:
                        stack.enter_context(lock(dest/".eval.lock"))
                    except BlockingIOError:
                        continue
                    if not (dest/"result.json").exists():
                        evaluate(root, seed, d, k, dest, env, refs)
                        return True
    return False


def run(root, seeds, depths, stages, limit):
    verify_model()
    verify_data(root)
    env = runtime(*EVAL_FILES)
    choice = read(root/"selection.json")
    require(choice == selection(root) and identity(env) == choice["identity"],
            "Wrong selection or evaluation environment")
    refs = {t: rows(root, t, "test") for t in ORDER}
    count = 0
    while (not limit or count < limit) and claim(root, seeds, depths, stages, env, refs):
        count += 1
    log("queue_drained", checkpoints=count, seeds=seeds, depths=depths, stages=stages)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--depths", nargs="+", type=int, choices=DEPTHS, default=DEPTHS[::-1])
    cli.add_argument("--stages", nargs="+", type=int, choices=STAGES, default=STAGES)
    cli.add_argument("--limit", type=int, default=0, help="Stop after this many checkpoints (0 drains all ready)")
    args = cli.parse_args()
    run(args.root, args.seeds, args.depths, args.stages, args.limit)

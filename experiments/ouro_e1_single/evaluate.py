"""Decode one immutable model at a time, independently of the training GPUs."""

from contextlib import ExitStack
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    WEIGHT_SHA, environment, lock, log, read, sha, snapshot, verify_model, write,
)
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH
from experiments.ouro_crg_full_sft.model import load, load_stage
from experiments.ouro_e1_order.evaluate import decode_task
from .protocol import (
    CONFIG, DEPTH, END, SEED, identity, inputs, jobs, load_plan, locations, require,
)


def score(backend, data, env, version, arm, step, tasks):
    receipt, path, folder = locations(arm, step)
    if step:
        entry = read(receipt)
        require((entry["arm"], entry["step"], entry["tasks"]) == (arm, step, list(tasks)),
                "Wrong evaluation request")
        expected = entry["model_sha256"]
    else:
        require(arm == "base", "Expected shared base at 0")
        path, expected = snapshot()/"model.safetensors", WEIGHT_SHA
    require(sha(path) == expected, f"Weight hash: {arm}/{step}")
    # Also reload the base if this worker previously scored another model.
    load_stage(backend, path)
    torch.cuda.reset_peak_memory_stats()
    source = dict(arm=arm, step=step, checkpoint_sha256=expected, evaluator=version)
    log("score_begin", arm=arm, step=step, count=len(tasks))
    scores = {}
    for task in tasks:
        point, raw = folder/f"{task}.json", folder/f"{task}.jsonl.gz"
        if point.is_file():
            old = read(point)
            require(old["source"] == source and old["task"] == task
                    and old["metrics"]["sha256"] == sha(raw), f"Invalid previous receipt: {point}")
            scores[task] = old["metrics"]
            continue
        start = time.monotonic()
        scores[task] = decode_task(backend, task, data[task], raw)
        write(point, dict(task=task, metrics=scores[task], source=source,
                          gpu=env["gpu_uuid"], elapsed=time.monotonic()-start))
        log("scored", arm=arm, step=step, task=task, correct=scores[task]["correct"])
    write(folder/"done.json", dict(source=source, environment=env, scores=scores,
                                   peak_bytes=torch.cuda.max_memory_allocated()))
    log("scored_snapshot", arm=arm, step=step, tasks=len(tasks))
    if 0 < step < END:
        path.unlink()  # This worker owns the lock on this transient copy only.


def worker():
    verify_model()
    env, data = environment(), inputs("dev")
    version = identity(env, "evaluate")
    require(EVAL_BATCH == CONFIG["eval_batch"], "Decoder batch changed")
    torch.manual_seed(SEED)
    backend = load(DEPTH)
    # First release the short-lived, single-task copies near the end of mix.
    # The two final models have a fixed independent replay and stay on disk.
    queue = sorted(jobs(load_plan()[1]), key=lambda r: (len(r[2]), r[1] not in (0, END), r[1]))
    log("worker", gpu=env["gpu_uuid"], version=version)
    while queue:
        for job in queue.copy():
            arm, step, tasks = job
            receipt, _, folder = locations(arm, step)
            if (folder/"done.json").exists():
                queue.remove(job)
                continue
            if step and not receipt.exists():
                continue
            with ExitStack() as stack:
                try:
                    stack.enter_context(lock(folder/".lock"))
                except BlockingIOError:
                    continue
                if not (folder/"done.json").exists():
                    score(backend, data, env, version, arm, step, tasks)
                queue.remove(job)
                break
        else:
            if queue:
                time.sleep(2)
    log("evaluation_complete", gpu=env["gpu_uuid"])


if __name__ == "__main__":
    worker()

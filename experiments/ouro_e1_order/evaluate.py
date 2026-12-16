"""Evaluate read-only snapshots off the training GPUs. Only CRG dev is decoded."""

from argparse import ArgumentParser
from contextlib import ExitStack
import gzip
import json
import time

import torch

from experiments.ouro_crg_full_sft.common import (
    WEIGHT_SHA, atomic, environment, lock, log, read, sha, snapshot, verify_model, write,
)
from experiments.ouro_crg_full_sft.decode import EVAL_BATCH, predict
from experiments.ouro_crg_full_sft.model import load, load_stage
from looplora.crg_scoring import score_crg_example
from looplora.run import EVAL_TOKENS, measured_score

from .protocol import CAPS, CONFIG, DEPTH, END, SEED, identity, inputs, jobs, load_plan, locations, require


def decode_task(backend, name, records, output):
    require(len(records) == 256 and EVAL_TOKENS[name] == CAPS[name], "Wrong dev split or cap")
    predictions = predict(backend, name, records, DEPTH)
    texts = [t for t, _, _ in predictions]
    flags = [score_crg_example(name, p, ex) for p, ex in zip(texts, records, strict=True)]
    stats = measured_score(name, records, texts, outcomes=flags)
    with atomic(output) as tmp:
        with tmp.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as z:
            for ex, pred, (valid, correct) in zip(records, predictions, flags, strict=True):
                row = dict(id=ex["id"], prediction=pred[0], finish_reason=pred[1],
                           generated_tokens=pred[2], format_valid=valid, correct=correct)
                z.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    stats.update(cap=CAPS[name], length_stops=sum(p[1] == "length" for p in predictions),
                 generated_tokens=sum(p[2] for p in predictions), sha256=sha(output))
    return stats


def evaluate(backend, data, arm, g, tasks, env, version):
    receipt, model, dest = locations(arm, g)
    if arm == "base":
        model, expected = snapshot()/"model.safetensors", WEIGHT_SHA
    else:
        entry = read(receipt)
        require((entry["arm"], entry["step"], entry["tasks"]) == (arm, g, list(tasks)),
                f"Checkpoint/request mismatch at {arm} {g}")
        expected = entry["model_sha256"]
    require(sha(model) == expected, f"Changed checkpoint at {model}")
    torch.cuda.reset_peak_memory_stats()
    # Explicitly reload even for the common base if this worker has scored other arms.
    if g:
        load_stage(backend, model)
    else:
        require(not getattr(backend, "_used_for_e1", False), "Start a fresh worker for the base")
    backend._used_for_e1 = True
    source = dict(arm=arm, step=g, checkpoint_sha256=expected, evaluator=version)
    log("score_begin", arm=arm, step=g, count=len(tasks))
    scores = {}
    for name in tasks:
        point, output = dest/f"{name}.json", dest/f"{name}.jsonl.gz"
        if point.exists():
            saved = read(point)
            require(saved["source"] == source and saved["task"] == name
                    and sha(output) == saved["metrics"]["sha256"], "Corrupt dev receipt")
            scores[name] = saved["metrics"]
            continue
        start = time.monotonic()
        scores[name] = decode_task(backend, name, data[name], output)
        write(point, dict(source=source, task=name, metrics=scores[name],
                          gpu=env["gpu_uuid"], elapsed=time.monotonic()-start))
        log("scored", arm=arm, step=g, task=name, seconds=round(time.monotonic()-start, 2))
    write(dest/"done.json", dict(source=source, scores=scores, environment=env,
                                 peak_bytes=torch.cuda.max_memory_allocated()))
    if 0 < g < END:
        model.unlink()  # Only this job's transient BF16 copy. Keep both final models.
    log("scored_snapshot", arm=arm, step=g, tasks=len(tasks))


def worker(base_only=False):
    verify_model()
    _, points = load_plan()
    env = environment()
    version = identity(env, ("protocol.py", "evaluate.py"))
    data = inputs("dev")
    require(EVAL_BATCH == CONFIG["eval_batch"], "Decoder batch changed")
    torch.manual_seed(SEED)
    backend = load(DEPTH)
    choices = sorted(jobs(points), key=lambda x: (x[1], x[0]))
    if base_only:
        choices = choices[:1]
    while True:
        pending = False
        for arm, g, tasks in choices:
            receipt, _, dest = locations(arm, g)
            if (dest/"done.json").exists():
                continue
            pending = True
            if g and not receipt.exists():
                continue
            with ExitStack() as stack:
                try:
                    stack.enter_context(lock(dest/".lock"))
                except BlockingIOError:
                    continue
                if (dest/"done.json").exists():
                    continue
                evaluate(backend, data, arm, g, tasks, env, version)
                break
        else:
            if not pending:
                return
            time.sleep(2)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--base-only", action="store_true")
    worker(cli.parse_args().base_only)

"""Claim and score committed checkpoints. All workers may share the same queue."""

import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import time

import torch

from looplora.crg_scoring import score_crg_example
from looplora.run import EVAL_TOKENS, measured_score
from .common import (DEPTHS, SEED, STAGES, TASKS, atomic, environment, lock, log, prefix_length,
                     read, rows, run_dir, sha, stage_file, stage_hash, training_identity, verify_data,
                     verify_model, weights, write)
from .decode import EVAL_BATCH, predict
from .model import encoded, load, load_stage, teacher


def score_task(root, backend, depth, task, output):
    start = time.monotonic()
    records = rows(root, task, "test")
    if len(records) != 400:
        raise ValueError("Incomplete test split")
    predictions = predict(backend, task, records, depth)
    texts = [item[0] for item in predictions]
    outcomes = [score_crg_example(task, pred, ex) for ex, pred in zip(records, texts, strict=True)]
    metrics = measured_score(task, records, texts, outcomes=outcomes)
    likelihood = teacher(backend, encoded(backend.tokenizer, records), depth)
    nll_sum = sum(item[0] for item in likelihood)
    tokens = sum(item[1] for item in likelihood)
    with atomic(output) as tmp:
        with tmp.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as fp:
            for record, pred, (valid, correct), (loss, n) in zip(
                    records, predictions, outcomes, likelihood, strict=True):
                data = dict(id=record["id"], prediction=pred[0], finish_reason=pred[1],
                            generated_tokens=pred[2], format_valid=valid, correct=correct,
                            nll_sum=loss, tokens=n)
                fp.write((json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n").encode())
    metrics.update(nll=nll_sum/tokens, tokens=tokens, cap=EVAL_TOKENS[task],
                   lengths=sum(p[1] == "length" for p in predictions),
                   generated_tokens=sum(p[2] for p in predictions), predictions_sha256=sha(output),
                   seconds=time.monotonic()-start)
    return metrics


def evaluate(root, seed, d, stage, dest, env):
    folder = run_dir(root, seed, d)
    config = read(folder/"config.json")
    if (config["depth"] != d or config["seed"] != seed or config["tasks"] != list(TASKS)
            or config["lr"] != read(root/"selection.json")["lr"]
            or config["selection_sha256"] != sha(root/"selection.json")
            or training_identity(config["environment"]) != training_identity(env)):
        raise ValueError("Training and evaluation identity mismatch")
    keys = dict(seed=seed, depth=d, stage=stage)
    weight_sha = stage_hash(folder, stage)
    if stage:
        entry = read(stage_file(folder, stage))
        if (entry["config_sha256"] != sha(folder/"config.json")
                or entry["parent_sha256"] != stage_hash(folder, stage-1)
                or any(entry[k] != v for k, v in keys.items())):
            raise ValueError("Stage config, parent or depth differs")
    if stage and sha(weights(root, seed, d, stage)) != weight_sha:
        raise ValueError("Checkpoint integrity failure")
    spec = dict(**keys, batch=EVAL_BATCH, checkpoint_sha256=weight_sha,
                config_sha256=sha(folder/"config.json"), decode="ouro_hf_greedy",
                code={k: env["code"][k] for k in ("evaluate.py", "decode.py", "model.py")})
    log("begin_evaluation", **keys, sha256=weight_sha)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    backend = load(d)
    if stage:
        load_stage(backend, weights(root, seed, d, stage))
    points = {}
    # A task receipt is written only after every per-example record was flushed.
    for task in TASKS:
        output = dest / f"{task}.jsonl.gz"
        manifest = dest / f"{task}.json"
        if manifest.is_file():
            receipt = read(manifest)
            point = receipt["metrics"]
            if (receipt["spec"] != spec or receipt["task"] != task
                    or sha(output) != point["predictions_sha256"]):
                raise ValueError("Existing evaluation has a different identity or payload")
        else:
            point = score_task(root, backend, d, task, output)
            write(manifest, dict(spec=spec, task=task, metrics=point, gpu=env["gpu_uuid"]))
            log("test", **keys, task=task, **point)
        points[task] = point
    write(dest/"result.json", dict(spec=spec, environment=env, scores=points,
                                   peak_bytes=torch.cuda.max_memory_allocated()))
    log("evaluation_committed", **keys, correct=sum(x["correct"] for x in points.values()))


def next_ready(root, seed, depths, stages, env):
    for stage in stages:
        for d in depths:
            folder = run_dir(root, seed, d)
            if not (folder/"config.json").exists() or stage > prefix_length(folder):
                continue
            dest = folder / "eval" / f"{stage:02d}"
            if (dest/"result.json").is_file():
                continue
            with ExitStack() as stack:
                try:
                    stack.enter_context(lock(dest/".eval.lock"))
                except BlockingIOError:
                    continue
                if not (dest/"result.json").is_file():
                    evaluate(root, seed, d, stage, dest, env)
                    return True
    return False


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--depths", type=int, nargs="+", choices=DEPTHS, default=[4, 3, 2])
    cli.add_argument("--stages", type=int, nargs="+", choices=STAGES, default=list(STAGES))
    args = cli.parse_args()
    verify_data(args.root)
    verify_model()
    env = environment()
    while next_ready(args.root, args.seed, args.depths, args.stages, env):
        pass
    log("queue_drained", seed=args.seed)


if __name__ == "__main__":
    main()

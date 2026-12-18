"""Paired TRACE evaluation of the native Ouro runs with unmodified HF generation."""
import argparse
import gc
import gzip
import json
from pathlib import Path
import time

import torch

from experiments.ouro_crg_full_sft.common import atomic, digest, lock, log, sha, write
from looplora.run import EVAL_TOKENS
from looplora.scoring import score_task
from .audit import verify as verify_predictions
from .decode import output, prepare, run_task
from .evidence import chain
from .native_generation import DEPTH, Recorder, binding, collect, validate_model, verify_blocks
from .ouro_native import TAG, verify
from .protocol import GRID, check, inputs, settings


def check_pair(first, replay):
    keys = ("recipe", "score", "rows", "texts", "rows_sha256", "batches", "cache_batches")
    check(first["source"] == dict(replay["source"], kind="primary") and
          replay["source"]["kind"] == "replay" and all(first[k] == replay[k] for k in keys),
          f"Independent generation mismatch on {first['source']['task']}")


def evaluate(arm, n, rec, replay, recipe):
    kind = "replay" if replay else "primary"
    where = output(TAG, arm, n, kind)
    backend = None
    for task, rows in zip(settings(TAG)[2], inputs(TAG,"dev"), strict=True):
        proof = where/f"{task}.json"
        generated = where/f"{task}.jsonl.gz"
        source = dict(tag=TAG, arm=arm, budget=n, task=task, step=rec["step"], kind=kind,
                      model=rec["model"], ids=digest([r["id"] for r in rows]), cap=EVAL_TOKENS[task],
                      decoder=sha(Path(__file__)))
        if replay:
            _, _, first = verify_predictions(TAG, n, arm, rec, task, rows, kind="primary")
        if proof.exists():
            _, _, prior = verify_predictions(TAG, n, arm, rec, task, rows, kind=kind)
            check(prior["recipe"] == recipe, "Unexpected evaluation recipe")
            if replay:
                check_pair(first, prior)
            continue
        if backend is None:
            backend = prepare(TAG, arm, n, rec, replay)
            validate_model(backend)
        torch.cuda.reset_peak_memory_stats()
        log("decoding", tag=TAG, arm=arm, n=n, task=task, kind=kind, cache=recipe["cache_implementation"])
        start = time.monotonic()
        recorder = Recorder(backend)
        results, sizes = run_task(recorder, rows, task, DEPTH, replay)
        items, batches, blocks = collect(recorder, task, rows, results, sizes, replay)
        texts = [item["prediction"] for item in items]
        score = score_task(task, texts, rows)
        info = dict(source=source, recipe=recipe, score=score, rows=len(rows), batches=batches,
                    cache_batches=blocks, texts=digest(texts), rows_sha256=digest(items))
        verify_blocks(info, items, recipe)
        if replay:
            check_pair(first, info)
        with atomic(generated) as tmp:
            buf = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in items)
            tmp.write_bytes(gzip.compress(buf.encode(), mtime=0))
        dt = time.monotonic()-start
        write(proof, dict(info, seconds=dt, sha256=sha(generated), peak_bytes=torch.cuda.max_memory_allocated(),
                          gpu_uuid=str(torch.cuda.get_device_properties(0).uuid)))
        log("task", tag=TAG, arm=arm, n=n, task=task, kind=kind, score=score, seconds=round(dt,2))


def run(budgets, mode, selector, archived=False):
    training = verify(archived=archived, full=True)
    recipe = binding(training, archived)
    for n in budgets:
        for replay in {"both":(False,True), "primary":(False,), "replay":(True,)}[mode]:
            for arm in ("mixed", f"cl{n//1000:03d}"):
                if selector != "both" and (selector == "mixed") != (arm == "mixed"):
                    continue
                rec = chain(TAG, arm, tensors=True).get(n)
                check(rec, f"Missing committed {arm}/{n}")
                if replay:
                    check(all((output(TAG,arm,n,"primary")/f"{t}.json").is_file()
                              for t in settings(TAG)[2]), "Incomplete primary")
                with lock(output(TAG,arm,n,"replay" if replay else "primary")/"worker.lock"):
                    evaluate(arm, n, rec, replay, recipe)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--budget", type=int, nargs="+", choices=GRID, required=True)
    cli.add_argument("--mode", choices=["both","primary","replay"], default="both")
    cli.add_argument("--arm", choices=["both","cl","mixed"], default="both")
    cli.add_argument("--archived", action="store_true")
    args = cli.parse_args()
    run(args.budget, args.mode, args.arm, args.archived)

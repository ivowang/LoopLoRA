"""Compare native decoding with the repository's generate_batched on long dev prompts."""

import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from looplora.run import EVAL_TOKENS, generate_batched
from looplora.training import prompt_ids
from .common import CONTEXT, DEPTHS, TASKS, digest, environment, log, rows, verify_model, write
from .decode import EVAL_BATCH, predict
from .model import load


def check(root, depth):
    verify_model()
    backend = load(depth)

    def cost(row):
        return len(prompt_ids(backend.tokenizer, row["prompt"], CONTEXT))

    cfg = SimpleNamespace(max_new_tokens=0, max_length=CONTEXT, eval_cache_gib=0.,
                          eval_batch=EVAL_BATCH, device="cuda")
    results = []
    for i in (9, 8, 2, 7, 6, 4, 3, 5, 0, 1):
        task = TASKS[i]
        start = time.monotonic()
        records = sorted(rows(root, task, "dev"), key=cost)[-EVAL_BATCH:]
        torch.cuda.reset_peak_memory_stats()
        actual = [x[0] for x in predict(backend, task, records, depth)]
        ref = generate_batched(backend, records, cfg, depth, task)
        row = dict(task=task, ids=digest([r["id"] for r in records]),
                   actual=digest(actual), reference=digest(ref),
                   limit=EVAL_TOKENS[task], width=cost(records[-1]), count=len(records),
                   matched=sum(x == y for x, y in zip(actual, ref, strict=True)),
                   peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start)
        log("parity", **row)
        if actual != ref:
            raise ValueError("Greedy predictions differ from repository generation")
        results.append(row)
    write(root/"preflight"/f"greedy-d{depth}.json",
          dict(depth=depth, device=environment(), batch_size=EVAL_BATCH, checks=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("depth", type=int, choices=DEPTHS)
    args = cli.parse_args()
    check(args.root, args.depth)

"""Independently reconstruct TRACE batch shapes and the two prompt lengths per test ID."""

import argparse
import gzip
import json
from pathlib import Path

from ..audit import require
from ..common import CONTEXT, atomic, digest, log, read, sha, snapshot, verify_model
from .trace_data import CAPS, EXT, ORDER, TEST_N, rows, verify_data

FILE = EXT/"trace-preflight/trace-layout.json.gz"
LAYOUT_SHA = "0e632cc588515afc60934bc4eb81511f8568a655dceebb77c628b06d4f277ac8"


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def summarize(task, pairs):
    cap = CAPS[task]
    prompts = [min(p, CONTEXT-cap) for p, t in pairs]
    teacher = [min(p, CONTEXT-t) for p, t in pairs]
    lengths = sorted(prompts)
    layout = []
    while lengths:
        candidates = lengths[:64]
        micro = candidates[:24576//(candidates[-1]+cap)]
        require(micro, "Evaluation item exceeds budget")
        layout.append([micro[-1], len(micro)])
        del lengths[:len(micro)]
    return dict(batches=layout, padded_prompts=sum(w*n for w, n in layout),
                truncated_decode=sum(p+cap > CONTEXT for p, t in pairs),
                truncated_teacher=sum(p+t > CONTEXT for p, t in pairs),
                different_prefixes=sum(a != b for a, b in zip(prompts, teacher, strict=True)),
                references_over_cap=sum(t > cap for p, t in pairs), cap=cap)


def measure(root):
    from tokenizers import Tokenizer
    verify_model()
    verify_data(root)
    tokenizer = Tokenizer.from_file(str(snapshot()/"tokenizer.json"))
    tasks = {}
    for task in ORDER:
        records = rows(root, task, "test")
        sizes = [[1+len(tokenizer.encode(row[k], add_special_tokens=False).ids)
                  for k in ("prompt", "target")] for row in records]
        item = summarize(task, sizes)
        tasks[task] = dict(**item, ids_sha256=digest([r["id"] for r in records]), lengths=sizes)
        log("trace_layout", task=task, batches=len(item["batches"]), different=item["different_prefixes"],
            over_cap=item["references_over_cap"], padded=item["padded_prompts"])
    return dict(tasks=tasks, schedule_sha256=sha(root/"trace-inputs.json"))


def verify(path=FILE):
    receipt = load(path)
    require(digest(receipt) == LAYOUT_SHA, "Raw token lengths or generation layout changed")
    plan = path.parent/"trace-inputs.json"
    require(sha(plan) == receipt["schedule_sha256"] and set(receipt["tasks"]) == set(ORDER),
            "Layout uses a different plan")
    specs = read(plan)["tasks"]
    layouts = {}
    for task in ORDER:
        record = receipt["tasks"][task].copy()
        pairs = record.pop("lengths")
        spec = specs[task]["test"]
        require(len(pairs) == spec["count"] and record.pop("ids_sha256") == spec["ids_sha256"]
                and all(p > 0 and 0 < t < CONTEXT for p, t in pairs)
                and digest([[min(p+t, CONTEXT), t] for p, t in pairs]) == spec["lengths_sha256"]
                and digest([t for p, t in pairs]) == spec["target_sizes_sha256"]
                and max(p for p, t in pairs) == spec["max_prompt"]
                and record == summarize(task, pairs), f"Wrong test layout for {task}")
        layouts[task] = record["batches"]
    require(sum(n for groups in layouts.values() for _, n in groups) == TEST_N, "Missing test IDs")
    return layouts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, help="Parent of trace/ and trace-inputs.json for tokenization")
    args = cli.parse_args()
    if args.data is not None:
        result = measure(args.data)
        if not FILE.exists():
            with atomic(FILE) as tmp, tmp.open("wb") as fp:
                with gzip.GzipFile(filename="", mode="wb", fileobj=fp, mtime=0) as out:
                    out.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
        require(load(FILE) == result, "Tokenized lengths changed")
    log("verified_layout", batches=sum(map(len, verify().values())))

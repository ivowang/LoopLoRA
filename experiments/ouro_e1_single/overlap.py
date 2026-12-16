"""Numerical repeatability where earlier three-pass training used identical initial batches."""

from collections import Counter
import gzip
import json
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import read, sha
from .protocol import ARMS, END, PARENT, TASKS, load_plan, require

PARENT_RECORDS = PARENT/"report/records.zip"
PARENT_SHA = "dbbaf79b326dc91de3021e4a87b64abca0727f382d943019864a06cf2b72618e"


def prefix(current, previous):
    keys = ("task", "local", "step", "tokens", "padded", "batch_sha256")
    shared, first = 0, {}
    for a, b in zip(current, previous):
        if any(a[k] != b[k] for k in keys):
            break
        shared += 1
        for k in ("grad_norm", "loss"):
            if a[k] != b[k] and k not in first:
                first[k] = dict(step=shared, single=a[k], previous=b[k])
    return dict(identical_batch_prefix=shared, first_difference=first)


def compare(base, raw):
    require(sha(PARENT_RECORDS) == PARENT_SHA, "Changed comparison archive")
    points = load_plan()[1]
    report = dict(previous_records_sha256=PARENT_SHA, base_matches=[], arms={})
    with ZipFile(PARENT_RECORDS) as z:
        def old_rows(a, g, task):
            path = f"dev/{a}/{g:04}/{task}.jsonl.gz"
            return [json.loads(row) for row in gzip.decompress(z.read(path)).splitlines()]

        for t in TASKS:
            if raw["base", 0, t] == old_rows("base", 0, t):
                report["base_matches"].append(t)
        for arm in ARMS:
            receipts = [read(base/"train"/arm/f"{g:04}.json") for g in points[arm] if g]
            old = [json.loads(z.read(n)) for n in sorted(z.namelist())
                   if n.startswith(f"train/{arm}/") and n.endswith(".json")
                   and n.split("/")[-1][0].isdigit()]
            current = [u for r in receipts for u in r["updates"]]
            previous = [u for r in old for u in r["updates"]]
            require(len(current) == END and len(previous) == 3000, "Comparison inputs")
            info = prefix(current, previous)
            n = info["identical_batch_prefix"]
            require(n == dict(seq=100, mix=965)[arm], "Actual shared prefix differs from plan")
            info["common_observations"] = []
            common = set(r["step"] for r in old if r["step"] <= n).intersection(points[arm])
            require(sorted(common) == ([100] if arm == "seq" else [300, 600, 900, 951]),
                    "Shared checkpoints")
            for g in sorted(common):
                x, = (r for r in receipts if r["step"] == g)
                y, = (r for r in old if r["step"] == g)
                shared_tasks = sorted(set(x["tasks"]).intersection(y["tasks"]))
                expected = {100: [TASKS[0]], 951: ["isomorphic_strings"]}.get(g, sorted(TASKS))
                require(shared_tasks == expected, "Task alignment across runs")
                total = Counter()
                for task in shared_tasks:
                    for a, b in zip(raw[arm, g, task], old_rows(arm, g, task), strict=True):
                        require(a["id"] == b["id"], "Comparison ID")
                        total.update(n=1, single=a["correct"], previous=b["correct"],
                                     different_answers=int(a["prediction"] != b["prediction"]),
                                     different_outcomes=int(a["correct"] != b["correct"]))
                info["common_observations"].append(dict(
                    step=g, tasks=shared_tasks, same_weights=x["model_sha256"] == y["model_sha256"], **total,
                    gap_pp=100*(total["single"]-total["previous"])/total["n"]))
            report["arms"][arm] = info
    return report

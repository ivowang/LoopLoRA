"""Paired exposure budgets for the three cells, checked against the review tables."""
from collections import Counter
import csv
from dataclasses import dataclass
from functools import cache
from itertools import groupby
import json
import os
from pathlib import Path
from random import Random
import unicodedata

from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.ouro_peft_scaling import protocol as original

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DOC = REPO / "docs/studies/peft-scaling-replication"
TAGS = ("ouro-trace", "inkling-crg", "inkling-trace")
SEED = 101
GRID = tuple(1000 << i for i in range(10))
ARMS = ("mixed", *(f"cl{b//1000:03d}" for b in GRID))
POOLS = (1000, 1000, 1000, 1000, 1000, 154, 893, 1000)
COMMON = (0, 1, 2, 3, 4, 6, 7)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def root():
    return Path(os.environ["REP_ROOT"])


def rows(name):
    with (DOC / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@cache
def settings(tag):
    check(tag in TAGS, "Unknown model and benchmark")
    model, bench = tag.split("-")
    tasks = tuple(r["task"] for r in rows("splits") if r["benchmark"] == bench)
    return model, bench, tasks, 4 if model == "ouro" else 3


def budget(tag, n):
    return next(r for r in rows("budgets") if r["model_benchmark"] == tag and int(r["exposures_per_arm"]) == n)


def quota(n):
    size = sum(POOLS)
    counts = [n * p // size for p in POOLS]
    for i in sorted(range(len(POOLS)), key=lambda x: -(POOLS[x]*n % size))[:n-sum(counts)]:
        counts[i] += 1
    return counts


def splits(n):
    width = (n + 15)//16
    low, r = divmod(n, width)
    return [low+1]*r + [low]*(width-r)


def mix_interval(counts, rng):
    """Match the sequential batch histogram within every interval, mixing inside each batch."""
    capacity = [v for count in counts for v in splits(count)]
    slots = [v-len(COMMON) for v in capacity]
    groups = [list(COMMON) for _ in capacity]
    packets = [(counts[5], 5)]
    for t in COMMON:
        n = counts[t] - len(capacity)
        packets.extend([(n//2, t), (n-n//2, t)])
    rng.shuffle(packets)
    for k, t in sorted(packets, key=lambda a: -a[0]):
        ix = list(range(len(capacity)))
        rng.shuffle(ix)
        ix.sort(key=lambda j: -slots[j])
        check(0 <= k <= len(ix), "Unsatisfiable task packet")
        for j in ix[:k]:
            slots[j] -= 1
            groups[j].append(t)
    check(set(slots) == {0} and [len(g) for g in groups] == capacity, "Interval overflow")
    rng.shuffle(groups)
    for batch in groups:
        rng.shuffle(batch)
    return groups


def stream(pool, task, size):
    rng = Random(SEED*1009 + task + 1)
    out = []
    while len(out) < size:
        shuffled = list(range(pool))
        rng.shuffle(shuffled)
        out.extend(shuffled)
    return out[:size]


def trace_batches(n, mixed):
    ids = [stream(p, t, q) for t, (p, q) in enumerate(zip(POOLS, quota(n), strict=True))]
    bounds = sorted(set(x for x in GRID if x <= n) | set(range(sum(POOLS), n+1, sum(POOLS))))
    rng = Random(2000003 * SEED)
    serial, joint = [[] for _ in POOLS], []
    offset = [0] * len(POOLS)
    for b in bounds:
        stop = quota(b)
        inc = [x-y for x, y in zip(stop, offset)]
        if mixed:
            for batch in mix_interval(inc, rng):
                item = []
                for t in batch:
                    item.append((t, ids[t][offset[t]]))
                    offset[t] += 1
                joint.append(item)
        else:
            for t, extra in enumerate(inc):
                for w in splits(extra):
                    start = offset[t]
                    serial[t].append([(t, j) for j in ids[t][start:start+w]])
                    offset[t] += w
        check(offset == stop, "Interval quota")
    return joint if mixed else [g for stage in serial for g in stage]


@dataclass
class Plan:
    tag: str
    arm: str
    batches: list
    ends: dict
    outputs: dict
    cal: list
    key: str


def plan(tag, arm):
    model, bench, tasks, depth = settings(tag)
    check(arm in ARMS, "Unexpected trajectory")
    mixed = arm == "mixed"
    n = GRID[-1] if mixed else int(arm[2:])*1000
    if bench == "trace":
        groups = trace_batches(n, mixed)
    else:
        check(tuple(original.TASKS) == tasks, "CRG order")
        groups = [[(tasks.index(t), j) for t, j in b] for b in original.plan(arm)]
    target = budget(tag, n)
    field = "mixed_schedule_sha256" if mixed else "cl_schedule_sha256"
    key = digest(groups)
    check(target[field] == key and sum(map(len, groups)) == n
          and len(groups) == int(target["updates_per_arm"]), "Schedule differs from locked budget")
    outputs = {int(budget(tag, x)["updates_per_arm"]): x for x in (GRID if mixed else [n])}
    ends, cal = {}, []
    if mixed:
        check(all(len({t for t, _ in b}) >= (7 if bench == "trace" else 10) for b in groups), "Unmixed batch")
    else:
        end = 0
        for t, section in groupby(groups, lambda b: b[0][0]):
            part = list(section)
            check(t == len(cal) and all(k == t for b in part for k, _ in b), "Serial order")
            ix = [j for b in part for k,j in b][:128]
            check(len(ix) == len(set(ix)), "Repeated calibration example")
            cal.append(ix)
            end += len(part)
            ends[end] = t+1
        check(len(cal) == len(tasks), "Incomplete stream")
    return Plan(tag, arm, groups, ends, outputs, cal, key)


def inputs(tag, split):
    _, bench, tasks, _ = settings(tag)
    check(split in ("train", "dev"), "Only training and development inputs are used")
    trace = bench == "trace"
    src = Path(os.environ["REP_DATA"]) / ("extension/trace" if trace else "crg")
    mf = HERE.parent / ("trace-order1-seed11/trace-manifest.json" if trace else
                         "crg-algorithmic-seed11/data-manifest.json")
    manifest = read(mf)
    info = {r["task"]: r for r in rows("splits") if r["benchmark"] == bench}
    def load(t, section):
        p = src/t/f"{section}.jsonl"
        check(sha(p) == manifest["tasks"][t]["splits"][section]["sha256"], f"Changed data in {p}")
        return [json.loads(line) for line in p.read_text().splitlines()]
    def canonical(r):
        return " ".join(unicodedata.normalize("NFKC", r["prompt"]).split())
    data = []
    for t in tasks:
        items = load(t,split)
        if split == "dev":
            held = {canonical(r) for r in load(t,"test")}
            items = [r for r in items if canonical(r) not in held][:256]
        check(digest([r["id"] for r in items]) == info[t][split+"_ids_sha256"], f"{split} IDs for {t}")
        data.append(items)
    return data


def lengths(tag):
    src = HERE.parent/"mixed-lora-seed11"
    l = read(src/"logs"/"lengths"/f"{tag}.json")
    check(digest(l) == read(src/"report"/f"{tag}.json")["replay"]["lengths_sha256"], "Token lengths")
    return l


def validate(tag):
    mixed = plan(tag, "mixed")
    lengths_by_task = lengths(tag)
    for g, n in mixed.outputs.items():
        joint = mixed.batches[:g]
        serial = plan(tag, f"cl{n//1000:03d}")
        u = budget(tag, n)
        check(digest(joint) == u["mixed_schedule_sha256"], "Mixed prefix")
        check(Counter(map(len,joint)) == Counter(map(len,serial.batches)), "Unequal batch sizes")
        def indices(batches):
            result = [[] for _ in lengths_by_task]
            for group in batches:
                for t, i in group:
                    result[t].append(i)
            return result
        a = indices(joint)
        check(a == indices(serial.batches), "Row order")
        check(all(items == stream(len(lengths_by_task[t]),t,len(items)) for t,items in enumerate(a)),
              "Unpaired permutations")
        check(sum(lengths_by_task[t][j][1] for t,items in enumerate(a) for j in items)
              == int(u["target_tokens_per_arm"]), "Target tokens")
        check(sum(map(len,serial.cal)) == int(u["cl_calibration_rows"]), "Calibration")
    print(tag, "verified all paired schedules", len(mixed.batches))


if __name__ == "__main__":
    for tag in TAGS:
        for section in ("train", "dev"):
            inputs(tag, section)
        validate(tag)

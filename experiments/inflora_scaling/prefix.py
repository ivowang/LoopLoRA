"""A separate LoRA stream for every proper task prefix, with two exact stops."""
from collections import Counter
from dataclasses import dataclass
from random import Random

from experiments.ouro_crg_full_sft.common import digest
from .protocol import DOC, LONG, SEED, TAGS, check, csv_file, lengths, plan, rep, root, schedule_tag, settings


def mixed_home(tag, k):
    check(1 <= k < len(settings(tag)[2]), "Only train proper prefixes")
    return root()/"prefix-lora"/tag/f"{k:02d}"


def selection(batches, k):
    return [b for b in batches if b[0][0] < k]


def indices(groups, k):
    rows = [[] for _ in range(k)]
    for b in groups:
        for t,j in b:
            check(0 <= t < k, "Later task in training")
            rows[t].append(j)
    return rows


def assign(portion, k, rng):
    """Reserve one slot per frequent task, then distribute the extras by cumulative deficit."""
    streams = indices(portion,k)
    count = len(portion)
    sizes = list(map(len,portion))
    if k == 1:
        return list(portion)
    frequent = [t for t,seq in enumerate(streams) if len(seq) >= count]
    check(len(frequent)>=2 and min(sizes)>=len(frequent), "Cannot mix this prefix")
    left = [len(seq)-count*(t in frequent) for t,seq in enumerate(streams)]
    total = sum(left)
    given = [0]*k
    order = list(range(k))
    rng.shuffle(order)
    rng.shuffle(sizes)
    result, at, slot = [], [0]*k, 0
    for width in sizes:
        group = frequent.copy()
        while len(group) < width:
            slot += 1
            t = max(order, key=lambda i: slot*left[i] - total*given[i])
            check(given[t] < left[t], "Quota exhausted")
            group.append(t)
            given[t] += 1
        rng.shuffle(group)
        result.append([])
        for t in group:
            result[-1].append((t,streams[t][at[t]]))
            at[t] += 1
    check(given == left and at == list(map(len,streams)), "Incomplete interval")
    return result


def compare(serial, mixed, k):
    check(indices(serial,k) == indices(mixed,k), "Wrong IDs or per-task order")
    check(all(len({t for t,j in b}) >= min(k,2) for b in mixed), "Not mixed within effective batches")
    check(Counter(map(len,serial))==Counter(map(len,mixed)), "Different update counts or batch widths")


@dataclass
class Prefix:
    batches: list
    outputs: dict
    key: str


def stream(tag, k, *, pair=None):
    tasks = settings(tag)[2]
    check(1 <= k < len(tasks), "Full-task streams already exist")
    a,b = pair or [plan(tag,n) for n in LONG]
    first = selection(a.batches,k)
    second = selection(b.batches,k)
    # New rows occur after the first stop within each task, not in the
    # concatenated curriculum. No regrouping of successive single-task batches.
    extra = []
    for t in range(k):
        old = [g for g in first if g[0][0] == t]
        full = [g for g in second if g[0][0] == t]
        check(full[:len(old)] == old, "128k is not nested within 256k")
        extra.extend(full[len(old):])
    rng = Random(2000003*SEED)
    groups = assign(first,k,rng)
    compare(first,groups,k)
    groups.extend(assign(extra,k,rng))
    compare(second,groups,k)
    return Prefix(groups,{len(first):LONG[0],len(second):LONG[1]},digest(groups))


def audit():
    rows = []
    for tag in TAGS:
        pair = [plan(tag,n) for n in LONG]
        lens = lengths(tag)
        tasks = settings(tag)[2]
        for k in range(1,len(tasks)+1):
            reuse = k==len(tasks)
            q = rep.plan(schedule_tag(tag),"mixed") if reuse else stream(tag,k,pair=pair)
            for n,serial in zip(LONG,pair,strict=True):
                g = list(serial.ends)[k-1]
                joint, prefix = q.batches[:g], serial.batches[:g]
                check(q.outputs[g] == n, "Mismatch at the shared checkpoint")
                compare(prefix,joint,k)
                tokens = sum(lens[t][i][1] for b in joint for t,i in b)
                rows.append(dict(tag=tag,budget=n,k=k,last_task=tasks[k-1],
                                 actual_examples=sum(map(len,joint)),updates=g,target_tokens=tokens,
                                 min_tasks_per_update=min(len({t for t,_ in b}) for b in joint),
                                 reused=int(reuse),mixed_sha256=digest(joint),inflora_sha256=digest(prefix),
                                 per_task_sha256=digest(indices(joint,k))))
        print(tag,"verified",2*len(tasks),"pairs")
    check(len(rows)==72 and sum(r["reused"] for r in rows)==8, "Task-count grid")
    csv_file(DOC/"prefixes.csv",rows)


if __name__ == "__main__":
    audit()

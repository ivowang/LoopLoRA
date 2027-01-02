"""Fixed coordinates. Model input construction never uses answer labels."""

from collections import Counter
from hashlib import sha256
import string
import numpy as np

from experiments.order_scale.design import SEEDS, ORDERS
from experiments.posttraining.mmlu_check import screened_out
from experiments.posttraining.fixed_decode import ENDS

K = 10
N_CAL = 512
N_TEST = 1536
N_CROSS = 128
BRANCHES = ("MCI", "RR", "MIX")


def select_pool(rows):
    def key(x):
        return x["question"].strip(), tuple(sorted(x["options"]))

    buckets = Counter(key(x) for x in rows)
    ids = [str(x["question_id"]) for x in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated question identifier")
    selected = [
        i
        for i, x in enumerate(rows)
        if len(x["options"]) == K and buckets[key(x)] == 1 and not screened_out(x)
    ]
    return sorted(
        selected,
        key=lambda i: sha256(f"loop-readout/20270102/{ids[i]}".encode()).digest(),
    )


def locations(j, r, t):
    if j not in range(K) or r not in range(K) or t not in range(K):
        raise ValueError("Invalid rotation")
    p = (j + r) % K
    return p, (p + t) % K


def template(x, r, t):
    if len(x["options"]) != K:
        raise ValueError("Expected ten options")
    parts = [""] * K
    for j, item in enumerate(x["options"]):
        p, lab = locations(j, r, t)
        parts[p] = f"{string.ascii_uppercase[lab]}. {item}"
    return (
        x["question"].strip()
        + "\n\n"
        + "\n".join(parts)
        + "\n\nAnswer with only the letter of the correct option."
    )


def split_positions(panel):
    if panel == "shift":
        return range(N_CAL + N_TEST)
    if panel == "cross":
        return range(N_CAL, N_CAL + N_CROSS)
    raise ValueError(panel)


def spec(panel):
    return 4, len(split_positions(panel)), K, K if panel == "cross" else 1, K


def coordinates(panel):
    return [
        (i, r, t)
        for i in split_positions(panel)
        for r in range(K)
        for t in range(spec(panel)[3])
    ]


def offsets(seqs):
    lens = np.array([len(x) for x in seqs], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    flat = np.fromiter((v for x in seqs for v in x), dtype=np.int32, count=int(off[-1]))
    return flat, off


def pack(off, cap):
    ns = np.diff(off)
    if len(ns) == 0 or off[0] != 0 or min(ns) < 1 or max(ns) > min(cap, 4096):
        raise ValueError("Invalid prompt lengths")
    cost, idx = 0, []
    for i in np.argsort(ns, kind="stable"):
        if cost + ns[i] > cap:
            yield idx
            cost, idx = 0, []
        cost += int(ns[i])
        idx.append(int(i))
    yield idx


def readout_names(which):
    if which == "pilot":
        return list(ENDS)
    if which == "window":
        return [x[:-3] + str(t).zfill(3) for x in ENDS[1:] for t in (64, 128)]
    if which in ("main", "others"):
        orders = BRANCHES if which == "main" else [x for x in ORDERS if x != "MCI"]
        return (list(ENDS) if which == "main" else []) + [
            f"{s}-{obj}-{o}@192" for s in SEEDS for obj in ("sft", "rl") for o in orders
        ]
    raise ValueError(which)


def choose(names):
    selections = ("main", "pilot", "others", "window")
    options = set(x for q in selections for x in readout_names(q))
    result = []
    for name in names:
        if name in selections:
            result.extend(readout_names(name))
        elif name in options:
            result.append(name)
        else:
            raise ValueError(name)
    if not result:
        raise ValueError("No readout states")
    return list(dict.fromkeys(result))

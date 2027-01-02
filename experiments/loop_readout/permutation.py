"""Unseen option orders. The index is from new slot to original content."""

from collections import defaultdict
from hashlib import sha256
import numpy as np
from .design import K, template

COUNT = 3
DONORS = 8


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def permutations(uid):
    used = {tuple(np.roll(np.arange(K), offset)) for offset in range(K)}
    out = []
    for attempt in range(200):

        def key(j):
            return sha256(f"loop-perm/20270102/{uid}/{attempt}/{j}".encode()).digest()

        current = tuple(sorted(range(K), key=key))
        if current not in used:
            out.append(current)
            used.add(current)
        if len(out) == COUNT:
            return np.asarray(out, dtype=np.int64)
    raise ValueError("Not enough distinct permutations")


def inputs(p):
    need(
        p.shape == (len(p), COUNT, K)
        and p.dtype.kind in "iu"
        and (np.sort(p, axis=-1) == np.arange(K)).all(),
        "Bad permutation",
    )


def gold_slots(p, gold):
    inputs(p)
    need(
        gold.shape == (len(p),)
        and gold.dtype.kind in "iu"
        and np.isin(gold, range(K)).all(),
        "Invalid gold",
    )
    return (p == gold[:, None, None]).argmax(-1)


def pack_content(p, content):
    inputs(p)
    need(
        content.shape == (len(p), K) and np.isfinite(content).all(),
        "Bad content scores",
    )
    return np.take_along_axis(content[:, None, :], p, axis=-1)


def foreign(categories):
    subs = defaultdict(list)
    for i, x in enumerate(categories):
        subs[x].append(i)
    out = np.zeros((len(categories), DONORS), np.int64)
    for ix in subs.values():
        need(len(ix) > DONORS, "Too few distinct same-category donors")
        out[ix] = np.asarray([np.roll(ix, -i) for i in range(1, DONORS + 1)]).T
    return out


def encode_new(row, existing, encode):
    need(len(existing) == K and len(row["options"]) == K, "Missing options")
    fresh = []
    for slots in permutations(row["question_id"]):
        permuted = dict(
            question=row["question"], options=[row["options"][j] for j in slots]
        )
        fresh.append(encode(template(permuted, 0, 0)))
    need(
        len(set(tuple(seq) for seq in (*existing, *fresh))) == K + COUNT,
        "Repeated tokenized input",
    )
    return fresh

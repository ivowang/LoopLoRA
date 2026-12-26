"""Fixed-size memory from seen training IDs. The answer prefix includes EOS."""
from functools import lru_cache
import random

import torch

CAPACITY = 256
TOP = 32


def selection(order, seen):
    """Keep a nested, task-balanced subsample independently of dev scores."""
    if not 1 <= seen <= len(order) or seen > CAPACITY:
        raise ValueError("Unknown task count")
    chosen = []
    for i in range(seen):
        eligible = list(dict.fromkeys(order[i]))
        random.Random(101000 + i).shuffle(eligible)
        size = CAPACITY // seen + int(i < CAPACITY % seen)
        if len(eligible) < size:
            raise ValueError("Insufficient unique examples in seen stage")
        chosen.append(eligible[:size])
    return chosen


@lru_cache(maxsize=256)
def _cycle(size, epoch, index):
    order = list(range(size))
    random.Random(f"lgr:101:{size}:{epoch}:{index}").shuffle(order)
    return tuple(order)


def sample(ids, step):
    if step < 0:
        raise ValueError("Negative step")
    return [row[_cycle(len(row), step // len(row), i)[step % len(row)]] for i, row in enumerate(ids)]


def buckets(logits, indices):
    """Teacher-selected classes plus their complement, summed without cancellation."""
    p = logits.float().softmax(-1)
    keep = p.gather(-1, indices)
    tail = p.scatter(-1, indices, 0.).sum(-1, keepdim=True)
    return torch.cat((keep, tail), dim=-1)


def phi(p):
    return 2. * p.clamp_min(1.e-30).sqrt()


@torch.no_grad()
def teacher(logits, k=TOP):
    if not 0 < k < logits.shape[-1]:
        raise ValueError("Top-k requires a nonempty tail")
    ids = logits.topk(k, dim=-1).indices
    return ids, phi(buckets(logits, ids))


def residual(logits, ids, ref):
    return phi(buckets(logits, ids)) - ref

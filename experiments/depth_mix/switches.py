"""Retrospective diagnostic of all 32 single-call changes on generated pass bits."""
import numpy as np

from experiments.long_training_retention.catalog import require
from . import policy as p


def diagnose(binary, target):
    require(binary.ndim == 2 and binary.shape[0] == 16 and np.isin(binary, [0,1]).all(),
            "Expected all literal placements")
    require(target in ("old", "new"), "Select old losses or new gains")
    # Mark when substitution of old calls has moved the item to the all-old answer state.
    z = (binary == int(target == "old"))
    require(not z[0].any() and z[-1].all(), "Wrong endpoints")
    reversals = np.zeros(z.shape[1], dtype=int)
    for mask in range(16):
        for d in range(4):
            bit = 1 << d
            if not mask & bit:
                reversals += z[mask] & ~z[mask|bit]
    depth = np.array([mask.bit_count() for mask in range(16)])
    shortest = np.where(z, depth[:,None], 5).min(0)
    return dict(n=z.shape[1], nonmonotone=int((reversals>0).sum()), reversals=int(reversals.sum()),
                **{key:int((shortest == i).sum()) for i,key in enumerate(("one","two","three","four"),1)},
                **{f"d{d+1}":int(z[1 << d].sum()) for d in range(4)})


def metrics(y):
    x = y[[p.POLICIES.index(s) for s in p.BINARY]]
    k, i = np.indices((10,10))
    rows = []
    def add(label, mask, task=0):
        panel = x[:, mask, :].reshape(16, -1)
        new = label == "new"
        chosen = (panel[0] == int(new)) & (panel[-1] == int(not new))
        stats = diagnose(panel[:, chosen], "new" if new else "old")
        rows.append(dict(subset=label, i=task, **stats))
    add("new", (i == k) & (k > 0))
    add("old", i < k)
    add("previous", i == k-1)
    add("earlier", i < k-1)
    add("terminal", (k == 9) & (i < k))
    for j in range(9):
        add("old", (i == j) & (k > i), j+1)
    return rows

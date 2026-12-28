"""On the same previous-task failures, compare a local word repair to full generation."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from experiments.long_training_retention.catalog import digest, require
from . import policy as p


@lru_cache(maxsize=1)
def positions():
    """Retain only k = i + 1. The earlier analysis may use older, task-specific anchors elsewhere."""
    from experiments.loop_continuation import evidence as old, factorial
    probe = old.read(old.RECORDS / f"{p.ARM}-probe.json")
    meta = old.read(old.RECORDS / f"{p.ARM}-calls.json")
    require(meta["dev"] == probe["files"]["dev"] and meta["driver"] == probe["driver"] and
            meta["arm"] == p.ARM, "Different earlier intervention")
    calls = old.unpack(old.RECORDS / f"{p.ARM}-calls.npz", meta["file"])
    panels, _ = old.load(p.ARM, "dev", False)
    out = []
    for i, d in sorted(panels.items()):
        cases = factorial.cases(d, i)
        z = calls[i]
        require(list(zip(z["k"], z["q"], strict=True)) == sorted(cases), "Misaligned previous errors")
        for j, (k, q) in enumerate(sorted(cases)):
            if k != i+1:
                continue
            case = cases[k, q]
            gap = z["gap"][j]
            pos = int(z["pos"][j])
            require(case["first"] and pos == case["pos"] and gap.shape == (16,) and np.isfinite(gap).all()
                    and gap[0] < 0 and gap[15] > 0 and np.array_equal(gap[list(factorial.CONTROLS)], case["checks"]),
                    "Incorrect reference prefix or endpoints")
            out.append((int(i), int(q), pos, gap.tolist()))
    require(len(out) == 465, "Changed adjacent failure panel")
    return out


def status(old, x, pos):
    """Equal through the old correct prefix, including the first deviation of the new snapshot."""
    require(0 <= pos < len(old), "Old trajectory did not emit this reference token")
    if old[:pos] != x[:pos]:
        return "earlier"
    return "through" if old[:pos+1] == x[:pos+1] else "at"


def trace(loader):
    states = {s: [] for s in p.POLICIES}
    groups = defaultdict(list)
    for i, q, pos, _ in positions():
        groups[i].append((q, pos))
    for i, selected in groups.items():
        old = loader(i+1, p.OLD, i)
        for label in p.POLICIES:
            items = loader(i+1, label, i)
            require(len(old) == len(items) == 256, "Wrong generation size")
            for q, pos in selected:
                require(old[q]["id"] == items[q]["id"], "Different question")
                states[label].append(status(old[q]["token_ids"], items[q]["token_ids"], pos))
    return dict(panel=digest(positions()), states=states)


def check(row):
    n, prefix, correct = row["n"], row["through"], row["correct"]
    require(n == 465 and row["earlier"] + row["at"] + prefix == n and
            min(row["earlier"], row["at"], prefix) >= 0, "Wrong generation categories")
    def check_joint(a, b, ab):
        require(0 <= a <= n and 0 <= b <= n and max(0, a+b-n) <= ab <= min(a, b),
                "Invalid overlap")
    check_joint(prefix, correct, row["through_correct"])
    if row["native"] is not None:
        check_joint(row["native"], correct, row["native_correct"])
        check_joint(row["native"], prefix, row["native_through"])


def summarize(proof, lookup):
    require(proof["panel"] == digest(positions()) and set(proof["states"]) == set(p.POLICIES),
            "Missing prefix evidence")
    rows = []
    for label in p.POLICIES:
        state = np.array(proof["states"][label])
        require(state.shape == (465,) and np.isin(state, ["at", "earlier", "through"]).all(), "Bad statuses")
        through = state == "through"
        y = np.array([lookup[i+1, label]["cells"][i-1]["pass"][q] for i, q, _, _ in positions()], bool)
        if label == p.CURRENT:
            require(not y.any() and (state == "at").all(), "Current endpoint differs at selected failures")
        if label == p.OLD:
            require(y.all() and through.all(), "Previous endpoint differs at selected failures")
        row = dict(label=label, n=len(y), earlier=int((state == "earlier").sum()), at=int((state == "at").sum()),
                   through=int(through.sum()), correct=int(y.sum()), through_correct=int((through & y).sum()),
                   native=None, native_correct=None, native_through=None, native_tie=None)
        if label in p.BINARY:
            mask = sum(1 << d for d, char in enumerate(label) if char == "O")
            gap = np.array([z[mask] for _, _, _, z in positions()])
            ok = gap > 0
            row.update(native=int(ok.sum()), native_correct=int((ok & y).sum()),
                       native_through=int((ok & through).sum()), native_tie=int((gap == 0).sum()))
        check(row)
        rows.append(row)
    return rows

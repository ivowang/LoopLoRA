"""Post-hoc development strata defined by stochastic scores at the shared start."""

import numpy as np

from .analytics import paired
from .records import DEV, aligned


def partitions(start, draws):
    if [(x["uid"], j) for x in start for j in range(8)] != [(x["uid"], x["sample"]) for x in draws]:
        raise ValueError("Samples do not match greedy question order")
    count = np.asarray([x["score"] for x in draws]).reshape(-1, 8).sum(1)
    return np.where(count == 0, "none", np.where(count == 8, "all", "variable"))


def cohort_rows(panels):
    results = []
    for suite in DEV[:3]:
        draw = panels.get(("start", 4, "sample", suite))
        before = panels.get(("start", 4, "dev", suite))
        if draw is None or before is None:
            continue
        strata = partitions(before, draw)
        for obj in ("sft", "rl"):
            keys = [(f"{order}-{obj}-192", 4, "dev", suite) for order in ("seq", "mixed")]
            if any(k not in panels for k in keys):
                continue
            vectors = aligned(before, *(panels[k] for k in keys))
            for label in ("none", "variable", "all"):
                keep = strata == label
                if not keep.any():
                    continue
                start, seq, mixed = vectors[:, keep]
                stats = paired(seq, mixed)
                row = dict(
                    suite=suite, objective=obj, cohort=label, n=len(start), start_passes=int(start.sum())
                )
                for name, x in (("seq", seq), ("mixed", mixed)):
                    row[name + "_passes"] = int(x.sum())
                    row[name + "_new"] = int((x > start).sum())
                    row[name + "_lost"] = int((x < start).sum())
                row.update(gap=stats["diff"], **{k: stats[k] for k in ("win", "loss", "tie")})
                results.append(row)
    return results

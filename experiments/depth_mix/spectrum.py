"""Low-dimensional SVD of effective LoRA matrix interpolation, before adding the base."""
from math import fsum
import os
from pathlib import Path

import numpy as np

from experiments.long_training_retention.catalog import require, sha, read_csv
from . import policy as p


def project(previous, current, fraction, r=8):
    """Use two thin QR factorizations, then an SVD of a 2r × 2r matrix."""
    require(fraction in (0.25, 0.5, 0.75), "Unknown interpolation")
    a, b = (np.asarray(x, dtype=np.float64) for x in previous)
    c, d = (np.asarray(x, dtype=np.float64) for x in current)
    require(a.shape == c.shape and b.shape == d.shape and a.shape[0] == b.shape[1] == r
            and min(a.shape[1], b.shape[0]) >= 2*r, "Unexpected rank or dimensions")
    qo, ro = np.linalg.qr(np.column_stack((b, d)))
    qi, ri = np.linalg.qr(np.column_stack((a.T, c.T)))
    coefficients = np.repeat([1.0-fraction, fraction], r)
    u, singular, vt = np.linalg.svd((ro * coefficients) @ ri.T)
    require(singular.shape == (2*r,) and singular[0] > 0 and np.isfinite(singular).all(), "Invalid spectrum")
    scale = np.sqrt(singular[:r])
    return (scale[:, None] * (vt[:r] @ qi.T), (qo @ u[:, :r]) * scale, singular)


def summarize(rows):
    ranks = [row["numerical_rank"] for row in rows]
    return dict(minimum_rank=min(ranks), maximum_rank=max(ranks),
                pooled_percent=100*fsum(x["tail"] for x in rows)/fsum(x["total"] for x in rows),
                max_percent=100*max(x["tail"]/x["total"] for x in rows))


def snapshots():
    import torch
    keys = {c["k"]: c["model"] for c in p.reference()["cells"]}
    root = Path(os.environ["LOOP_ADAM_ROOT"]) / p.ARM
    previous = None
    for k in range(1, 11):
        path = root / f"stage-{k}.pt"
        require(sha(path) == keys[k], "Incorrect checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)
        current = {}
        for name, layer in sorted(state.items()):
            (a, b), = layer["updates"]
            require(a.shape == (8, 2048) and b.shape == (2048, 8), "Unexpected LoRA factors")
            current[name] = a.numpy(), b.numpy()
        if previous is not None:
            require(len(previous) == 48 and previous.keys() == current.keys(), "Wrong targets")
            yield k, previous, current
        previous = current


def compute():
    for k, previous, current in snapshots():
        for label in p.CONTROLS:
            fraction = int(label[1:])/100
            for name, left in previous.items():
                _, _, s = project(left, current[name], fraction)
                yield dict(k=k, label=label, name=name, numerical_rank=int((s > s[0]*1e-6).sum()),
                           total=float(s@s), tail=float(s[8:]@s[8:]),
                           **{f"s{i}": float(v) for i, v in enumerate(s, 1)})


def summaries():
    panels = {}
    for row in read_csv(p.HERE/"records"/"singular.csv"):
        key = int(row["k"]), row["label"]
        block = panels.setdefault(key, {})
        values = np.array([float(row[f"s{i}"]) for i in range(1, 17)])
        require(np.isfinite(values).all() and (np.diff(values)<=0).all() and values[7] > values[8] and
                values[-1] > values[0]*1e-6 and int(row["numerical_rank"]) == 16,
                "Different interpolation rank or ill-defined top eight")
        require(row["name"] not in block and np.isclose(values@values, float(row["total"]), rtol=1e-7) and
                np.isclose(values[8:]@values[8:], float(row["tail"]), rtol=1e-7), "Inconsistent spectrum")
        block[row["name"]] = dict(total=float(row["total"]), tail=float(row["tail"]), numerical_rank=16,
                                  gap=1-values[8]/values[7])
    targets = {f"core.{j}.{q}_proj" for j in range(24) for q in ("q","v")}
    require(set(panels) == {(k,s) for k in range(2,11) for s in p.CONTROLS}
            and all(set(pairs) == targets for pairs in panels.values()), "Incomplete Q/V spectra")
    return [dict(k=k, label=s, **summarize(block.values()),
                 total=fsum(x["total"] for x in block.values()), tail=fsum(x["tail"] for x in block.values()),
                 min_gap=min(x["gap"] for x in block.values())) for (k,s),block in panels.items()]


def run():
    from .report import csv_table
    rows = list(compute())
    require(len(rows) == 1296, "Incomplete spectra")
    path = p.HERE/"records"/"singular.csv"
    csv_table(path, rows)
    print(path.name, sha(path), len(rows))


if __name__ == "__main__":
    run()

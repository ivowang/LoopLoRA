"""Low-dimensional SVD of effective LoRA matrix interpolation, before adding the base."""
from math import fsum
import os
from pathlib import Path

import numpy as np

from experiments.long_training_retention.catalog import require, sha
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


def run():
    from .report import csv_table
    rows = list(compute())
    require(len(rows) == 1296, "Incomplete spectra")
    path = p.HERE/"records"/"singular.csv"
    csv_table(path, rows)
    print(path.name, sha(path), len(rows))


if __name__ == "__main__":
    run()

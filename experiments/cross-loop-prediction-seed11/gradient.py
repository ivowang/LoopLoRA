"""Exploratory geometry of the saved first derivatives. Reads no dev responses."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent / "report"
STORE = Path("/data0/ziyi/looplora") / REPORT.parent.name / "measurements"
METHODS = ("state", "paired", "shuffle", "diff", "current", "exact", "shuffle2", "shuffle3", "shuffle4")
TOL = 1e-6


def squared(x):
    return float(np.sum(x * x))


def outside(basis, value, cutoff):
    """Squared distance to {basis @ W}, using the column space of each projection."""
    if basis.ndim != 2 or value.ndim != 2 or basis.shape[0] != value.shape[0]:
        raise ValueError("Inconsistent output dimensions.")
    u, s, _ = np.linalg.svd(basis, full_matrices=False)
    u = u[:, s > cutoff * s[0]]
    return squared(value - u @ (u.T @ value))


def component(state, diff, rule):
    return dict(
        state_sq=squared(state),
        rule_sq=squared(rule),
        dot=float(np.sum(rule * state)),
        orth_sq=outside(state, rule, TOL),
        orth_lo_sq=outside(state, rule, 1.0e-7),
        orth_hi_sq=outside(state, rule, 1.0e-5),
        joint_sq=outside(np.hstack((state, diff)), rule, TOL),
    )


def aggregate(records, c, c0):
    def total(k):
        return sum(float(x[k]) for x in records)

    base, rule = total("state_sq"), total("rule_sq")
    if min(base, rule, c, c0) <= 0:
        raise ValueError("Degenerate gradient.")
    return dict(
        outside=total("orth_sq") / rule,
        outside_state=total("orth_sq") / base,
        outside_lo=total("orth_lo_sq") / rule,
        outside_hi=total("orth_hi_sq") / rule,
        joint=total("joint_sq") / rule,
        relative_norm=np.sqrt(rule / base),
        cosine=total("dot") / np.sqrt(base * rule),
        slope_ratio=c * rule / (c0 * base),
    )


def rebuild(state, diff, a, transformed, r, current):
    if not current:
        if not np.array_equal(a, transformed):
            raise ValueError("Conditions do not share A.")
        return state - (state - diff) @ r.T
    transform = transformed @ np.linalg.pinv(a)
    if squared(transformed - transform @ a) > 1e-10 * squared(transformed):
        raise ValueError("Current substitution is outside A.")
    return state @ transform.T


def read_verified(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Stale measurement in {path}.")


def collect():
    import torch

    for model in ("ouro", "inkling"):
        with (REPORT / f"inventory-{model}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            group = model + "-" + row["bench"]
            i = int(row["i"])
            path = STORE / group / f"{i:02d}"
            read_verified(path / "probes.json", row["probes_sha256"])
            meta = json.loads((path / "probes.json").read_bytes())
            if meta["sha256"] != row["factors_sha256"] or meta["samples"] != 128:
                raise ValueError("Unexpected direction inventory.")
            read_verified(path / "probes.pt", meta["sha256"])
            bank = torch.load(path / "probes.pt", map_location="cpu", weights_only=True)
            scale = meta["scales"]
            for key in bank["state"]:
                _, layer, projection = key.split(".")

                def inputs(name):
                    a, b, r, first = bank[name][key]
                    if first or a.shape[0] != 8:
                        raise ValueError("Different first loop gate or rank.")
                    return (
                        a.numpy().astype(float),
                        -b.numpy().astype(float) / scale[name],
                        r.numpy().astype(float),
                    )

                a, state, _ = inputs("state")
                _, diff, _ = inputs("diff")
                for name in METHODS:
                    a1, obs, r = inputs(name)
                    pred = rebuild(state, diff, a, a1, r, name == "current")
                    yield dict(
                        group=group,
                        i=i,
                        new=row["new"],
                        layer=int(layer),
                        projection=projection.removesuffix("_proj"),
                        arm=name,
                        scale=scale[name],
                        state_scale=scale["state"],
                        reconstruction_sq=squared(pred - obs),
                        **component(state, diff, obs),
                    )


def summarize(frame):
    labels = ["group", "i", "new", "arm"]
    keys = labels + ["layer", "projection"]
    if frame.duplicated(keys).any() or set(frame.arm) != set(METHODS):
        raise ValueError("Unexpected projection set.")
    summaries = []
    for tag, df in frame.groupby(labels):
        n = 24 if tag[0].startswith("ouro") else 12
        if len(df) != 2 * n or df.scale.nunique() != 1 or df.state_scale.nunique() != 1:
            raise ValueError("Incomplete projections or inconsistent scale.")
        for side in ("both", "q", "v"):
            selected = df if side == "both" else df[df.projection == side]
            if side != "both" and len(selected) != n:
                raise ValueError("Wrong projection labels.")
            metrics = aggregate(selected.to_dict("records"), df.scale.iloc[0], df.state_scale.iloc[0])
            error = np.sqrt(selected.reconstruction_sq.sum() / selected.rule_sq.sum())
            if (
                error > 1.0e-5
                or metrics["joint"] > 1.0e-8
                or (tag[-1] in ("current", "state") and metrics["outside"] > 1.0e-8)
            ):
                raise ValueError(f"Failed reconstruction {tag}/{side}: {error}, {metrics}")
            summaries.append(
                dict(zip(labels, tag, strict=True)) | dict(projection=side, reconstruction=error, **metrics)
            )
    if len(summaries) != 32 * len(METHODS) * 3:
        raise ValueError("Expected all 32 switches and both projection families.")
    return pd.DataFrame(summaries)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Requires the original probe archive.")
    dest = REPORT / "gradient-components.csv.gz"
    if parser.parse_args().extract:
        pd.DataFrame(collect()).to_csv(dest, index=False, compression={"method": "gzip", "mtime": 0})
    out = summarize(pd.read_csv(dest, float_precision="round_trip"))
    out.to_csv(REPORT / "gradient.csv", index=False)
    view = out[out.projection == "both"]
    print((100 * view.groupby(["group", "arm"]).outside.mean().unstack()).round(3).to_string())
    print("Largest relative reconstruction error", out.reconstruction.max())


if __name__ == "__main__":
    main()

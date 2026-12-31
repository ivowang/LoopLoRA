"""Identify when the archived and local runs first differ, without scoring another model."""
from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
from statistics import fmean

import torch

from .archive import DOCS, TAGS, emit_csv, pinned
from .prepare import STUDY
from .training import base, paired, read, require, sha


def overlap(x, y):
    """Mean squared cosine of principal angles. Check the actual saved bases first."""
    require(x.shape == y.shape and x.ndim == 2 and len(x) > 0, "Different ranks")
    q = []
    for a in (x.double(), y.double()):
        error = (a @ a.T - torch.eye(len(a), dtype=a.dtype)).abs().max()
        require(float(error) < 2e-6, "Non-orthonormal input factor")
        q.append(torch.linalg.qr(a.T, mode="reduced").Q)
    return float((q[0].T @ q[1]).square().sum()) / len(x)


def pilots(work):
    for tag in TAGS:
        for arm in ("lora", "inflora"):
            file = STUDY / "preflight" / tag / f"{arm}.json"
            src = work / "reference" / file
            new = work / "reproduction" / file
            require(src.read_text() == pinned(file) and
                    new.read_bytes() == (work / "reproduction-runs/preflight" / tag / file.name).read_bytes(),
                    "Unpinned pilot")
            a, b = read(src), read(new)
            for r in (a, b):
                require(r["tag"] == tag and r["mixed"] == (arm == "lora")
                        and r["restart_identical"] and r["merge_identical"], "Pilot failed")
            require(a["context"] == b["context"] and
                    all((x["tokens"], x["micro"]) == (y["tokens"], y["micro"])
                        for x, y in zip(a["steps"], b["steps"], strict=True)), "Different pilot workload")
            if arm == "lora":
                require(a["actions"][0]["initial"] == b["actions"][0]["initial"], "Different LoRA seed")
            yield dict(tag=tag, arm=arm, steps=len(b["steps"]), restart=b["restart_identical"],
                       merge=b["merge_identical"], source_first_ce=a["steps"][0]["ce"],
                       local_first_ce=b["steps"][0]["ce"], local_peak_bytes=b["peak"],
                       source_pilot=sha(src), local_pilot=sha(new))


def first(work, tag, new):
    root = base(work, tag, "inflora", new)
    path = next(iter(sorted((root / "records").glob("*.json"))))
    info = read(path)
    require(info["stage"] == 1, "Missing first calibration")
    weights = torch.load(root / f"models/{60 if tag.endswith('crg') else 64:06}.pt",
                         weights_only=True, map_location="cpu")
    proj = info["opened"]["projections"]
    require(proj.keys() == weights.keys() and len(weights) == (48 if tag.startswith("ouro") else 24),
            "Wrong Q/V coverage")
    a = {}
    for k, entry in weights.items():
        x = entry["updates"][0][0]
        require(x.shape[0] == proj[k]["rank"] and
                hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() == proj[k]["input"],
                "Not the initial input basis")
        a[k] = x
    return a, info["updates"][0]["ce"]


def calibration(work, tag):
    paired(work, tag, "inflora")
    x, xce = first(work, tag, False)
    y, yce = first(work, tag, True)
    require(x.keys() == y.keys(), "Unmatched projections")
    values = [overlap(x[k], y[k]) for k in sorted(x)]
    return dict(tag=tag, matrices=len(values), identical=sum(torch.equal(x[k], y[k]) for k in x),
                mean_overlap=fmean(values), min_overlap=min(values), max_overlap=max(values),
                source_first_ce=xce, local_first_ce=yce)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--pilots-only", action="store_true")
    args = cli.parse_args()
    work = Path(os.environ.get("WORK", Path.home() / "looplm-scaling"))
    emit_csv(DOCS / "replication/preflight.csv", list(pilots(work)), args.check)
    if not args.pilots_only:
        emit_csv(DOCS / "replication/first-calibration.csv", [calibration(work, t) for t in TAGS], args.check)

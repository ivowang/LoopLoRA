"""Local, exception-only fallback for a nonconvergent batched Fisher eigensolver."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
import re
from unittest.mock import patch

import torch

from experiments.ouro_crg_full_sft.common import lock, log, sha
from experiments.ouro_peft_order.train import calibrate, save
from looplora import fisher
from . import train
from .protocol import CL, require, run, store


def svd_rows(matrix, rank):
    """Compute diag(s[:r]) @ Vh[:r] directly instead of U[:,:r].T @ matrix."""
    x = matrix.detach().to(device="cpu", dtype=torch.float64)
    require(x.ndim == 2 and torch.isfinite(x).all(), "Nonfinite sketch input")
    scale = float(x.abs().max()) or 1.
    x = x/scale
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    result = s[:rank, None]*vh[:rank]
    total = float(x.square().sum())
    retained = float(result.square().sum())
    # Independent check of the optimum retained squared norm, in FP64.
    optimum = float(torch.linalg.eigvalsh(x @ x.T)[-rank:].sum())
    require(abs(retained-optimum) <= 1e-10*max(1., total), "SVD retained trace")
    out = (result*scale).to(matrix)
    require(torch.isfinite(out).all(), "Nonfinite fallback output")
    return out, dict(scale=scale, trace=total*scale**2, retained=retained*scale**2,
                     optimal_trace=optimum*scale**2)


def principal(original, rows, rank, record):
    """Retain the original GPU path and batch dimensions for every successful matrix."""
    work = rows
    recovered = {}
    while True:
        try:
            out = original(work, rank)
            break
        except torch.linalg.LinAlgError as err:
            match = re.search(r"Batch element (\d+)", str(err))
            if not match or rows.ndim != 3 or "eigh" not in str(err):
                raise
            i = int(match[1])
            if i in recovered or i >= len(rows):
                raise
            if work is rows:
                work = rows.clone()
            # This placeholder is never used in the result. Re-running the full
            # batch preserves the GPU solver configuration for the other entries.
            item = work[i]
            item.zero_()
            diag = item.diagonal()
            diag.copy_(torch.arange(1, len(diag)+1, device=item.device, dtype=item.dtype))
            recovered[i], info = svd_rows(rows[i], rank)
            record(rows[i], recovered[i], dict(index=i, shape=list(rows[i].shape), rank=rank,
                                               error=str(err), **info))
    for i, value in recovered.items():
        out[i].copy_(value)
    return out


def guarded_calibration(arm, bank, data, stage):
    original = fisher._principal_rows
    retries = []
    calls = 0

    def record(x, y, info):
        file = store()/"numerics"/arm/f"{stage:02}-{calls:02}-{info['index']:02}.pt"
        raw = dict(input=x.detach().cpu().contiguous().clone(), output=y.detach().cpu().contiguous().clone())
        key = save(file, raw)
        info.update(call=calls, file=file.name, sha256=key,
                    input_sha256=hashlib.sha256(raw["input"].numpy().tobytes()).hexdigest())
        retries.append(info)
        log("svd_recovery", arm=arm, stage=stage, step=stage*train.marks(arm)[0], **info)

    def guarded(rows, rank):
        nonlocal calls
        calls += 1
        return principal(original, rows, rank, record)

    # Process-local and restricted to calibration. No edits to shared sources.
    with patch.object(fisher, "_principal_rows", guarded):
        stats = calibrate(bank, data, stage)
    stats["numerics"] = dict(code=sha(Path(__file__)), calls=calls, retries=retries)
    return stats


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("arm", choices=tuple(CL.values()))
    args = cli.parse_args()
    def protected(bank, data, stage):
        return guarded_calibration(args.arm, bank, data, stage)
    with lock(run()/"locks"/f"train-{args.arm}"), patch.object(train, "calibrate", protected):
        train.train(args.arm)

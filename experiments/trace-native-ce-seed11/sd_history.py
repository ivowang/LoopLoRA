"""Audit SD-LoRA directions and measure the old update before and after the last task."""

import math
from pathlib import Path

import torch

from looplora.deferred import _read_json
from looplora.reproduce import require_digest
from looplora.run import write_json
from .trajectory import OURO, REPORT, STUDIES


def gram(parts):
    """Compute <B_i A_i, B_j A_j> for all task pairs without dense updates."""
    a = torch.cat([part["a"] for part in parts]).double()
    b = torch.cat([part["b"] for part in parts], dim=1).double()
    tasks, rank = len(parts), parts[0]["a"].size(0)
    products = (a @ a.T) * (b.T @ b)
    return products.view(tasks, rank, tasks, rank).sum((1, 3))


def check(previous, parts, amplitudes, rank):
    if (len(parts) != len(previous) + 1 or [x["c"].item() for x in parts] != amplitudes
            or not all(map(math.isfinite, amplitudes))):
        raise ValueError("SD-LoRA amplitude mismatch.")
    for old, new in zip(previous, parts[:-1], strict=True):
        for key in ("a", "b"):
            a, b = old[key], new[key]
            if (a.dtype != b.dtype or a.shape != b.shape
                    or not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))):
                raise ValueError("An archived SD-LoRA direction changed.")
    last = parts[-1]
    if last["a"].size(0) != rank or last["b"].size(1) != rank:
        raise ValueError("Unexpected SD-LoRA rank.")
    error = abs(float(gram([last]).sqrt()) - 1)
    if not error < 2e-6:
        raise ValueError("Expected a unit Frobenius norm for each new SD-LoRA direction.")
    return error


def history(matrix, before, after):
    # The zero in both vectors masks the final task, including all of its cross terms.
    u, v = torch.tensor([before + [0], after[:-1] + [0]], dtype=torch.float64)
    a, b = float((u @ matrix @ u).sqrt()), float((v @ matrix @ v).sqrt())
    if not a > 0 or not b > 0:
        raise ValueError("Cosine is undefined for a zero historical update.")
    return {"norm_before": a, "norm_after": b, "ratio": b / a, "cosine": float(u @ matrix @ v) / (a * b)}


def audit(study):
    if study == "ouro-crg":
        summary = _read_json(require_digest(OURO.ARCHIVE, OURO.ARCHIVE_SHA256))
        run = summary["benchmarks"]["crg"]["methods"]["sd-lora"]
        root = Path(run["run_directory"])
        digest = run["artifacts"]["files_sha256"]["training.json"]
    else:
        bench, _, base = STUDIES[study]
        run = _read_json(REPORT / study / "sd-lora.json")["run"]
        root = base / bench / "sd-lora"
        digest = run["artifacts"]["files"][f"{bench}/sd-lora/training.json"]
    log = _read_json(require_digest(root / "training.json", digest))
    size = 8 if study.endswith("trace") else 10
    count = 48 if study.startswith("ouro") else 24
    if (len(log["steps"]) != size or log["done"] != size or run["config"]["method"] != "sd_lora"
            or run["config"]["rank"] != 8):
        raise ValueError(f"Expected a complete rank-8 SD-LoRA run for {study}.")
    previous, records, error = {}, [], 0.0
    for stage in range(1, size + 1):
        row = log["steps"][str(stage)]
        amplitudes = row["sd_lora"]["amplitudes"]
        sha = run["artifacts"]["checkpoints"][str(stage)]["sha256"]
        path = require_digest(root / f"stage-{stage}.pt", sha)
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        parts = {k: p["all"]["branches"] for k, p in ckpt["bank"].items()}
        if (ckpt["done"] != stage or len(parts) != count or (previous and previous.keys() != parts.keys())
                or row["sd_lora"]["amplitude_learning_rate"] != .008):
            raise ValueError(f"Inconsistent SD-LoRA checkpoint at {path}.")
        for name, branches in parts.items():
            error = max(error, check(previous.get(name, []), branches, amplitudes, 8))
        previous = parts
        records.append({"task": run["training"][str(stage)]["task"], "checkpoint_sha256": sha,
                        "amplitudes": amplitudes})
    matrix = sum(gram(branches) for branches in previous.values())
    return {"training_sha256": digest, "stages": records, "projections": count, "max_norm_error": error,
            "old_factors_bitwise_equal": True, "gram": matrix.tolist(),
            "history": history(matrix, records[-2]["amplitudes"], records[-1]["amplitudes"])}


if __name__ == "__main__":
    torch.set_num_threads(2)
    write_json(REPORT / "sd-lora-history.json", {name: audit(name) for name in (*STUDIES, "ouro-crg")})

"""Compare native and norm-matched shared directions at the first task."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from looplora.inflora_study import _paired_readouts
from looplora.reproduce import saved_settings
from looplora.run import (
    Config, dataset_hash, signature_for_evaluation, source_hash, verify_split_hash, write_json,
)


def amplitudes(factors):
    return factors["sigma"] * (0.5 * factors["route_logits"].log_softmax(dim=0)).exp()


def phase_norms(factors, dtype):
    a = factors["a"].to(dtype).double()
    b = (factors["b"] * amplitudes(factors)[:, None, :]).to(dtype).double()
    return ((a @ a.T) * (b.mT @ b)).sum(dim=(-1, -2)).clamp_min(0).sqrt()


def common_directions(factors):
    """Set one common spectral mixture and match the native norm at each loop."""
    weights = amplitudes(factors).double()
    norm = weights.norm(dim=1)
    if not norm.any():
        return factors
    common = weights.mean(dim=0)
    common = common / common.norm()
    log_share = 2 * norm.log()
    return factors | {
        "sigma": (common * norm.norm()).to(factors["sigma"]),
        "route_logits": log_share[:, None].expand_as(factors["route_logits"]).to(factors["route_logits"]),
    }


def norm_matched_checkpoint(checkpoint, dtype):
    errors = dict.fromkeys(("float32", "execution"), 0.)
    updated = {}
    for name, layer in checkpoint["bank"].items():
        part = layer["all"]
        branch, = part["branches"]
        if part["active"] or part.get("routing") != "learned" or not branch["spectral"]:
            raise ValueError("The probe requires a committed per-component spectral branch.")
        factors = branch["factors"]
        matched = common_directions(factors)
        for key, precision in (("float32", torch.float32), ("execution", dtype)):
            before, after = (phase_norms(candidate, precision) for candidate in (factors, matched))
            denominator = before.clamp_min(torch.finfo(torch.float32).tiny)
            error = float(((after - before).abs() / denominator).max())
            errors[key] = max(errors[key], error)
        updated[name] = {"all": part | {"branches": [branch | {"factors": matched}]}}
    if errors["float32"] > 1e-5:
        raise ValueError("The probe failed to match the native FP32 adapter norms.")
    return checkpoint | {"bank": updated}, errors


def probe(config, output):
    config.validate()
    root, manifest = Path(config.run_dir), Path(config.manifest)
    data = json.loads(manifest.read_bytes())
    task = data["orders"][config.order][0]
    for split in ("dev", "test"):
        verify_split_hash(manifest, data, task, split)
    stage = root / "stage-1.pt"
    checkpoint = torch.load(stage, map_location="cpu", weights_only=True, mmap=True)
    if (checkpoint["done"] != 1 or checkpoint["steps"]["1"]["task"] != task
            or checkpoint["config"] != saved_settings(config)
            or checkpoint["evaluation"] != signature_for_evaluation(config, dataset_hash(manifest))):
        raise ValueError(f"Incorrect first-task checkpoint for {config.order}.")
    matched, errors = norm_matched_checkpoint(checkpoint, getattr(torch, config.dtype))
    dev = replace(config, eval_split="dev", eval_cap=256, panel_cap=0, primary_depths=(2, 4),
                  exclude_test_prompt_duplicates=True)
    rows = _paired_readouts(dev, checkpoint, matched, [task])[task]
    tokens = sum(row["tokens"] for row in rows)
    summary = {
        str(depth): {
            label: sum(row["by_depth"][str(depth)][column] for row in rows) / tokens
            for column, label in enumerate(("native_nll", "matched_nll", "forward_kl"))
        }
        for depth in config.depths
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"task": task, "order": config.order, "checkpoint_sha256": dataset_hash(stage),
                        "source_sha256": source_hash(), "sample_count": len(rows), "target_tokens": tokens,
                        "max_relative_norm_error": errors, "summary": summary, "rows": rows})
    print(config.order, task, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_bytes()))
    probe(config, args.output or Path(config.run_dir) / "stage-1-routing-probe.json")


if __name__ == "__main__":
    main()

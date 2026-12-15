"""CPU audit of full BF16 state, unchanged gates, and the final FP32 master."""

import argparse
from pathlib import Path

from safetensors import safe_open
import torch

from .analysis import SEEDS
from .audit import audit_training, require
from .common import (DEPTHS, GATES, PARAMS, TASKS, log, run_dir, sha, verify_model, weights, write)


def inspect(root, seed, d, stage, base, master=None):
    path = weights(root, seed, d, stage)
    with safe_open(path, framework="pt", device="cpu") as current:
        require(base.keys() == current.keys() and len(current.keys()) == 269,
                f"Unexpected tensor list at {path}")
        if master is not None:
            require(set(master.keys()) == set(base.keys()) - set(GATES), "Incomplete master")
        total = 0
        changed = []
        master_changed = 0
        for key in current.keys():
            v = current.get_tensor(key)
            ref = base.get_tensor(key)
            require(v.shape == ref.shape and v.dtype == ref.dtype == torch.bfloat16,
                    f"Weight shape or precision changed at {path}/{key}")
            total += v.numel()
            if not torch.equal(ref, v):
                changed.append(key)
            if master is not None and key not in GATES:
                original = master.get_tensor(key)
                master_changed += not torch.equal(original, ref.float())
                require(original.dtype == torch.float32 and torch.equal(original.bfloat16(), v),
                        f"Master mismatch at {path}/{key}")
        require(total == PARAMS and not set(GATES).intersection(changed),
                f"Parameter count or gate mismatch at {path}")
        return dict(stage=stage, tensors=len(current.keys()), params=total,
                    changed_from_base=len(changed),
                    unchanged_active=sorted(set(current.keys()) - set(changed) - set(GATES)),
                    gates_identical=True, master_checked=master is not None,
                    master_changed=master_changed if master is not None else None)


def verify(root, seed, resume_dir, *, depths=DEPTHS, name="checkpoints.json"):
    verify_model()
    schedules, result = {}, {}
    with safe_open(weights(root, seed, 2, 0), framework="pt", device="cpu") as base:
        for d in depths:
            hashes, training, _ = audit_training(root, seed, d, schedules, with_weights=True)
            last = len(TASKS)
            points = [inspect(root, seed, d, i, base) for i in range(1, last)]
            master_path = run_dir(resume_dir, seed, d)/f"master-{last}.safetensors"
            require(sha(master_path) == training[-1]["master_sha256"], "Changed master weights")
            with safe_open(master_path, framework="pt", device="cpu") as master:
                points.append(inspect(root, seed, d, last, base, master))
            for p in points:
                p["sha256"] = hashes[p["stage"]]
            result[d] = points
            log("checked_weights", seed=seed, depth=d, checkpoints=len(points),
                min_changed=min(x["changed_from_base"] for x in points))
    write(root/f"seed{seed}"/name, dict(seed=seed, depths=result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=SEEDS)
    cli.add_argument("--resume-dir", type=Path, required=True)
    args = cli.parse_args()
    verify(args.root, args.seed, args.resume_dir)

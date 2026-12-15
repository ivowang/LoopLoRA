"""Train a single TRACE trajectory or resume it at the last committed task."""

import argparse
from pathlib import Path
import shutil

from safetensors import safe_open

from ..analysis import SEEDS
from ..audit import require
from ..checkpoints import inspect
from ..common import (PARAMS, lock, log, read, run_dir, sha, stage_file, stage_hash,
                      verify_model, weights, write)
from ..model import FullSFT, save_state
from ..storage import operate
from .trace_audit import verify_step_log
from .trace_data import DEPTHS, ORDER, verify_data
from .trace_io import identity, runtime
from .trace_pilot import selection
from .trace_protocol import TRAIN_FILES, check_inspection, checked_prefix, recipe
from .trace_runtime import train_stage


def resume_state(root, seed, d, directory, records):
    for r in records:
        stage = r["stage"]
        path = weights(root, seed, d, stage)
        if path.exists():
            require(sha(path) == r["sha256"], f"Damaged stage {stage}")
        else:
            operate(root, seed, d, stage, "verify")
    model = FullSFT(d)
    if records:
        path = directory/f"master-{len(records)}.safetensors"
        require(sha(path) == records[-1]["master_sha256"], "Missing or incorrect FP32 restart state")
        model.restore(path)
        model.check()
    return model


def commit(root, seed, directory, model, result):
    k, d = result["stage"], model.depth
    folder = run_dir(root, seed, d)
    master_file = directory/f"master-{k}.safetensors"
    path = weights(root, seed, d, k)
    require(shutil.disk_usage(directory).free > 4*PARAMS + 2**30, "Insufficient master space")
    master_hash = save_state(model.master, master_file)
    require(shutil.disk_usage(folder).free > 2*PARAMS + 2**30, "Insufficient stage space")
    result.update(config_sha256=sha(folder/"config.json"), parent_sha256=stage_hash(folder, k-1),
                  master_sha256=master_hash, sha256=save_state(model.model.state_dict(), path))
    # Compare the bytes actually saved on disk to the base and the continuing FP32 state.
    with safe_open(weights(root, seed, d, 0), framework="pt", device="cpu") as base, \
            safe_open(master_file, framework="pt", device="cpu") as fp32:
        result["inspection"] = inspect(root, seed, d, k, base, fp32)
    check_inspection(result)
    write(stage_file(folder, k), result)
    if k > 1:
        (directory/f"master-{k-1}.safetensors").unlink(missing_ok=True)
    log("train_committed", stage=k, task=result["task"], seed=seed, depth=d,
        sha256=result["sha256"], seconds=result["seconds"])


def run(root, seed, d, resume_dir):
    verify_model()
    verify_data(root)
    choice = read(root/"selection.json")
    env = runtime(*TRAIN_FILES)
    require(selection(root) == choice and identity(env) == choice["identity"],
            "TRACE selection or execution environment changed")
    folder = run_dir(root, seed, d)
    directory = run_dir(resume_dir, seed, d)
    directory.mkdir(parents=True, exist_ok=True)
    with lock(folder/".train.lock"), lock(directory/".master.lock"):
        config_path = folder/"config.json"
        if not config_path.exists():
            write(config_path, recipe(root, seed, d) | {"environment": env})
        records, _ = checked_prefix(root, seed, d)
        if len(records) == len(ORDER):
            log("already_complete", seed=seed, depth=d)
            return
        binding = directory/".trace-config.json"
        if not binding.exists():
            require(not any(directory.glob("master-*.safetensors")), "Resume folder already in use")
            write(binding, dict(config_sha256=sha(config_path)))
        require(read(binding)["config_sha256"] == sha(config_path), "Resume folder belongs to another run")
        model = resume_state(root, seed, d, directory, records)
        evidence = read(root/"trace-inputs.json")
        for k in range(len(records)+1, len(ORDER)+1):
            result = train_stage(model, root, seed, k, choice["lr"])
            verify_step_log(result, evidence, seed, k, d, choice["lr"], pilot=False)
            commit(root, seed, directory, model, result)
        checked_prefix(root, seed, d, complete=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--depth", type=int, choices=DEPTHS, required=True)
    parser.add_argument("--resume-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.seed, args.depth, args.resume_dir)

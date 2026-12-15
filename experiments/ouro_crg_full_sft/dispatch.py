"""Run independent preflight trajectories or formal streams on a bounded local pool."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from .common import DEPTHS, RATES, SEED, log, pilot_dir, read, stage_file, run_dir

PACKAGE = "experiments.ouro_crg_full_sft"


def run_worker(root, gpu, name, module, args):
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                            TRITON_CACHE_DIR=str(root / "cache" / f"triton-{gpu}"),
                            HF_MODULES_CACHE=str(root / "cache" / f"modules-{gpu}"))
    command = [sys.executable, "-m", PACKAGE + "." + module, str(root), *map(str, args)]
    log("launch", gpu=gpu, name=name)
    path = logs / f"{name}.log"
    with path.open("a") as output:
        code = subprocess.call(command, env=env, stdout=output, stderr=subprocess.STDOUT)
    log("exit", gpu=gpu, name=name, code=code)
    return code


def run_queue(gpus, jobs):
    from queue import Empty, Queue
    queue = Queue()
    for job in jobs:
        queue.put(job)

    def consume(gpu):
        failed = []
        while True:
            try:
                job = queue.get_nowait()
            except Empty:
                return failed
            if run_worker(job[0], gpu, *job[1:]):
                failed.append(job[1])

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        failures = [x for group in pool.map(consume, gpus) for x in group]
    if failures:
        raise RuntimeError(f"Failed jobs, inspect corresponding logs and resume: {failures}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("check", "pilot", "formal"))
    cli.add_argument("--gpus", nargs="+", type=int, default=[4, 5, 6, 7])
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--resume-dir", type=Path)
    args = cli.parse_args()
    root, seed = args.root.resolve(), args.seed
    if len(set(args.gpus)) != len(args.gpus) or set(args.gpus) - {4, 5, 6, 7}:
        cli.error("Assign distinct physical GPU indices from 4–7")
    if args.action == "check":
        jobs = [(root, f"check-d{d}", "check", [d]) for d in reversed(DEPTHS)]
    elif args.action == "pilot":
        if seed != SEED:
            cli.error("Pilot seed is fixed at 11")
        for d in DEPTHS:
            if not read(root / "preflight" / f"d{d}.json")["restore_identical"]:
                raise ValueError("Check the three readout and restore receipts first")
        jobs = [(root, f"pilot-d{d}-lr{lr:.0e}", "train", ["pilot", d, lr])
                for d in reversed(DEPTHS) for lr in RATES
                if not (pilot_dir(root, d, lr) / "pilot.json").exists()]
    else:
        if not args.resume_dir:
            cli.error("--resume-dir is required to store the latest full-precision state")
        jobs = [(root, f"seed{seed}-d{d}", "train", ["formal", d, "--seed", seed,
                 "--resume-dir", args.resume_dir.resolve()]) for d in reversed(DEPTHS)
                if not stage_file(run_dir(root, seed, d), 10).exists()]
    run_queue(args.gpus, jobs)


if __name__ == "__main__":
    main()

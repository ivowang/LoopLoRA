"""Prepare and run the paired two-order TRACE experiment on up to four idle GPUs."""

import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

from looplora.baseline_runner import Job, worker_env
from looplora.deferred import _Run, _read_json, finalize
from looplora.reproduce import (
    checkpoint_directory, read_bundle, saved_settings, verify_data, verify_model, write_if_unset,
)
from looplora.run import Config, configuration_recipe


EXPERIMENTS = Path(__file__).resolve().parents[1]
ORDERS = ("order1", "order2")
METHODS = ("inflora", "inflora_residual")
DEPTHS = (2, 4)


def run_dir(output, order, method):
    return output / order / method


def prepare(output, manifest, cache_dir, checkpoint_roots):
    output.mkdir(parents=True, exist_ok=True)
    frozen_reference = output / "frozen-reference.json"
    for order, checkpoint_root in zip(ORDERS, checkpoint_roots, strict=True):
        bundle = EXPERIMENTS / f"trace-{order}-seed11"
        index, runs = read_bundle(bundle)
        verify_data(manifest, index)
        verify_model(cache_dir, index, runs)
        original, archived = runs["inflora"]
        entry = index["methods"]["inflora"]
        directory = checkpoint_directory(checkpoint_root, entry)
        common = {"cache_dir": str(cache_dir), "manifest": str(manifest), "eval_backend": "vllm",
                  "frozen_reference": str(frozen_reference)}

        root = run_dir(output, order, "inflora")
        root.mkdir(parents=True, exist_ok=True)
        replay = replace(original, run_dir=str(root), **common)
        replay.validate()
        write_if_unset(root / "config.json", configuration_recipe(replay))
        write_if_unset(root / "replay.json", {"directory": str(directory),
                       "config": archived["meta"]["config"], "stages": entry["stages"]})
        meta = {key: value for key, value in archived["meta"].items() if key != "evaluator"}
        meta.update(config=saved_settings(replay), replay_of=entry["results_sha256"])
        write_if_unset(root / "training.json", {"meta": meta, "done": len(meta["order"]),
                                               "scores": {}, "steps": archived["steps"]})

        root = run_dir(output, order, "inflora_residual")
        root.mkdir(parents=True, exist_ok=True)
        residual = replace(original, run_dir=str(root), method="inflora_residual",
                           residual_learning_rate=.0025, **common)
        residual.validate()
        write_if_unset(root / "config.json", configuration_recipe(residual))


def merge_frozen(output):
    path = run_dir(output, "order1", "inflora") / "config.json"
    run = _Run(Config(**_read_json(path)))
    meta = {"evaluation": run.protocol, "evaluator": run.evaluator}
    scores = {}
    for depth in DEPTHS:
        shard = output / f"frozen-depth-{depth}.json"
        payload = _read_json(shard)
        if payload["meta"] != meta or set(payload["scores"]["0"]) != {str(depth)}:
            raise ValueError(f"Incompatible vLLM frozen depth shard in {shard}.")
        entries = payload["scores"]["0"][str(depth)]
        run.validate_scores(entries, 0, depth, shard, complete=True)
        scores[str(depth)] = entries
    write_if_unset(output / "frozen-reference.json", {"meta": meta, "scores": {"0": scores}})


def jobs(output):
    deferred = (sys.executable, "-m", "looplora.deferred")
    reference = output / "frozen-reference.json"
    baseline_path = run_dir(output, "order1", "inflora") / "config.json"
    pending = []
    for depth in DEPTHS:
        shard = output / f"frozen-depth-{depth}.json"
        if not shard.is_file():
            cmd = deferred + ("frozen", "--config", str(baseline_path), "--depth", str(depth), "--output", str(shard))
            pending.append(Job(f"frozen depth {depth}", cmd, output / f"frozen-depth-{depth}.log"))
    for order in ORDERS:
        root = run_dir(output, order, "inflora_residual")
        if not (root / "training.json").is_file():
            cmd = (sys.executable, "-m", "looplora.run", "--config", str(root / "config.json"))
            pending.append(Job(f"{order} residual training", cmd, root / "train.log", reference))
    for method in METHODS:
        stages = ((1, 8),) if method == "inflora" else ((1, 4), (5, 8))
        for depth in reversed(DEPTHS):
            for first, last in stages:
                for order in ORDERS:
                    root = run_dir(output, order, method)
                    cmd = deferred + ("evaluate", "--config", str(root / "config.json"), "--depth", str(depth),
                                      "--first-stage", str(first), "--last-stage", str(last))
                    ready = root / ("training.json" if method == "inflora" else f"stage-{last}.pt")
                    pending.append(Job(f"{order} {method} stages {first}-{last} depth {depth}", cmd,
                                       root / f"evaluate-{first}-{last}-depth-{depth}.log", ready))
    return pending


def idle_gpus():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    for line in output.splitlines():
        index, memory, utilization = map(int, line.split(","))
        if memory < 256 and utilization == 0:
            yield index


def is_training(job):
    return job.command[1:3] == ("-m", "looplora.run")


def training_is_locked(job):
    lock_path = job.log.parent / "worker.lock"
    if not lock_path.is_file():
        return False
    with lock_path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def execute(output, limit):
    pending, active, failures = jobs(output), {}, []
    frozen_shards = [output / f"frozen-depth-{depth}.json" for depth in DEPTHS]
    frozen = False
    try:
        while active or pending:
            for gpu, (job, process) in list(active.items()):
                code = process.poll()
                if code is not None:
                    del active[gpu]
                    print(f"GPU {gpu} exited {code} {job.name}", flush=True)
                    if code:
                        failures.append(f"{job.name} ({job.log})")
            if not frozen and all(path.is_file() for path in frozen_shards):
                merge_frozen(output)
                frozen = True

            # Live trainers can outlast a restarted supervisor. Count their GPU
            # reservations and let their existing checkpoint writers finish.
            pending = [job for job in pending
                       if not (is_training(job) and (job.log.parent / "training.json").is_file())]
            existing_trainers = {job for job in pending if is_training(job) and training_is_locked(job)}
            for gpu in idle_gpus():
                if len(active) + len(existing_trainers) >= limit:
                    break
                if gpu in active:
                    continue
                job = next((job for job in pending if job not in existing_trainers
                            and (job.ready is None or job.ready.is_file())), None)
                if job is None:
                    break
                pending.remove(job)
                with job.log.open("a", encoding="utf-8") as log:
                    print(f"{time.strftime('%FT%T%z')} GPU {gpu} {job.name}", file=log, flush=True)
                    process = subprocess.Popen(job.command, env=worker_env(gpu), stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                active[gpu] = job, process
                print(f"GPU {gpu} started {job.name} pid={process.pid}", flush=True)

            if not active and pending and all(job.ready is not None and not job.ready.is_file() for job in pending):
                missing = ", ".join(str(path) for path in sorted({job.ready for job in pending}))
                raise RuntimeError(f"Required inputs are missing: {missing}. Failed jobs: {failures}.")
            if active or pending:
                time.sleep(5)
    finally:
        for _, process in active.values():
            process.terminate()
        for _, process in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if failures:
        raise RuntimeError("Failed jobs: " + ", ".join(failures))
    for method in METHODS:
        for order in ORDERS:
            root = run_dir(output, order, method)
            finalize(Config(**_read_json(root / "config.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--checkpoint-roots", type=Path, nargs=2)
    parser.add_argument("--gpu-limit", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        if not (args.manifest and args.cache_dir and args.checkpoint_roots):
            parser.error("prepare requires the manifest, model cache, and two checkpoint roots.")
        prepare(output, args.manifest.resolve(strict=True), args.cache_dir.resolve(strict=True),
                [path.resolve(strict=True) for path in args.checkpoint_roots])
    else:
        def stop(_signal, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        with (output / "runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(output, args.gpu_limit)


if __name__ == "__main__":
    main()

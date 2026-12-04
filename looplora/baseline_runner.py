"""Train continual baselines and evaluate ready checkpoints on the same GPUs."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


@dataclass(frozen=True)
class Job:
    name: str
    command: tuple[str, ...]
    log: Path
    ready: Path | None = None


def worker_env(gpu):
    env = os.environ | {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    }
    env.setdefault("OMP_NUM_THREADS", "2")
    return env


def schedule(gpus, trainers, evaluations, *, poll_seconds=3):
    trainers = list(trainers)
    if len(trainers) > len(gpus):
        raise ValueError("Each training job needs a GPU.")
    pending = list(evaluations)
    active = {}

    def start(gpu, job):
        job.log.parent.mkdir(parents=True, exist_ok=True)
        with job.log.open("a", encoding="utf-8") as log:
            log.write(f"\n{time.strftime('%FT%T%z')} GPU {gpu} started {job.name}\n")
            log.flush()
            process = subprocess.Popen(job.command, env=worker_env(gpu), stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            active[gpu] = job, process
        print(f"GPU {gpu} started {job.name} (PID {process.pid}).", flush=True)

    try:
        for gpu, job in zip(gpus, trainers):
            start(gpu, job)
        while active or pending:
            for gpu, (job, process) in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                del active[gpu]
                if status:
                    raise RuntimeError(f"{job.name} failed with exit {status}. See {job.log}.")
                print(f"GPU {gpu} finished {job.name}.", flush=True)

            for gpu in gpus:
                if gpu in active:
                    continue
                job = next((job for job in pending if job.ready.is_file()), None)
                if job is not None:
                    pending.remove(job)
                    start(gpu, job)

            if not active and pending:
                missing = ", ".join(str(path) for path in sorted({job.ready for job in pending}))
                raise RuntimeError(f"Training finished without the required checkpoints: {missing}.")
            if active:
                time.sleep(poll_seconds)
    finally:
        for _, process in active.values():
            process.terminate()
        for _, process in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def reference_durations():
    reference = Path(__file__).resolve().parents[1] / "experiments" / "trace-order1-seed11" / "reference"
    estimates = {}
    for name in ("looplora", "sd-lora"):
        path = reference / name / "results.json"
        if not path.is_file():
            continue
        scores = json.loads(path.read_text(encoding="utf-8"))["scores"]
        for stage, depths in scores.items():
            for depth, tasks in depths.items():
                key = int(stage), int(depth), frozenset(tasks)
                seconds = sum(point.get("seconds", 0.) for point in tasks.values())
                estimates[key] = max(estimates.get(key, 0.), seconds)
    return estimates


def experiment_jobs(config_paths):
    from looplora.run import Config, eval_plan, source_hash

    trainers, evaluations, finalizers = [], [], []
    roots = set()
    estimates = reference_durations()
    fingerprint = source_hash()
    for path in config_paths:
        path = path.resolve(strict=True)
        config = Config(**json.loads(path.read_text(encoding="utf-8")))
        config.validate()
        if not config.deferred_evaluation or config.device not in {"cuda", "cuda:0"}:
            raise ValueError(f"Use deferred_evaluation with a single CUDA device in {path}.")
        root = Path(config.run_dir).resolve()
        if root in roots:
            raise ValueError("Every configuration needs a distinct run directory.")
        roots.add(root)
        started = root / "started.json"
        if started.is_file() and json.loads(started.read_text(encoding="utf-8")).get("source_sha256") != fingerprint:
            raise ValueError(f"Resume {root} with its original source revision.")

        manifest = json.loads(Path(config.manifest).read_text(encoding="utf-8"))
        order = manifest["orders"][config.order]
        if config.stage_limit:
            if config.stage_limit > len(order):
                raise ValueError(f"Stage limit exceeds the task order in {path}.")
            order = order[:config.stage_limit]
        if not order:
            raise ValueError(f"The task order in {path} must be nonempty.")

        training = (sys.executable, "-m", "looplora.run", "--config", str(path))
        deferred = (sys.executable, "-m", "looplora.deferred")
        trainers.append(Job(f"{root.name} training", training, root / "train.log"))
        finalizers.append(Job(f"{root.name} finalization", deferred + ("finalize", "--config", str(path)),
                              root / "finalize.log"))
        for stage in range(1, len(order) + 1):
            for depth, tasks in eval_plan(config, order, stage).items():
                command = deferred + ("evaluate", "--config", str(path), "--depth", str(depth),
                                      "--first-stage", str(stage), "--last-stage", str(stage))
                job = Job(f"{root.name} stage {stage} depth {depth}", command,
                          root / f"evaluate-stage-{stage}-depth-{depth}.log", root / f"stage-{stage}.pt")
                seconds = estimates.get((stage, depth, frozenset(tasks)), depth * len(tasks))
                evaluations.append((seconds, job))
    evaluations.sort(key=lambda pair: pair[0], reverse=True)
    return trainers, [job for _, job in evaluations], finalizers


def check_free(gpus):
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                     "--format=csv,noheader,nounits"], text=True)
    used = dict(tuple(map(int, line.split(","))) for line in query.splitlines())
    unavailable = [gpu for gpu in gpus if gpu not in used or used[gpu] >= 256]
    if unavailable:
        raise ValueError(f"Requested GPUs are absent or already in use: {unavailable}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, nargs="+", action="extend", required=True, metavar="JSON",
                        help="One or two formal run configurations.")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3], metavar="INDEX")
    args = parser.parse_args()
    gpus = args.gpus
    if len(args.config) > 2:
        parser.error("Choose one or two JSON configuration files.")
    if len(gpus) < len(args.config) or len(gpus) != len(set(gpus)) or not set(gpus).issubset({0, 1, 2, 3}):
        parser.error("Choose distinct physical GPU indices from 0, 1, 2, 3, with a GPU for every configuration.")

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        trainers, evaluations, finalizers = experiment_jobs(args.config)
        check_free(gpus)
        schedule(gpus, trainers, evaluations)
        for job in finalizers:
            with job.log.open("a", encoding="utf-8") as log:
                status = subprocess.run(job.command, env=worker_env(None), stdout=log,
                                        stderr=subprocess.STDOUT).returncode
            if status:
                raise RuntimeError(f"{job.name} failed with exit {status}. See {job.log}.")
            print(f"Finished {job.name}.", flush=True)
    except KeyboardInterrupt:
        return 130
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

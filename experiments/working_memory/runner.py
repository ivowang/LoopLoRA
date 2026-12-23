"""Run bounded jobs on one of the four local cards. Each job has an atomic completion file."""

import argparse
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import subprocess
import time

from .protocol import ARMS, BENCHES, MODELS, ROOT, read

DATA = Path("/data0/ziyi/looplora")
REPO = Path(__file__).resolve().parents[2]
GPU_LOCKS = Path.home() / ".cache/looplora/gpu-leases"
MODULE = "experiments.working_memory.runner"
GPU_IDS = (0, 1, 2, 3)
# Long training and evaluation first. Allow independent groups of rows on separate GPUs.
COST = {("inkling", "trace"): (420, 13), ("inkling", "crg"): (170, 6),
        ("ouro", "trace"): (115, 8), ("ouro", "crg"): (54, 2)}


@dataclass(frozen=True)
class Job:
    kind: str
    model: str
    bench: str
    arm: str = "wm"
    stages: tuple = ()

    @property
    def tag(self):
        suffix = f"-{self.stages[0]}-{self.stages[-1]}" if self.stages else ""
        return f"{self.model}-{self.bench}-{self.arm}-{self.kind}{suffix}"


def candidates(root, dev, running):
    jobs = []
    for (model, bench), (train_time, row_time) in COST.items():
        base = root / model / bench
        if not (base / "features/receipt.json").is_file():
            jobs.append((2000 + train_time, Job("keys", model, bench)))
            continue
        size = 2 if dev else (8 if bench == "trace" else 10)
        for arm in reversed(ARMS):
            folder = base / arm
            if not (folder / "training.json").is_file():
                jobs.append((train_time + 1, Job("train", model, bench, arm)))
                if dev:
                    continue
            missing = [i for i in range(1, size + 1)
                       if (folder / f"stage-{i}.json").is_file()
                       and not (folder / "evaluation" / f"stage-{i}.json").is_file()]
            # Fixed, disjoint groups keep the end of the queue parallel. Do not reserve future stages.
            width = 2 if dev else (2 if bench == "trace" else 5)
            for first in range(1, size + 1, width):
                group = tuple(i for i in missing if first <= i < first + width)
                if not group:
                    continue
                if any((j.model, j.bench, j.arm) == (model, bench, arm)
                       and set(j.stages).intersection(group) for j in running):
                    continue
                if len(group) < width and not (folder / "training.json").is_file():
                    continue
                jobs.append((row_time * len(group), Job("evaluate", model, bench, arm, group)))
    return [j for _, j in sorted(jobs, key=lambda pair: -pair[0]) if j not in running]


def worker(job, uuid, dev):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
                        "LOOPLORA_INKLING_SNAPSHOT": str(DATA / "models/inkling-2-mini-base"),
                        "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_LOGGING_LEVEL": "WARNING"}
    if job.model == "inkling":
        runtime = DATA / "envs/inkling-mini-vllm035"
        env.update(PYTHONPATH=str(REPO), CUDA_HOME=str(runtime / "lib/python3.11/site-packages/nvidia/cu13"),
                   FLASHINFER_WORKSPACE_BASE=str(DATA / "envs/inkling-flashinfer-cache"), USE_HUB_KERNELS="NO",
                   VLLM_CACHE_ROOT=str(DATA / "envs/inkling-vllm-cache"),
                   TRITON_CACHE_DIR=str(DATA / "envs/inkling-triton-cache"), OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    else:
        runtime = Path("/root/miniconda3/envs/sea")
        env.update(PYTHONPATH=f"{REPO}:/root/.cache/looplora/vendor:{DATA}/crg-deps",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        for key in ("CUDA_HOME", "FLASHINFER_WORKSPACE_BASE", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR"):
            env.pop(key, None)
    env["PATH"] = str(runtime / "bin") + ":" + env["PATH"]
    args = [str(runtime / "bin/python"), "-m", MODULE, job.kind, job.model, job.bench, job.arm]
    args += [str(stage) for stage in job.stages]
    return args + (["--dev"] if dev else []), env


def visible_ordinal(listing, uuid, leased):
    devices = sorted((bus, int(index), identity) for line in listing.splitlines()
                     for index, identity, bus in [line.split(", ")])
    for ordinal, (_, index, identity) in enumerate(devices):
        if (index, identity) == (leased, uuid) and leased in GPU_IDS:
            return str(ordinal)
    raise ValueError("Physical GPU does not match the lease.")


def inventory():
    listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
                                       "--format=csv,noheader,nounits"], text=True)
    return {int(index): uuid for line in listing.splitlines()
            for index, uuid, used in [line.split(", ")] if int(index) in GPU_IDS and int(used) < 512}


def log(*parts):
    print(time.strftime("%FT%T%z"), *parts, flush=True)


def complete(root, dev):
    if candidates(root, dev, []):
        return False
    for model in MODELS:
        for bench in BENCHES:
            for arm in ARMS:
                directory = root / model / bench / arm
                n = 2 if dev else (8 if bench == "trace" else 10)
                if not all((directory / "evaluation" / f"stage-{i}.json").exists() for i in range(1, n + 1)):
                    return False
                if dev and not read(directory / "canary.json").get("changed"):
                    return False
    from .audit import verify_all
    verify_all(dev)
    return True


def schedule(dev):
    root = ROOT / "preflight" if dev else ROOT
    if not dev and not complete(ROOT / "preflight", True):
        raise RuntimeError("Missing two-stage development checks.")
    GPU_LOCKS.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    live, failed = {}, set()
    while True:
        for gpu, (job, process, lease) in list(live.items()):
            if process.poll() is not None:
                log("finish", gpu, job.tag, process.returncode)
                del live[gpu]
                lease.close()
                if process.returncode:
                    failed.add(job)
        running = [job for job, _, _ in live.values()]
        ready = [job for job in candidates(root, dev, running) if job not in failed]
        if not ready and not live:
            if failed or not complete(root, dev):
                raise RuntimeError(f"Check failed or incomplete jobs: {failed}")
            log("complete", root)
            return
        if ready and len(live) < 4:
            for gpu, uuid in inventory().items():
                if not ready or gpu in live:
                    continue
                lease = (GPU_LOCKS / f"{gpu}.lock").open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                job = ready.pop(0)
                args, env = worker(job, uuid, dev)
                env["LOOPLORA_JOB_LEASE"] = str(lease.fileno())
                with (root / "logs" / f"{job.tag}.log").open("a") as stream:
                    print(time.strftime("%FT%T%z"), gpu, job.tag, file=stream, flush=True)
                    process = subprocess.Popen(args, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                               pass_fds=(lease.fileno(), lock.fileno()))
                live[gpu] = job, process, lease
                log("start", gpu, job.tag, process.pid)
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("queue", "keys", "train", "evaluate"))
    parser.add_argument("model", nargs="?", choices=MODELS)
    parser.add_argument("bench", nargs="?", choices=BENCHES)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("stages", type=int, nargs="*")
    parser.add_argument("--dev", action="store_true")
    opt = parser.parse_args()
    if opt.kind != "queue":
        fd = int(os.environ.get("LOOPLORA_JOB_LEASE", "-1"))
        if fd < 0 or Path(f"/proc/self/fd/{fd}").resolve() not in [GPU_LOCKS / f"{i}.lock" for i in GPU_IDS]:
            parser.error("Run the queue to acquire a GPU lease and validate preflight.")
        # vLLM 0.18 parses the visible list as integers. Resolve the UUID before initializing CUDA.
        listing = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
                                           "--format=csv,noheader"], text=True)
        leased = int(Path(f"/proc/self/fd/{fd}").resolve().stem)
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_ordinal(listing, os.environ["CUDA_VISIBLE_DEVICES"], leased)
    if opt.kind == "queue":
        schedule(opt.dev)
    elif opt.kind == "keys":
        from .features import prepare
        prepare(opt.model, opt.bench, opt.dev)
    elif opt.kind == "train":
        from .train import train
        train(opt.model, opt.bench, opt.arm, opt.dev)
    else:
        from .evaluate import evaluate
        evaluate(opt.model, opt.bench, opt.arm, opt.dev, opt.stages)


if __name__ == "__main__":
    main()


"""Run one native-CE Inkling study with the verified single-GPU worker for fresh trajectories."""

import argparse
from pathlib import Path
import signal
from unittest.mock import patch

import torch

from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash
from . import inkling, inkling_crg, packed_training, relative_runtime
from .storage_preflight import BASE, ROOTS


def check_cache(cache):
    storage = packed_training.storage
    index = _read_json(cache / "weights.json")
    rest = torch.load(cache / "rest.pt", mmap=True, map_location="cpu", weights_only=True)
    storage.check_cache(index, storage.identity(BASE.MODEL_SNAPSHOT), rest, set(rest) | storage.PACKED)


def verify_complete(job, proof):
    record = _read_json(job.config.with_name("frozen-storage.json"))
    verify_metadata(record, proof, dataset_hash(job.config), {p.name for p in job.outputs})
    for path in job.outputs:
        require_digest(path, record["outputs"][path.name])


def verify_metadata(record, proof, config_sha, outputs):
    relative_runtime.verify_binding(record, proof)
    weights = record.get("weights", {})
    if (record.get("status") != "complete" or record.get("gpu") not in BASE.PHYSICAL_GPUS
            or record.get("preflight_sha256") != proof
            or record.get("worker_sha256") != dataset_hash(Path(packed_training.__file__))
            or record.get("config_sha256") != config_sha
            or weights.get("state_sha256") != packed_training.storage.STATE_SHA256
            or weights.get("checked") != 693 or weights.get("expanded") != 40
            or set(record.get("outputs", {})) != outputs):
        raise ValueError("Incomplete or changed one-GPU record.")


def verify_trajectories(jobs, single, proof):
    for job in jobs:
        if job.name.endswith(" training") and not job.complete():
            raise ValueError(f"Missing training outputs for {job.name}.")
    for job in single:
        verify_complete(job, proof)


def two_card_inventory(jobs, single):
    single_paths = {job.config for job in single}
    return {job.name: {path.name: dataset_hash(path) for path in (job.config, *job.outputs)}
            for job in jobs if job.name.endswith(" training") and job.config not in single_paths}


def plan(bench, jobs, cache, work, proof, priority):
    """Keep the two-card trajectories that already finished. Never cross runtimes on restart."""
    root = ROOTS[bench]
    original = [job for job in BASE.planned_jobs(root) if job.name.startswith(bench + " ")]
    if (len(jobs) != len(original) or set(jobs) != set(original) or len(set(priority)) != len(priority)
            or set(priority) - set(BASE.ARMS)):
        raise ValueError("Expected one complete study and a distinct list of training priorities.")
    ready = [job for job in jobs if not job.name.endswith(" training")]
    training, single = {}, []
    for job in jobs:
        if not job.name.endswith(" training"):
            continue
        directory = job.config.parent
        arm = directory.name
        if BASE.locked_gpus(job.lease):
            raise ValueError(f"Wait for the active trainer to finish before switching queues for {job.name}.")
        if job.complete():
            if (directory / "frozen-storage.json").exists():
                verify_complete(job, proof)
                single.append(job)
            # The scheduler rechecks every output on each poll. A missing file must
            # never turn a finished trajectory into a new two-card training job.
            continue
        markers = ("started.json", "progress.json", "training.json", "results.json", "frozen-storage.json", "replay.json")
        if any((directory / name).exists() for name in markers) or any(directory.glob("*.pt")):
            raise ValueError(f"Review the interrupted trajectory for {job.name} before scheduling.")
        job = packed_training.make_job(bench, arm, cache, work)
        single.append(job)
        training[arm] = job
    lead = [training.pop(arm) for arm in priority if arm in training]
    return [*lead, *ready, *training.values()], single


def execute(bench, cache, work, priority, gpus, check=False):
    root = ROOTS[bench]
    receipt_path = work / "receipt.json"
    proof = dataset_hash(receipt_path)
    receipt = _read_json(receipt_path)
    packed_training.admit(receipt, bench, "lora", work)
    relative_runtime.verify_control(receipt, proof)
    check_cache(cache)
    for arm in BASE.ARMS:
        packed_training.configuration(bench, arm)
    original_schedule = BASE.schedule

    def schedule(directory, jobs, receipt, devices):
        if directory != root or devices != gpus:
            raise ValueError("The native Inkling scheduler changed the experiment directory or GPU pool.")
        assigned, single = plan(bench, jobs, cache, work, proof, priority)
        require_digest(receipt_path, proof)
        legacy = root / "two-card-trajectories.json"
        known = two_card_inventory(jobs, single)
        if legacy.exists() or not check:
            write_if_unset(legacy, known)
        pending = [job.name for job in assigned if job in single and not job.complete()]
        print(f"One-GPU queue for {bench}, {len(assigned)} jobs. Pending training {pending}", flush=True)
        if check:
            return
        original_schedule(root, assigned, receipt, gpus)
        require_digest(receipt_path, proof)
        verify_trajectories(jobs, single, proof)
        if _read_json(legacy) != known or two_card_inventory(jobs, single) != known:
            raise ValueError("The original two-card trajectories changed during scheduling.")

    if check:
        jobs = [j for j in BASE.planned_jobs(root) if j.name.startswith(bench + " ")]
        schedule(root, jobs, None, gpus)
        return
    # Both sealed entry points share this scheduler and own their normal finalization and audits.
    with patch.object(BASE, "schedule", schedule):
        if bench == "trace":
            inkling.execute(root, gpus)
            inkling.build_report(root, root / "report")
        else:
            inkling_crg.run(root, gpus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, choices=ROOTS)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--priority", choices=BASE.ARMS, nargs="+", default=[])
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(4), default=list(range(4)))
    parser.add_argument("--check", action="store_true", help="Validate the plan without launching any jobs.")
    args = parser.parse_args()
    gpus = set(args.gpus)
    BASE.check_gpus(gpus)
    inputs = args.bench, args.cache.resolve(), args.work.resolve(), args.priority, gpus
    if args.check:
        return execute(*inputs, check=True)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with BASE.SCHEDULER.supervisor(ROOTS[args.bench]):
            execute(*inputs)
    except KeyboardInterrupt:
        parser.exit(130, "Inkling queue interrupted. Check training receipts before relaunching.\n")


if __name__ == "__main__":
    main()

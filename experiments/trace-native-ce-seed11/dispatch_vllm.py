"""Dispatch one proven ready vLLM range using the formal scheduler leases."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from looplora.deferred import _read_json
from looplora.reproduce import require_digest
from looplora.run import Config, dataset_hash, write_json

from .vllm_stage_reuse import ArchivedRun


REPO = Path(__file__).resolve().parents[2]


def ready_stages(evaluations, first, maximum):
    jobs = []
    for stage in range(first, first + maximum):
        job = evaluations.get(stage)
        if job is None or job.missing_inputs() or job.complete():
            break
        jobs.append(job)
    return jobs


def study_for(config, benchmark):
    if config.model == "ouro" and benchmark == "trace":
        study = import_module(f"{__package__}.ouro")
        return study, study.SCHEDULER.worker_env, {}
    if config.model == "inkling" and benchmark in {"trace", "crg"}:
        base = import_module("experiments.inkling-mini-trace-crg-seed11.runner")
        study = import_module(f"{__package__}.inkling") if benchmark == "trace" else base
        extra = {"LOOPLORA_INKLING_SNAPSHOT": str(base.MODEL_SNAPSHOT),
                 "VLLM_CACHE_ROOT": str(base.DATA_ROOT / "envs" / "inkling-vllm-cache"),
                 "TRITON_CACHE_DIR": str(base.DATA_ROOT / "envs" / "inkling-triton-cache")}
        return study, lambda ordinal: base.worker_env(str(ordinal)), extra
    raise ValueError(f"No grouped evaluator for {config.model} on {benchmark}.")


def dispatch(config_path, proof_path, output, gpus, minimum, maximum, wait_seconds):
    if output.exists():
        raise FileExistsError(output)
    proof_digest = dataset_hash(proof_path)
    proof = _read_json(proof_path)
    config = Config(**_read_json(config_path))
    directory = Path(config.run_dir).resolve()
    root = directory.parent.parent
    if config_path != directory / "config.json" or config.auxiliary_depth_weight != 0:
        raise ValueError("Use a sealed native-final configuration from its run directory.")
    benchmark = directory.parent.name
    inkling_trace = config.model == "inkling" and benchmark == "trace"
    study, worker_env, extra = study_for(config, benchmark)
    if config.model == "inkling":
        os.environ["LOOPLORA_INKLING_SNAPSHOT"] = extra["LOOPLORA_INKLING_SNAPSHOT"]
    preparation = study.prepared(root)
    study.check_preflight(root, preparation)
    config_digest = preparation["configs"][config_path.relative_to(root).as_posix()]
    require_digest(config_path, config_digest)
    if inkling_trace:
        study.verify_training(root, directory.name, preparation)
        scheduler = study.BASE.SCHEDULER
    else:
        train_study = study.SHARED.JOBS if config.model == "ouro" else study.CRG
        train_study.verify_training(config, preparation["source_sha256"])
        scheduler = study.SCHEDULER
    run = ArchivedRun(config)
    if not proof["exact_parity"] or (run.evaluator, run.protocol) != (proof["evaluator"], proof["evaluation"]):
        raise ValueError("Expected a successful archived-output comparison for the same evaluator and test protocol.")
    proof_rows = proof["reference_journals_sha256"]
    samples_per_stage = sum(run.identities(task, config.train_depth)[0][0] for task in run.order)
    if len(proof_rows) < 2 or proof["predictions_compared"] != len(proof_rows) * samples_per_stage:
        raise ValueError("The parity receipt must cover at least two complete evaluation rows.")
    evaluations = {int(job.log.stem.removeprefix("eval-")): job for job in study.planned_jobs(root)
                   if job.log.parent == directory and job.log.stem.removeprefix("eval-").isdigit()}
    output.parent.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + wait_seconds
    while monotonic() < deadline:
        inventory = scheduler.gpu_inventory()
        for gpu in gpus:
            ordinal, idle = inventory.get(gpu, (None, False))
            if not idle:
                continue
            for first in range(minimum, len(run.order)):
                jobs = ready_stages(evaluations, first, maximum)
                if len(jobs) < 2:
                    continue
                last = first + len(jobs) - 1
                with ExitStack() as stack:
                    paths = (scheduler.GPU_LEASES / f"{gpu}.lock", *(job.lease for job in jobs))
                    locks = [stack.enter_context(path.open("a+")) for path in paths]
                    try:
                        for lock in locks:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if not scheduler.gpu_inventory()[gpu][1] or any(
                        job.missing_inputs() or job.complete() for job in jobs
                    ):
                        continue
                    if inkling_trace:
                        if study.prepared(root) != preparation:
                            raise ValueError("The sealed Inkling TRACE study changed while waiting for a GPU.")
                        study.verify_training(root, directory.name, preparation)
                    else:
                        verify_source = scheduler.verify_source if config.model == "ouro" else study.verify_source
                        verify_source(preparation)
                        if config.model == "ouro" and preparation["study_files"] != study.study_hashes():
                            raise ValueError("The sealed Ouro study files changed while waiting for a GPU.")
                    require_digest(config_path, config_digest)
                    require_digest(proof_path, proof_digest)
                    if output.exists():
                        raise FileExistsError(output)
                    for lock in locks[1:]:
                        lock.truncate(0)
                        print(gpu, file=lock, flush=True)
                    environment = worker_env(ordinal) | extra
                    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), environment.get("PYTHONPATH"))))
                    entry = f"{__package__}.vllm_stage_reuse"
                    command = (sys.executable, "-m", entry, "--config", str(config_path),
                               "--first", str(first), "--last", str(last))
                    for job in jobs:
                        with job.log.open("a") as log:
                            started = datetime.now().astimezone().isoformat(timespec="seconds")
                            print(f"{started} GPU {gpu} started stages {first}–{last} with one vLLM engine; "
                                  f"combined log {jobs[0].log.name}", file=log)
                    log = stack.enter_context(jobs[0].log.open("a"))
                    start = monotonic()
                    child = subprocess.Popen(command, cwd=REPO, env=environment, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True,
                                             pass_fds=tuple(lock.fileno() for lock in locks))
                    print(f"Started {directory.name} stages {first}–{last} on GPU {gpu} (PID {child.pid}).", flush=True)
                    code = child.wait()
                    if code or not all(job.complete() for job in jobs):
                        raise RuntimeError(f"Grouped evaluation exited {code}. See {jobs[0].log}.")
                    write_json(output, {"stages": list(range(first, last + 1)), "physical_gpu": gpu,
                                        "seconds": monotonic() - start, "config_sha256": config_digest,
                                        "parity_proof_sha256": proof_digest,
                                        "journal_sha256": {str(stage): dataset_hash(job.outputs[0])
                                                           for stage, job in enumerate(jobs, first)}})
                    return
        sleep(2)
    raise TimeoutError("No two ready evaluation stages acquired the same free GPU.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Sealed adapter run configuration.")
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(4), default=list(range(4)))
    parser.add_argument("--minimum-stage", type=int, default=1)
    parser.add_argument("--maximum-stages", type=int, choices=range(2, 5), default=2)
    parser.add_argument("--wait-seconds", type=int, default=600)
    args = parser.parse_args()
    if args.minimum_stage < 1 or args.wait_seconds < 1:
        parser.error("Stage and wait duration must be positive.")
    dispatch(args.config.resolve(), args.proof.resolve(), args.output.resolve(), tuple(args.gpus),
             args.minimum_stage, args.maximum_stages, args.wait_seconds)


if __name__ == "__main__":
    main()

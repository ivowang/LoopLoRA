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
from looplora.prompt_runtime import load_prompt_config
from looplora.prompt_train import checkpoint_identity, run_order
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


def prompt_command(jobs, config_path, first, last):
    """Change only the inclusive stage bounds of the native soft-prompt command."""
    query = config_path.parent.parent / "frozen-queries.pt"
    if not 1 <= first < last or len(jobs) != last - first + 1:
        raise ValueError("The prompt jobs must cover the complete requested range.")
    for stage, job in enumerate(jobs, first):
        expected = ("-m", "looplora.prompt_evaluation", "evaluate", "--queries", str(query),
                    "--first", str(stage), "--last", str(stage), "--config", str(config_path))
        if job.command[1:] != expected or not job.prompt or job.command[0] != jobs[0].command[0]:
            raise ValueError(f"Unexpected native prompt command at stage {stage}.")
    command = list(jobs[0].command)
    command[command.index("--last") + 1] = str(last)
    return tuple(command)


def verify_prompt_proof(result, config, method, length, source, order):
    meta = result["meta"]
    setting = meta["config"]
    train = setting["training"]
    if (setting["method"] != method or setting["length"] != length or meta["source_sha256"] != source
            or train["model"] != config.model or train["train_depth"] != config.train_depth
            or train["eval_split"] != "dev" or train["stage_limit"] != 2 or train["eval_backend"] != "vllm"
            or train["auxiliary_depth_weight"] != 0 or meta["order"] != list(order[:2])):
        raise ValueError("Expected the same model and prompt method in the sealed two-stage preflight.")
    for stage in ("1", "2"):
        scores = result["scores"].get(stage, {}).get(str(config.train_depth), {})
        if set(scores) != set(order[:2]) or any(point["count"] <= 0 for point in scores.values()):
            raise ValueError("Incomplete soft-prompt preflight.")


def verify_storage(directory, config_digest, stages, locked_gpus):
    record = directory / "frozen-storage.json"
    if not record.exists():
        return
    # The writer may have finalized the sidecar and released its lock between reads.
    for _ in range(2):
        sidecar = _read_json(record)
        if sidecar["config_sha256"] != config_digest:
            raise ValueError("The one-GPU training configuration changed.")
        if sidecar["status"] == "complete":
            for stage in stages:
                name = f"stage-{stage}.pt"
                require_digest(directory / name, sidecar["outputs"][name])
            return
        if sidecar["status"] != "started":
            raise ValueError("Unexpected one-GPU training state.")
        if locked_gpus(directory / "train.gpu.lock") == (sidecar["gpu"],):
            return
    raise ValueError("The original one-GPU training process no longer holds the lease.")


def verify_prompt_training(directory, prompt, order):
    expected = checkpoint_identity(prompt) | {"order": order}
    if (directory / "replay.json").exists() or not (directory / "started.json").is_file():
        raise ValueError("Expected fresh soft-prompt training provenance.")
    for name in ("started", "progress", "training", "results"):
        path = directory / f"{name}.json"
        if path.is_file():
            record = _read_json(path)
            meta = record if name == "started" else record["meta"]
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unexpected prompt training provenance at {path}.")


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
    raw = _read_json(config_path)
    prompt = load_prompt_config(config_path) if "training" in raw else None
    config = prompt.training if prompt else Config(**raw)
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
    if prompt:
        scheduler = study.BASE.SCHEDULER if inkling_trace else study.SCHEDULER
        if proof_path != root / "preflight/receipt.json" or directory.name != prompt.method:
            raise ValueError("Use the native two-stage prompt receipt from the same experiment.")
        order = run_order(config)[2]
        result = _read_json(root / "preflight" / benchmark / directory.name / "results.json")
        verify_prompt_proof(result, config, prompt.method, prompt.length, preparation["source_sha256"], order)
    elif inkling_trace:
        study.verify_training(root, directory.name, preparation)
        scheduler = study.BASE.SCHEDULER
    else:
        train_study = study.SHARED.JOBS if config.model == "ouro" else study.CRG
        train_study.verify_training(config, preparation["source_sha256"])
        scheduler = study.SCHEDULER
    if not prompt:
        run = ArchivedRun(config)
        order = run.order
        if not proof["exact_parity"] or (run.evaluator, run.protocol) != (proof["evaluator"], proof["evaluation"]):
            raise ValueError("Expected a successful archived-output comparison for the same evaluator and test protocol.")
        proof_rows = proof["reference_journals_sha256"]
        samples_per_stage = sum(run.identities(task, config.train_depth)[0][0] for task in order)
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
            for first in range(minimum, len(order)):
                jobs = ready_stages(evaluations, first, maximum)
                if len(jobs) < 2:
                    continue
                last = first + len(jobs) - 1
                with ExitStack() as stack:
                    output_lock = stack.enter_context(output.with_suffix(output.suffix + ".lock").open("a+"))
                    try:
                        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise RuntimeError(f"Another dispatcher owns {output}.") from error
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
                    if prompt:
                        if study.prepared(root) != preparation:
                            raise ValueError("The prepared prompt study changed during dispatch.")
                        study.check_preflight(root, preparation)
                        verify_prompt_training(directory, prompt, order)
                    elif inkling_trace:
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
                    if config.model == "inkling":
                        base = study.BASE if inkling_trace else study
                        verify_storage(directory, config_digest, range(first, last + 1), base.locked_gpus)
                    if output.exists():
                        raise FileExistsError(output)
                    for lock in locks[1:]:
                        lock.truncate(0)
                        print(gpu, file=lock, flush=True)
                    environment = worker_env(ordinal) | extra
                    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), environment.get("PYTHONPATH"))))
                    if prompt:
                        command = prompt_command(jobs, config_path, first, last)
                    else:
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
                                        ("prompt_preflight_sha256" if prompt else "parity_proof_sha256"): proof_digest,
                                        "journal_sha256": {str(stage): dataset_hash(job.outputs[0])
                                                           for stage, job in enumerate(jobs, first)}})
                    return
        sleep(2)
    raise TimeoutError("No two ready evaluation stages acquired the same free GPU.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Sealed adapter or prompt run configuration.")
    parser.add_argument("--proof", type=Path, required=True,
                        help="Adapter full-row parity proof or the native prompt study's preflight/receipt.json.")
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

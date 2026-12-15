"""Admit lossless one-GPU Inkling training through the original study's job leases."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import signal
import sys
from time import monotonic, sleep

import torch

from looplora.deferred import _read_json
from looplora.prompt_runtime import PromptConfig
from looplora.run import dataset_hash, write_json
from . import inkling, inkling_storage as storage, relative_runtime, storage_preflight as preflight
from .storage_preflight import BASE, ROOTS


def admit(receipt, bench, arm, work):
    """Require complete coverage and independently recheck all replay and reference files."""
    expected = {f"{b}/{a}" for b in ROOTS for a in BASE.ARMS}
    data = receipt.get("methods", {})
    weights = receipt.get("weights", {})
    if (receipt.get("status") != "passed" or receipt.get("provenance") != preflight.provenance()
            or weights.get("state_sha256") != storage.STATE_SHA256
            or weights.get("checked") != 693 or weights.get("expanded") != 40
            or set(data) != expected or any(set(v["stages"]) != {"1", "2"} for v in data.values())):
        raise ValueError("Missing or invalid one-GPU Inkling preflight.")
    reference = _read_json(ROOTS["trace"] / "preflight/receipt.json")["long_sequences"]
    if (preflight.without_runtime(receipt.get("long_sequences")) != preflight.without_runtime(reference)
            or f"{bench}/{arm}" not in expected or any(
                data[f"{b}/{a}"]["stages"] != preflight.check_stages(b, a, work) for b in ROOTS for a in BASE.ARMS)):
        raise ValueError("Training replay verification failed.")
    for name, positions in (("ours-rank32", (1781, 2048)), ("hide-prompt", (1707, 2007))):
        check = receipt.get("scienceqa", {}).get(name, {})
        if ((check.get("target_tokens"), check.get("padded_tokens")) != positions
                or not 0 < check.get("peak_bytes", 0) < 40 * 2**30):
            raise ValueError(f"Missing target-heavy memory test for {name}.")


def make_job(bench, arm, cache, work):
    original = next(job for job in BASE.planned_jobs(ROOTS[bench]) if job.name == f"{bench} {arm} training")
    command = (sys.executable, "-m", f"{__package__}.packed_training", "worker",
               "--bench", bench, "--arm", arm, "--cache", str(cache), "--work", str(work))
    return replace(original, cards=1, command=command)


def configuration(bench, arm):
    root = ROOTS[bench]
    setting = inkling.recipe(root, arm) if bench == "trace" else BASE.recipe(root, bench, arm)
    path, actual = preflight.REFERENCE.geometry(root, bench, arm)
    if storage.state_digest(BASE.settings_payload(setting)) != storage.state_digest(BASE.settings_payload(actual)):
        raise ValueError(f"Noncanonical Inkling configuration {path}.")
    training = actual.training if isinstance(actual, PromptConfig) else actual
    if (training.model != "inkling" or training.train_depth != 3 or training.auxiliary_depth_weight
            or training.initial_stage_checkpoint or training.eval_backend != "vllm" or training.stage_limit
            or training.dtype != "bfloat16" or not training.activation_checkpointing or training.eval_split != "test"):
        raise ValueError(f"Expected a full, fresh, terminal-CE Inkling run at {path}.")
    return actual, training


def worker(bench, arm, cache, work):
    job = make_job(bench, arm, cache, work)
    devices = BASE.locked_gpus(job.lease)
    if len(devices) != 1 or set(devices) - BASE.PHYSICAL_GPUS or not inherited(job.lease):
        raise ValueError("The one-GPU worker requires its original training lease.")
    if not inherited(BASE.GPU_LEASES / f"{devices[0]}.lock"):
        raise ValueError("Missing the scheduler GPU lease.")
    ordinal, _ = BASE.SCHEDULER.gpu_inventory()[devices[0]]
    if (os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(ordinal)):
        raise ValueError("The worker's CUDA device differs from its physical lease.")
    if job.complete() or job.missing_inputs():
        raise ValueError("The scheduled training job is no longer ready.")
    directory = job.config.parent
    markers = ("started.json", "progress.json", "training.json", "results.json", "frozen-storage.json", "replay.json")
    if any((directory / name).exists() for name in markers) or any(directory.glob("*.pt")):
        raise ValueError("Select an unstarted arm to keep the full trajectory on the same runtime.")
    receipt = work / "receipt.json"
    signature = {"preflight_sha256": dataset_hash(receipt), "config_sha256": dataset_hash(job.config),
                 "worker_sha256": dataset_hash(Path(__file__))}
    proof = _read_json(receipt)
    admit(proof, bench, arm, work)
    relative_runtime.verify_control(proof, signature["preflight_sha256"])
    if (not relative_runtime.selected(proof)
            and signature["preflight_sha256"] != dataset_hash(relative_runtime.REFERENCE)):
        signature["local_replay"] = proof
        relative_runtime.proof_digest(signature)
    setting, train = configuration(bench, arm)
    backend, evidence = storage.load_packed(BASE.MODEL_SNAPSHOT, cache, train.device, torch.bfloat16,
                                            checkpointing=train.activation_checkpointing)
    if (signature["preflight_sha256"] != dataset_hash(receipt) or signature["config_sha256"] != dataset_hash(job.config)
            or signature["worker_sha256"] != dataset_hash(Path(__file__))):
        raise ValueError("The admitted Inkling job changed while loading.")
    sidecar = directory / "frozen-storage.json"
    record = {**signature, "weights": evidence, "gpu": devices[0], "status": "started"}
    with relative_runtime.activate(backend, proof, record):
        write_json(sidecar, record)
        preflight.train_with_backend(backend, setting)
    relative_runtime.verify_binding(record, signature["preflight_sha256"])
    if (signature["worker_sha256"] != dataset_hash(Path(__file__))
            or signature["preflight_sha256"] != dataset_hash(receipt)
            or signature["config_sha256"] != dataset_hash(job.config)):
        raise ValueError("The admitted Inkling job changed during training.")
    if not job.complete():
        raise RuntimeError("The original stage writer did not finish the training trajectory.")
    write_json(sidecar, {**record, "status": "complete",
                         "outputs": {path.name: dataset_hash(path) for path in job.outputs}})


def inherited(path):
    """The parent passes locked file descriptors to the child on this Linux cluster."""
    for fd in Path("/proc/self/fd").iterdir():
        try:
            if fd.samefile(path):
                lines = (Path("/proc/self/fdinfo") / fd.name).read_text().splitlines()
                if any(line.startswith("lock:") and line.split()[2:5] == ["FLOCK", "ADVISORY", "WRITE"]
                       for line in lines):
                    return True
        except FileNotFoundError:
            continue
    return False


def dispatch(job, devices, wait):
    if job.complete() or job.missing_inputs():
        raise ValueError("The training or replay job has completed or is missing required inputs.")
    deadline = monotonic() + wait
    while monotonic() < deadline:
        if BASE.locked_gpus(job.lease) or job.complete():
            raise RuntimeError(f"Another worker has claimed or completed {job.name}.")
        inventory = BASE.SCHEDULER.gpu_inventory()
        for gpu in devices:
            if not inventory.get(gpu, (None, False))[1]:
                continue
            process = BASE.launch(job, (gpu,))
            if process is None:
                continue
            try:
                code = process.wait()
            except KeyboardInterrupt:
                BASE.SCHEDULER.signal_group(process, signal.SIGTERM)
                process.wait(timeout=30)
                raise
            if code or not job.complete():
                raise RuntimeError(f"{job.name} exited {code}. Check {job.log}.")
            return
        sleep(1)
    raise TimeoutError(f"No free GPU for {job.name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "train", "worker"))
    parser.add_argument("--bench", choices=ROOTS)
    parser.add_argument("--arm", choices=BASE.ARMS)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(4), default=list(range(4)))
    parser.add_argument("--wait-seconds", type=int, default=3600)
    args = parser.parse_args()
    work, cache = args.work.resolve(), args.cache.resolve()
    os.environ["LOOPLORA_INKLING_SNAPSHOT"] = str(BASE.MODEL_SNAPSHOT)
    receipt = work / "receipt.json"
    if args.action == "preflight":
        if work.exists():
            raise FileExistsError(work)
        work.parent.mkdir(exist_ok=True, parents=True)
        command = (sys.executable, "-m", f"{__package__}.storage_preflight", "--cache", str(cache), "--work", str(work))
        job = BASE.Job("Inkling one-GPU preflight", command, BASE.config_path(ROOTS["trace"], "trace", "lora"),
                       work.parent / f"{work.name}.log", 1, (receipt,), (cache / "rest.pt", cache / "weights.json"))
        dispatch(job, args.gpus, args.wait_seconds)
        admit(_read_json(receipt), "trace", "lora", work)
    else:
        if args.bench is None or args.arm is None:
            parser.error("Training requires --bench and --arm.")
        if args.action == "worker":
            return worker(args.bench, args.arm, cache, work)
        admit(_read_json(receipt), args.bench, args.arm, work)
        configuration(args.bench, args.arm)
        job = make_job(args.bench, args.arm, cache, work)
        dispatch(job, args.gpus, args.wait_seconds)
        if _read_json(job.config.parent / "frozen-storage.json")["status"] != "complete":
            raise RuntimeError("Missing the completed single-GPU storage record.")


if __name__ == "__main__":
    main()

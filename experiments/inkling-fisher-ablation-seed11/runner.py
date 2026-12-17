"""Inkling rank-8 Fisher controls on the sealed TRACE and CRG streams."""

import argparse
from dataclasses import replace
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import signal
import sys

import torch

from looplora import deferred
from looplora.deferred import _read_json
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import configuration_settings, dataset_hash, source_hash, write_json

NATIVE = "experiments.trace-native-ce-seed11"
PACK = import_module(NATIVE + ".packed_training")
STORAGE = PACK.preflight
BASE = STORAGE.BASE
SHARED = import_module("experiments.trace-crg-shared-fisher-seed11.report")
HERE = Path(__file__).resolve().parent
ROOT = BASE.DATA_ROOT / HERE.name
CACHE = BASE.DATA_ROOT / "trace-native-ce-seed11/performance/inkling-single"
PROOF = CACHE / "relative-01"
MAIN = "ours-rank8"
ARMS = {"final-fisher": (3,) * 6, "fisher2": (2,) * 6, "without-fisher": ()}
PRIORITY = (("trace", "final-fisher"), ("trace", "fisher2"), ("crg", "final-fisher"),
            ("trace", "without-fisher"), ("crg", "fisher2"), ("crg", "without-fisher"))
MODULE = f"{__package__}.runner"


def main_recipe(bench):
    root = STORAGE.ROOTS[bench]
    return STORAGE.inkling.recipe(root, MAIN) if bench == "trace" else BASE.recipe(root, bench, MAIN)


def recipe(root, bench, arm, *, dev=False):
    if arm not in ARMS:
        raise ValueError("Only the three distinct Inkling controls are trained here.")
    cfg = main_recipe(bench)
    if dev:
        directory = STORAGE.ROOTS[bench] / "preflight" / bench
        cfg = replace(cfg, frozen_reference=str(directory / "frozen-reference.json"),
                      eval_split="dev", eval_cap=2, train_cap=32, calibration_cap=2, stage_limit=2, epochs=1)
    return replace(cfg, run_dir=str(root / bench / arm),
                   shared_fisher_readouts=ARMS[arm] or tuple(cfg.shared_fisher_readouts),
                   strength=cfg.strength if ARMS[arm] else 0.)


def canonical(config):
    return json.loads(json.dumps(BASE.settings_payload(config)))


def check_step(step, prior, cfg, stage):
    for key in ("task", "tokens", "padded_tokens", "updates", "trainable_parameters", "train_examples"):
        if step.get(key) != prior.get(key):
            raise ValueError(f"Different {key} at stage {stage}.")
    penalty = step["mean_weighted_regularizer"]
    if (not isfinite(step["loss"]) or not isfinite(penalty)
            or (penalty <= 0 if cfg.strength and stage > 1 else penalty != 0.)
            or step.get("auxiliary_loss", 0.) != 0. or step["trainable_parameters"] != 835584
            or [e["target_tokens"] for e in step["epochs"]] != [e["target_tokens"] for e in prior["epochs"]]):
        raise ValueError(f"Unexpected budget, loss or history penalty at stage {stage}.")
    if cfg.strength and "calibration" not in step:
        raise ValueError(f"Missing Fisher summary at stage {stage}.")
    SHARED.STUDY.check_calibration(step, cfg, stage, expected_tokens=prior["calibration"]["tokens"])


def main_directory(bench, dev):
    root = STORAGE.ROOTS[bench]
    return (root / "preflight" if dev else root) / bench / MAIN


def check_training(cfg, bench, dev):
    """Check the new branch, immutable earlier states and equal first-task factors."""
    directory = Path(cfg.run_dir)
    ref = main_directory(bench, dev)
    data = _read_json(directory / "training.json")
    target = _read_json(ref / "training.json")
    stages = cfg.stage_limit or len(BASE.TASKS[bench])
    settings = json.loads(json.dumps(configuration_settings(cfg)))
    if (data["meta"]["config"] != settings or data["meta"]["source_sha256"] != source_hash()
            or data["meta"]["order"] != list(BASE.TASKS[bench][:stages]) or data["done"] != stages
            or data["meta"]["evaluation"] != target["meta"]["evaluation"]
            or data["scores"] != target["scores"] or set(data["steps"]) != set(target["steps"])):
        raise ValueError(f"Incompatible training metadata at {directory}.")
    previous = None
    for stage in range(1, stages + 1):
        step = data["steps"][str(stage)]
        check_step(step, target["steps"][str(stage)], cfg, stage)
        path = directory / f"stage-{stage}.pt"
        previous = SHARED.check_stage(path, stage, cfg, previous, step)
        if stage == 1:
            original = torch.load(ref / "stage-1.pt", map_location="cpu", weights_only=True)["bank"]
            digest = SHARED.factor_digest(previous)
            if len(previous) != 24 or digest != SHARED.factor_digest(original):
                raise ValueError(f"Unmatched first-stage Q/V factors at {directory}.")
    return digest


def jobs(root, *, dev):
    result = []
    for bench, arm in PRIORITY:
        cfg = recipe(root, bench, arm, dev=dev)
        n = cfg.stage_limit or len(BASE.TASKS[bench])
        folder = Path(cfg.run_dir)
        config = folder / "config.json"
        args = ("--bench", bench, "--arm", arm, *(("--dev",) if dev else ()))
        command = (sys.executable, "-m", MODULE)
        outputs = (folder / "training.json", *(folder / f"stage-{i}.pt" for i in range(1, n + 1)),
                   folder / "frozen-storage.json")
        result.append(BASE.Job(f"{bench} {arm} training", (*command, "worker", *args),
                               config, folder / "train.log", 1, outputs, (Path(cfg.frozen_reference),)))
        if dev:
            result.append(BASE.Job(f"{bench} {arm} vLLM check", (*command, "check-vllm", *args),
                                   config, folder / "eval.log", 1, (folder / "results.json",), outputs))
    return result


def admission():
    receipt = _read_json(PROOF / "receipt.json")
    PACK.admit(receipt, "trace", MAIN, PROOF)
    PACK.relative_runtime.verify_control(receipt, dataset_hash(PROOF / "receipt.json"))
    return receipt


def prepare(root, dev):
    admission()
    info = {"source_sha256": source_hash(), "study_files": BASE.study_hashes(), "configs": {},
            "runner_sha256": dataset_hash(Path(__file__)), "frozen": {}, "reference": {},
            "storage_proof": dataset_hash(PROOF / "receipt.json")}
    root.mkdir(parents=True, exist_ok=True)
    for bench in STORAGE.ROOTS:
        ref = main_directory(bench, dev)
        expected = STORAGE.config_for(bench, MAIN) if dev else PACK.configuration(bench, MAIN)[0]
        if _read_json(ref / "config.json") != canonical(expected):
            raise ValueError(f"Unexpected main recipe in {ref}.")
        frozen = Path(expected.frozen_reference)
        if not dev:
            published = _read_json(Path(STORAGE.__file__).parent / "report" / f"inkling-{bench}" / f"{MAIN}.json")
            archived = published["run"]["artifacts"]
            for name in ("config.json", "training.json", "results.json"):
                require_digest(ref / name, archived["files"][f"{bench}/{MAIN}/{name}"])
            for item in archived["checkpoints"].values():
                require_digest(STORAGE.ROOTS[bench] / item["file"], item["sha256"])
        info["reference"][bench] = dataset_hash(ref / "training.json")
        info["frozen"][bench] = dataset_hash(frozen)
        (root / bench).mkdir(exist_ok=True)
        # The tracker consumes the same frozen scores locally. The model reads the sealed originals.
        write_if_unset(root / bench / frozen.name, _read_json(frozen))
        for arm in ARMS:
            cfg = recipe(root, bench, arm, dev=dev)
            cfg.validate()
            directory = Path(cfg.run_dir)
            directory.mkdir(exist_ok=True)
            path = directory / "config.json"
            write_if_unset(path, canonical(cfg))
            info["configs"][str(path.relative_to(root))] = dataset_hash(path)
    write_if_unset(root / "preparation.json", info)
    return info


def binding(job, bench, dev):
    root = job.config.parents[2]
    info = _read_json(root / "preparation.json")
    BASE.verify_source(info)
    require_digest(Path(__file__), info["runner_sha256"])
    require_digest(PROOF / "receipt.json", info["storage_proof"])
    require_digest(main_directory(bench, dev) / "training.json", info["reference"][bench])
    require_digest(job.config, info["configs"][str(job.config.relative_to(root))])
    cfg = recipe(root, bench, job.config.parent.name, dev=dev)
    if canonical(cfg) != _read_json(job.config):
        raise ValueError(f"Altered control specification at {job.config}.")
    require_digest(Path(cfg.frozen_reference), info["frozen"][bench])
    return cfg


def leased_gpu(job):
    devices = BASE.locked_gpus(job.lease)
    if (len(devices) != 1 or devices[0] not in BASE.PHYSICAL_GPUS or not PACK.inherited(job.lease)
            or not PACK.inherited(BASE.GPU_LEASES / f"{devices[0]}.lock")
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(BASE.SCHEDULER.gpu_inventory()[devices[0]][0])):
        raise ValueError("Expected one inherited physical GPU lease in the allowed pool.")
    return devices[0]


def worker(job, bench, dev):
    gpu = leased_gpu(job)
    cfg = binding(job, bench, dev)
    folder = Path(cfg.run_dir)
    sidecar = folder / "frozen-storage.json"
    proof = admission()
    signature = {"config_sha256": dataset_hash(job.config), "preflight_sha256": dataset_hash(PROOF / "receipt.json"),
                 "worker_sha256": dataset_hash(Path(__file__)), "source_sha256": source_hash()}
    if not dev:
        signature["development_sha256"] = dataset_hash(ROOT / "preflight/receipt.json")
    if (folder / "replay.json").exists() or sidecar.exists():
        raise ValueError(f"Refusing to overwrite an archived run at {folder}.")
    started = folder / "storage-started.json"
    if started.is_file():
        if _read_json(started) != signature:
            raise ValueError("Interrupted training has different inputs.")
    elif (folder / "started.json").exists() or any(folder.glob("*.pt")):
        raise ValueError("Refusing to import unbound checkpoints.")
    write_if_unset(started, signature)
    backend, evidence = STORAGE.load_packed(BASE.MODEL_SNAPSHOT, CACHE, cfg.device, torch.bfloat16,
                                            checkpointing=cfg.activation_checkpointing)
    record = dict(signature, weights=evidence, gpu=gpu)
    with PACK.relative_runtime.activate(backend, proof, record):
        STORAGE.train_with_backend(backend, cfg)
    PACK.relative_runtime.verify_binding(record, signature["preflight_sha256"])
    binding(job, bench, dev)
    record["first_factors"] = check_training(cfg, bench, dev)
    record["outputs"] = {p.name: dataset_hash(p) for p in job.outputs if p != sidecar}
    write_json(sidecar, record | {"status": "complete"})


def verify_worker(job, bench, dev):
    cfg = binding(job, bench, dev)
    sidecar = job.config.parent / "frozen-storage.json"
    data = _read_json(sidecar)
    PACK.relative_runtime.verify_binding(data, dataset_hash(PROOF / "receipt.json"))
    if (data["status"] != "complete" or data["worker_sha256"] != dataset_hash(Path(__file__))
            or data["config_sha256"] != dataset_hash(job.config) or data["source_sha256"] != source_hash()
            or data["preflight_sha256"] != dataset_hash(PROOF / "receipt.json")
            or data["weights"]["state_sha256"] != PACK.storage.STATE_SHA256
            or data["weights"]["checked"] != 693 or data["weights"]["expanded"] != 40
            or data["gpu"] not in BASE.PHYSICAL_GPUS
            or (not dev and data["development_sha256"] != dataset_hash(ROOT / "preflight/receipt.json"))
            or data["outputs"] != {p.name: dataset_hash(p) for p in job.outputs if p != sidecar}
            or data["first_factors"] != check_training(cfg, bench, dev)):
        raise ValueError(f"Incomplete or changed training record in {sidecar}.")
    return data


def verify_dev():
    root = ROOT / "preflight"
    receipt = {"preparation_sha256": dataset_hash(root / "preparation.json"), "runs": {}}
    for job in jobs(root, dev=True):
        if not job.name.endswith(" training"):
            continue
        path = job.config
        bench, arm = path.parent.parent.name, path.parent.name
        record = verify_worker(job, bench, True)
        result = deferred.finalize(recipe(root, bench, arm, dev=True))
        samples = [row["count"] for stage in ("1", "2") for row in result["scores"][stage]["3"].values()]
        if samples != [2] * 4:
            raise ValueError(f"Expected a full two-stage development grid at {path}.")
        receipt["runs"][f"{bench}/{arm}"] = {
            "first_factors": record["first_factors"], "gpu": record["gpu"], "samples": samples,
            "training": record["outputs"], "config": record["config_sha256"],
            "results": dataset_hash(path.with_name("results.json"))}
    write_if_unset(root / "receipt.json", receipt | {"status": "passed"})


def execute(mode, gpus):
    dev = mode == "preflight"
    root = ROOT / "preflight" if dev else ROOT
    info = prepare(root, dev)
    if mode == "prepare":
        prepare(ROOT / "preflight", True)
        return
    if not dev:
        verify_dev()
    group = jobs(root, dev=dev)
    with BASE.SCHEDULER.supervisor(root):
        BASE.schedule(root, group, info, gpus)
    if dev:
        verify_dev()
    else:
        for job in group:
            verify_worker(job, job.config.parent.parent.name, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "train", "worker", "check-vllm"))
    parser.add_argument("--bench", choices=STORAGE.ROOTS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(4), default=list(range(4)))
    options = parser.parse_args()
    if options.mode in ("worker", "check-vllm"):
        root = ROOT / "preflight" if options.dev else ROOT
        job, = (j for j in jobs(root, dev=options.dev) if j.config.parent.name == options.arm
                and j.config.parent.parent.name == options.bench
                and j.name.endswith(" training") == (options.mode == "worker"))
        if options.mode == "worker":
            worker(job, options.bench, options.dev)
        else:
            leased_gpu(job)
            cfg = binding(job, options.bench, True)
            deferred.evaluate_depth(cfg, 3)
            deferred.finalize(cfg)
        return

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    execute(options.mode, set(options.gpus))


if __name__ == "__main__":
    main()

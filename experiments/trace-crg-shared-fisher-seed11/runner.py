"""Prepare, preflight and run the four-loop shared LoRA study."""

import argparse
from collections import Counter
from dataclasses import replace
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import signal
import sys

from looplora.deferred import _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, source_hash, verify_split_hash


BUNDLE = Path(__file__).resolve().parent
MODULE = f"experiments.{BUNDLE.name}"
SCHEDULER = import_module("experiments.trace-spectral-vllm-seed11.runner")
JOBS = import_module("experiments.crg-algorithmic-seed11.runner")
MAIN = import_module("experiments.trace-crg-seven-methods-seed11.report")
PRIOR = BUNDLE.parent / "trace-crg-fisher234-seed11/report/main-summary.json"
TEMPLATES = BUNDLE.parent / "trace-crg-fisher234-rank8-seed11/configurations"
BENCHMARKS = ("trace", "crg")
ARMS = {
    "ours-rank8": (8, .1, (2, 2, 3, 3, 4, 4)),
    "ours-rank32": (32, .1, (2, 2, 3, 3, 4, 4)),
    "without-fisher": (8, 0., (2, 2, 3, 3, 4, 4)),
    "final-fisher": (8, .1, (4, 4, 4, 4, 4, 4)),
    "fisher24": (8, .1, (2, 2, 2, 4, 4, 4)),
}
CANARIES = (("trace", "ours-rank8"), ("crg", "ours-rank32"))
GPUS = {0, 1, 2, 3}


def config_path(root, benchmark, arm):
    return root / benchmark / arm / "config.json"


def recipe(root, benchmark, arm):
    original = Config(**_read_json(TEMPLATES / f"{benchmark}.json"))
    defaults = Config(original.manifest, "", original.order)
    rank, strength, readouts = ARMS[arm]
    return replace(original, method="shared_fisher_lora", rank=rank, strength=strength,
                   run_dir=str(config_path(root, benchmark, arm).parent),
                   frozen_reference=str(root / benchmark / "frozen-reference.json"),
                   continuation=defaults.continuation, spectral_fisher_depths=defaults.spectral_fisher_depths,
                   spectral_sigma_lr_scale=defaults.spectral_sigma_lr_scale, shared_fisher_readouts=readouts)


def source_files():
    return (BUNDLE / "runner.py", BUNDLE / "preflight.py",
            Path(JOBS.__file__), JOBS.PREFLIGHT, Path(MAIN.__file__),
            *(TEMPLATES / f"{name}.json" for name in BENCHMARKS), PRIOR)


def library_hashes():
    return {path.relative_to(BUNDLE.parent).as_posix(): dataset_hash(path) for path in source_files()}


def prepare(root):
    archive = _read_json(PRIOR)["benchmarks"]
    configs, manifests = {}, {}
    for benchmark in BENCHMARKS:
        previous = archive[benchmark]
        reference = previous["frozen_reference"]
        for arm in ARMS:
            config = recipe(root, benchmark, arm)
            config.validate()
            path = config_path(root, benchmark, arm)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, configuration_recipe(config))
            configs[path.relative_to(root).as_posix()] = dataset_hash(path)
        manifest_path = require_digest(Path(config.manifest), reference["evaluation"]["manifest_sha256"])
        manifest = _read_json(manifest_path)
        if manifest["orders"][config.order] != previous["order"]:
            raise ValueError(f"The {benchmark} stream differs from the archived main comparison.")
        for task in previous["order"]:
            for split in ("train", "calibration", "test"):
                verify_split_hash(manifest_path, manifest, task, split)
        manifests[benchmark] = dataset_hash(manifest_path)
        MAIN.verify_evaluator(_evaluator_identity(config), reference["evaluator"], benchmark)
    receipt = {"source_sha256": source_hash(), "runner_sha256": dataset_hash(Path(SCHEDULER.__file__)),
               "preflight_sha256": dataset_hash(SCHEDULER.PREFLIGHT), "study_files": library_hashes(),
               "configs": configs, "manifest_sha256": manifests, "files": {}}
    write_if_unset(root / "preparation.json", receipt)
    return receipt


def prepared(root):
    receipt = _read_json(root / "preparation.json")
    SCHEDULER.verify_source(receipt)
    if receipt["study_files"] != library_hashes():
        raise ValueError("The prepared study scripts or archival references have changed.")
    expected = {config_path(root, name, arm).relative_to(root).as_posix()
                for name in BENCHMARKS for arm in ARMS}
    if receipt["configs"].keys() != expected:
        raise ValueError("The prepared study must contain all ten trajectories.")
    for relative, digest in receipt["configs"].items():
        path = require_digest(root / relative, digest)
        benchmark, arm, _ = Path(relative).parts
        expected_config = json.loads(json.dumps(configuration_recipe(recipe(root, benchmark, arm))))
        if _read_json(path) != expected_config:
            raise ValueError(f"Unexpected settings in {path}.")
    archive = _read_json(PRIOR)["benchmarks"]
    for benchmark in BENCHMARKS:
        config = recipe(root, benchmark, "ours-rank8")
        manifest = require_digest(Path(config.manifest), receipt["manifest_sha256"][benchmark])
        data = _read_json(manifest)
        for task in archive[benchmark]["order"]:
            for split in ("train", "calibration", "test"):
                verify_split_hash(manifest, data, task, split)
        MAIN.verify_evaluator(_evaluator_identity(config), archive[benchmark]["frozen_reference"]["evaluator"],
                              benchmark)
    return receipt


def check_calibration(step, config, location, *, expected_tokens=None):
    if not config.strength:
        if "calibration" in step:
            raise ValueError(f"The strength-zero control calibrated Fisher at {location}.")
        return
    stat = step["calibration"]
    count = stat["tokens"]
    passes = Counter(map(str, config.shared_fisher_readouts))
    saved_passes = {str(depth): n for depth, n in stat["readout_passes"].items()}
    saved_tokens = {str(depth): n for depth, n in stat["tokens_by_depth"].items()}
    if (type(count) is not int or count < 1 or (expected_tokens is not None and count != expected_tokens)
            or saved_passes != dict(passes)
            or saved_tokens != {key: n * count for key, n in passes.items()}
            or stat["rank"] != config.shared_fisher_rank
            or not all(isfinite(stat[key]) and stat[key] > 0
                       for key in ("trace_sum", "captured_trace_sum", "seconds"))
            or stat["captured_trace_sum"] > stat["trace_sum"] * 1.0001):
        raise ValueError(f"Invalid shared Fisher accounting at {location}.")


def canary_jobs(root):
    jobs = {}
    for benchmark, arm in CANARIES:
        proof = root / "preflight" / f"{benchmark}-{arm}.json"
        proof.parent.mkdir(parents=True, exist_ok=True)
        command = (sys.executable, "-m", f"{MODULE}.preflight", "--config", str(config_path(root, benchmark, arm)),
                   "--output", str(proof))
        jobs[benchmark, arm] = SCHEDULER.Work(f"{benchmark} {arm} Ouro/vLLM preflight", command,
                                              proof.with_suffix(".log"), outputs=(proof,))
    return jobs


def check_canaries(root, receipt):
    for (benchmark, arm), job in canary_jobs(root).items():
        path = job.outputs[0]
        proof = _read_json(path)
        config_digest = receipt["configs"][config_path(root, benchmark, arm).relative_to(root).as_posix()]
        if (proof["status"] != "passed" or proof["source_sha256"] != receipt["source_sha256"]
                or proof["config_sha256"] != config_digest or proof["depth"] != 4 or proof["rank"] != ARMS[arm][0]
                or proof["training_updates"] != 8 or proof["loop_correction_rank"] != 0
                or proof["transformers_reference_sdpa_kernel"] != "MATH"
                or proof["checked_worker_projections"] != dict.fromkeys(("first", "last", "reloaded"), [48])
                or not isfinite(proof["backend_max_logprob_error"]) or proof["backend_max_logprob_error"] > .5
                or not isfinite(proof["roundtrip_max_logprob_error"]) or proof["roundtrip_max_logprob_error"] > .05
                or not isfinite(proof["stage_max_logprob_change"]) or proof["stage_max_logprob_change"] < .005
                or not isfinite(proof["stage_2_weighted_penalty"]) or proof["stage_2_weighted_penalty"] <= 0):
            raise ValueError(f"Invalid shared LoRA training/vLLM preflight proof in {path}.")


def formal_jobs(root, receipt):
    frozen, evaluations, trainings, configs = [], [], [], {}
    for benchmark in BENCHMARKS:
        reference = root / benchmark / "frozen-reference.json"
        frozen.append(JOBS.frozen_job(config_path(root, benchmark, "ours-rank8"), reference))
    for arm in ARMS:
        for benchmark in BENCHMARKS:
            path = config_path(root, benchmark, arm)
            config = Config(**_read_json(path))
            order = tuple(_read_json(Path(config.manifest))["orders"][config.order])
            JOBS.verify_training(config, receipt["source_sha256"])
            reference = Path(config.frozen_reference)
            configs[benchmark, arm] = config
            train = JOBS.train_job(path, reference, len(order))
            trainings.append(replace(train, name=f"{benchmark} {arm} training"))
            for stage in range(1, len(order) + 1):
                job = JOBS.evaluate_job(path, order, stage, stage, reference)
                evaluations.append(replace(job, name=f"{benchmark} {arm} vLLM stage {stage}"))
    return frozen + evaluations + trainings, configs


def execute(root, action, gpus):
    receipt = prepared(root)
    if missing := gpus - SCHEDULER.gpu_inventory().keys():
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")
    if action == "preflight":
        jobs = list(canary_jobs(root).values())
    else:
        check_canaries(root, receipt)
        jobs, configs = formal_jobs(root, receipt)
    failures = SCHEDULER.schedule(jobs, jobs, root, receipt, gpus, limit=len(gpus))
    if failures:
        raise RuntimeError("\n".join(failures))
    if action == "preflight":
        check_canaries(root, receipt)
    else:
        for config in configs.values():
            finalize(config)


def status(root):
    receipt = _read_json(root / "preparation.json")
    jobs, configs = formal_jobs(root, receipt)
    for (benchmark, arm), config in configs.items():
        directory = Path(config.run_dir)
        evaluations = [job for job in jobs if job.depth == 4 and job.log.parent == directory]
        checkpoints = sum(path.is_file() for job in evaluations for path in job.checkpoints)
        available = sum(job.complete() for job in evaluations)
        print(f"{benchmark:<5} {arm:<15} trained {checkpoints}/{len(evaluations)}"
              f"  complete evaluation rows {available}/{len(evaluations)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "status"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", choices=sorted(GPUS), default=sorted(GPUS))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "status":
        status(root)
        return

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with SCHEDULER.supervisor(root):
        if args.action == "prepare":
            prepare(root)
        else:
            execute(root, args.action, set(args.gpus))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None

"""Schedule complete rank-8 ablation trajectories with priority for the main study."""

import argparse
from dataclasses import replace
import fcntl
from importlib import import_module
import json
from pathlib import Path
from shutil import copyfile

from looplora.deferred import _Run, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, source_hash


MAIN = Path("/data0/ziyi/looplora/trace-crg-fisher234-rank8-seed11")
STUDY = import_module("experiments.trace-crg-fisher234-rank8-seed11.runner")
DISPATCH = STUDY.SCHEDULER
LAUNCH = DISPATCH.launch
ARMS = {
    "without-fisher": {"strength": 0.},
    "diagonal-fisher": {"method": "looplora_spectral_diagonal"},
    "shared": {"spectral_gamma": 0.},
    "reverse": {"method": "looplora_spectral_reverse"},
    "bandwise": {"method": "looplora_spectral_bandwise"},
    "fisher24": {"spectral_fisher_depths": (2, 4)},
}
TASK_COUNTS = {"trace": 8, "crg": 10}


def read(path):
    return json.loads(path.read_bytes())


def config_path(output, benchmark, arm):
    return output / benchmark / arm / "config.json"


def config_for(output, benchmark, arm):
    template = Config(**read(MAIN / benchmark / "looplora" / "config.json"))
    directory = config_path(output, benchmark, arm).parent
    return replace(template, run_dir=str(directory),
                   frozen_reference=str(directory.parent / "frozen-reference.json"), **ARMS[arm])


def reuse_main_reference(config, benchmark):
    destination = Path(config.frozen_reference)
    source = MAIN / benchmark / "frozen-reference.json"
    if destination.is_file() or not source.is_file():
        return
    run = _Run(config)
    reference = read(source)
    if reference["meta"] != {"evaluation": run.protocol, "evaluator": run.evaluator}:
        return
    scores = reference["scores"]["0"]["4"]
    if benchmark == "crg":
        original = source.parent / "predictions" / "stage-0-depth-4"
        predictions = run.predictions(0, 4)
        predictions.mkdir(parents=True, exist_ok=True)
        for task, point in scores.items():
            file = require_digest(original / f"{task}.json", point["predictions_sha256"])
            copyfile(file, predictions / file.name)
    run.validate_scores(scores, 0, 4, destination, complete=True)
    write_if_unset(destination, reference)


def prepare(output, runs):
    configs, manifests, references = {}, {}, {}
    for benchmark, arm in runs:
        config = config_for(output, benchmark, arm)
        config.validate()
        path = config_path(output, benchmark, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_if_unset(path, configuration_recipe(config))
        configs[path.relative_to(output).as_posix()] = dataset_hash(path)
        manifests[benchmark] = dataset_hash(Path(config.manifest))
        references.setdefault(benchmark, config)
    for benchmark, config in references.items():
        reuse_main_reference(config, benchmark)
    receipt = {"source_sha256": source_hash(), "runner_sha256": dataset_hash(Path(DISPATCH.__file__)),
               "preflight_sha256": dataset_hash(DISPATCH.PREFLIGHT), "configs": configs,
               "manifests": manifests, "files": {}, "study_sha256": dataset_hash(Path(__file__))}
    write_if_unset(output / "preparation.json", receipt)


def main_work_ready():
    for benchmark, count in TASK_COUNTS.items():
        directory = MAIN / benchmark / "looplora"
        if ((directory.parent / "frozen-reference.json").is_file()
                and not (directory / "training.json").is_file()
                and DISPATCH.lease_gpu(directory / "train.gpu.lock") is None):
            return True
        for stage in range(1, count + 1):
            if not (directory / f"stage-{stage}.pt").is_file():
                continue
            journal = directory / f"evaluation-{stage}-depth-4.json"
            if journal.is_file() and len(read(journal).get("4", {})) == count:
                continue
            if DISPATCH.lease_gpu(directory / f"evaluate-{stage}-{stage}-depth-4.gpu.lock") is None:
                return True
    return False


def prioritized_launcher(shared):
    def launch(job, gpu):
        with (shared / "dispatch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if main_work_ready():
                return None
            if job.log.name == "train.log":
                leases = [*MAIN.glob("*/*/train.gpu.lock"), *shared.glob("**/train.gpu.lock")]
                training = {index for path in leases if (index := DISPATCH.lease_gpu(path)) is not None}
                if len(training) >= 3:
                    return None
            return LAUNCH(job, gpu)
    return launch


def run(output, shared):
    receipt = read(output / "preparation.json")
    DISPATCH.verify_source(receipt)
    require_digest(Path(__file__), receipt["study_sha256"])
    frozen, training, evaluation, configs = {}, [], [], []
    for relative, digest in receipt["configs"].items():
        path = require_digest(output / relative, digest)
        benchmark, arm, _ = Path(relative).parts
        config = Config(**read(path))
        manifest = read(require_digest(Path(config.manifest), receipt["manifests"][benchmark]))
        tasks = tuple(manifest["orders"][config.order])
        reference = Path(config.frozen_reference)
        STUDY.JOBS.verify_training(config, receipt["source_sha256"])
        frozen.setdefault(benchmark, STUDY.JOBS.frozen_job(path, reference))
        training.append(replace(STUDY.JOBS.train_job(path, reference, len(tasks)),
                                name=f"{benchmark} {arm} training"))
        for stage in range(1, len(tasks) + 1):
            job = STUDY.JOBS.evaluate_job(path, tasks, stage, stage, reference)
            evaluation.append(replace(job, name=f"{benchmark} {arm} vLLM stage {stage}"))
        configs.append(config)
    jobs = [*frozen.values(), *evaluation, *training]
    DISPATCH.launch = prioritized_launcher(shared)
    failures = DISPATCH.schedule(jobs, jobs, output, receipt, {0, 1, 2, 3}, limit=4)
    if failures:
        raise RuntimeError("\n".join(failures))
    for config in configs:
        finalize(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", choices=[f"{b}/{a}" for b in TASK_COUNTS for a in ARMS])
    args = parser.parse_args()
    output = args.output.resolve()
    shared = args.shared.resolve()
    output.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)
    with DISPATCH.supervisor(output):
        if args.action == "prepare":
            if not args.runs:
                parser.error("prepare expects --runs")
            prepare(output, [item.split("/") for item in args.runs])
        else:
            run(output, shared)


if __name__ == "__main__":
    main()

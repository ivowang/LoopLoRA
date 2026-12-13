"""Schedule complete rank-8 ablation trajectories with priority for the main study."""

import argparse
from dataclasses import replace
import fcntl
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from shutil import copyfile
import sys

from looplora.deferred import _Run, finalize, matching_settings
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, configuration_settings, dataset_hash, signature_for_evaluation, source_hash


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
PREFLIGHT_ARMS = ("diagonal-fisher", "shared", "reverse", "bandwise")
TRACE_REPLAY = ("trace", "fisher24")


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


def prepare_trace_replay(config, manifest_digest):
    archive = import_module("experiments.trace-spectral-fisher-depths-seed11.runner")
    index, _, reference = archive.archive_inputs()
    _, training, replay, hashes = archive.archived_run(index, "order1", reference, None)
    settings = json.loads(json.dumps(configuration_settings(config)))
    protocol = signature_for_evaluation(config, manifest_digest)
    source_protocol = replay["evaluation"]
    original_depths = {key: source_protocol[key] for key in ("depths", "primary_depths")}
    if (not matching_settings(replay["config"], settings, different_depths=True)
            or protocol | original_depths != source_protocol):
        raise ValueError("The archived TRACE Fisher(2,4) checkpoints use a different recipe.")
    directory = Path(config.run_dir)
    replay_meta = training["meta"] | {"config": settings, "evaluation": protocol,
                                     "replay_of": hashes["results_sha256"]}
    files = {directory / "replay.json": replay, directory / "training.json": {
        "meta": replay_meta, "done": training["done"], "steps": training["steps"], "scores": {},
    }}
    for path, payload in files.items():
        write_if_unset(path, payload)
    return files


def prepare(output, runs):
    configs, manifests, references, files = {}, {}, {}, {}
    for benchmark, arm in runs:
        config = config_for(output, benchmark, arm)
        config.validate()
        path = config_path(output, benchmark, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_if_unset(path, configuration_recipe(config))
        configs[path.relative_to(output).as_posix()] = dataset_hash(path)
        manifests[benchmark] = dataset_hash(Path(config.manifest))
        references.setdefault(benchmark, config)
        if (benchmark, arm) == TRACE_REPLAY:
            replay = prepare_trace_replay(config, manifests[benchmark])
            files.update({path.relative_to(output).as_posix(): dataset_hash(path) for path in replay})
    for benchmark, config in references.items():
        reuse_main_reference(config, benchmark)
    receipt = {"source_sha256": source_hash(), "runner_sha256": dataset_hash(Path(DISPATCH.__file__)),
               "preflight_sha256": dataset_hash(DISPATCH.PREFLIGHT), "configs": configs,
               "job_helpers_sha256": {"runner": dataset_hash(Path(STUDY.JOBS.__file__)),
                                       "parity": dataset_hash(STUDY.JOBS.PREFLIGHT)},
               "manifests": manifests, "files": files, "study_sha256": dataset_hash(Path(__file__))}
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


def verify_parity(proof, config_digest, source_digest):
    checked = read(proof)
    if (checked["status"] != "passed" or checked["source_sha256"] != source_digest
            or checked["config_sha256"] != config_digest or checked["depth"] != 4
            or checked["training_updates"] != 8
            or not isfinite(checked["backend_max_logprob_error"])
            or not isfinite(checked["roundtrip_max_logprob_error"])
            or checked["backend_max_logprob_error"] > .5 or checked["roundtrip_max_logprob_error"] > .05):
        raise ValueError(f"Invalid Ouro/vLLM parity proof in {proof}.")


def prioritized_launcher(shared, parity_proofs, source_digest):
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
                for path in job.checkpoints:
                    if path in parity_proofs:
                        verify_parity(path, parity_proofs[path], source_digest)
            return LAUNCH(job, gpu)
    return launch


def run(output, shared):
    receipt = read(output / "preparation.json")
    DISPATCH.verify_source(receipt)
    require_digest(Path(__file__), receipt["study_sha256"])
    require_digest(Path(STUDY.JOBS.__file__), receipt["job_helpers_sha256"]["runner"])
    require_digest(STUDY.JOBS.PREFLIGHT, receipt["job_helpers_sha256"]["parity"])
    frozen, training, evaluation, configs, preflights = {}, [], [], [], {}
    for relative, digest in receipt["files"].items():
        require_digest(output / relative, digest)
    parity_proofs = {}
    for arm in PREFLIGHT_ARMS:
        path = config_path(output, "crg", arm)
        relative = path.relative_to(output).as_posix()
        if relative not in receipt["configs"]:
            continue
        proof = output / "preflight" / f"{arm}.json"
        proof.parent.mkdir(parents=True, exist_ok=True)
        command = (sys.executable, str(STUDY.JOBS.PREFLIGHT), "--config", str(path), "--output", str(proof))
        preflights[arm] = DISPATCH.Work(f"Ouro/vLLM parity {arm}", command, proof.with_suffix(".log"), outputs=(proof,))
        parity_proofs[proof] = receipt["configs"][relative]
        if proof.is_file():
            verify_parity(proof, parity_proofs[proof], receipt["source_sha256"])
    for relative, digest in receipt["configs"].items():
        path = require_digest(output / relative, digest)
        benchmark, arm, _ = Path(relative).parts
        config = Config(**read(path))
        manifest = read(require_digest(Path(config.manifest), receipt["manifests"][benchmark]))
        tasks = tuple(manifest["orders"][config.order])
        reference = Path(config.frozen_reference)
        frozen.setdefault(benchmark, STUDY.JOBS.frozen_job(path, reference))
        replay = (benchmark, arm) == TRACE_REPLAY
        if not replay:
            STUDY.JOBS.verify_training(config, receipt["source_sha256"])
            proof = preflights[arm].outputs if arm in preflights else ()
            training.append(replace(STUDY.JOBS.train_job(path, reference, len(tasks)),
                                    name=f"{benchmark} {arm} training", checkpoints=proof))
        for stage in range(1, len(tasks) + 1):
            if replay:
                job = DISPATCH.evaluation_job(STUDY.JOBS.DEFERRED, path.parent, arm, 4,
                                              stage, stage, reference, fresh=False)
            else:
                job = STUDY.JOBS.evaluate_job(path, tasks, stage, stage, reference)
            evaluation.append(replace(job, name=f"{benchmark} {arm} vLLM stage {stage}"))
        configs.append(config)
    jobs = [*preflights.values(), *frozen.values(), *evaluation, *training]
    DISPATCH.launch = prioritized_launcher(shared, parity_proofs, receipt["source_sha256"])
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
    if not output.is_relative_to(shared):
        parser.error("--output must be underneath --shared so training leases share one cap")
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

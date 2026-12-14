"""Train and audit the native-depth-only Ouro TRACE comparison."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import signal
import sys
from unittest.mock import patch

from looplora import deferred
from looplora.data import ORDERS
from looplora.prompt_evaluation import cached_inputs, check_task, finalize_prompt, query_signature
from looplora.prompt_runtime import PromptConfig, prediction_matches
from looplora.prompt_train import checkpoint_identity
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import (Config, configuration_recipe, dataset_hash, evaluation_records, event,
                          signature_for_evaluation, source_hash, tensor_bytes, verify_split_hash, write_json)


BUNDLE = Path(__file__).resolve().parent
OUTPUT = Path("/data0/ziyi/looplora") / BUNDLE.name / "ouro"
MODULE = f"experiments.{BUNDLE.name}.ouro"
SCHEDULER = import_module("experiments.trace-spectral-vllm-seed11.runner")
SHARED = import_module("experiments.trace-crg-shared-fisher-seed11.runner")
FISHER_REPORT = import_module("experiments.trace-crg-shared-fisher-seed11.report")
MAIN = SHARED.MAIN
TRAIN = (sys.executable, "-m", "looplora.run")
PROMPTS = (sys.executable, "-m", "looplora.prompt_evaluation")
WORKER = (sys.executable, "-m", MODULE)
PROMPT_PREFLIGHT = BUNDLE.parent / "trace-crg-seven-methods-seed11/preflight.py"
SHARED_PREFLIGHT = BUNDLE.parent / "trace-crg-shared-fisher-seed11/preflight.py"
ARCHIVE = BUNDLE.parent / "trace-crg-shared-fisher-seed11/report/summary.json"
ARCHIVE_SHA256 = "b5e53bc096e53f7ca3f6da1edc91d2eea736de7de238a5e13a03887fb899b325"
MAIN_ARMS = ("ours-rank8", "inflora", "ours-rank32", "lora", "o-lora", "sd-lora", "hide-prompt", "coda-prompt")
ABLATION_ARMS = ("without-fisher", "final-fisher", "fisher24")
ARMS = MAIN_ARMS + ABLATION_ARMS
PROMPT_ARMS = ("hide-prompt", "coda-prompt")
TASKS = tuple(ORDERS["trace"]["order1"])
DEPTH = 4
DEPTH_KEY = str(DEPTH)
PHYSICAL_GPUS = frozenset(range(4))
CANARY_CAP = 32
CANARY_BATCH = 8
CANARY_STAGES = 2


@lru_cache(maxsize=1)
def archive():
    return deferred._read_json(require_digest(ARCHIVE, ARCHIVE_SHA256))["benchmarks"]["trace"]


def config_path(root, arm):
    return root / "trace" / arm / "config.json"


def recipe(root, arm, *, canary=False):
    previous = archive()
    saved = (previous["methods"] | previous["ablations"])[arm]["config"]
    prompt = arm in PROMPT_ARMS
    original = Config(**(saved["training"] if prompt else saved))
    config = replace(original, run_dir=str(config_path(root, arm).parent),
                     frozen_reference=str(root / "trace" / "frozen-reference.json"),
                     depths=(DEPTH,), primary_depths=(DEPTH,), auxiliary_depth_weight=0.,
                     initial_stage_checkpoint=None)
    if canary:
        config = replace(config, stage_limit=CANARY_STAGES, epochs=1, train_cap=CANARY_CAP,
                         calibration_cap=8, micro_batch=CANARY_BATCH, effective_batch=CANARY_BATCH,
                         eval_split="dev", eval_cap=8, exclude_test_prompt_duplicates=True)
    return PromptConfig(**(saved | {"training": config})) if prompt else config


def payload(setting):
    stored = asdict(setting) if isinstance(setting, PromptConfig) else configuration_recipe(setting)
    return json.loads(json.dumps(stored))


def study_hashes():
    files = (Path(__file__), Path(SHARED.__file__), Path(FISHER_REPORT.__file__), Path(MAIN.__file__),
             SHARED_PREFLIGHT, PROMPT_PREFLIGHT, ARCHIVE, Path(SHARED.JOBS.__file__),
             BUNDLE.parent / "swanlab_tracking.py")
    return {path.relative_to(BUNDLE.parent).as_posix(): dataset_hash(path) for path in files}


def verify_manifest(config):
    frozen = archive()["frozen_reference"]
    path = require_digest(Path(config.manifest), frozen["evaluation"]["manifest_sha256"])
    manifest = deferred._read_json(path)
    if manifest.get("suite") != "trace" or tuple(manifest["orders"][config.order]) != TASKS:
        raise ValueError(f"Unexpected TRACE task order in {path}.")
    for task in TASKS:
        for split in ("train", "calibration", "dev", "test"):
            if not MAIN.is_digest(manifest["tasks"][task]["splits"][split].get("sha256")):
                raise ValueError(f"Missing split digest for {task}/{split} in {path}.")
            verify_split_hash(path, manifest, task, split)
    return dataset_hash(path)


def configurations(root):
    for base, canary in ((root, False), (root / "preflight", True)):
        for arm in ARMS:
            setting = recipe(base, arm, canary=canary)
            setting.validate()
            yield config_path(base, arm), payload(setting)


def prepare(root):
    config = recipe(root, "lora")
    manifest = verify_manifest(config)
    evaluator = deferred._evaluator_identity(config)
    MAIN.verify_evaluator(evaluator, archive()["frozen_reference"]["evaluator"], root)
    configs = {}
    for path, expected in configurations(root):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_if_unset(path, expected)
        configs[path.relative_to(root).as_posix()] = dataset_hash(path)
    receipt = {"source_sha256": source_hash(), "runner_sha256": dataset_hash(Path(SCHEDULER.__file__)),
               "preflight_sha256": dataset_hash(SCHEDULER.PREFLIGHT), "study_files": study_hashes(),
               "manifest_sha256": manifest, "evaluator": evaluator, "configs": configs, "files": {}}
    write_if_unset(root / "preparation.json", receipt)
    return receipt


def prepared(root):
    receipt = deferred._read_json(root / "preparation.json")
    SCHEDULER.verify_source(receipt)
    if receipt["study_files"] != study_hashes():
        raise ValueError("The prepared Ouro study scripts or archive have changed.")
    config = recipe(root, "lora")
    if receipt["manifest_sha256"] != verify_manifest(config) or receipt["evaluator"] != deferred._evaluator_identity(config):
        raise ValueError("The prepared Ouro data or evaluator has changed.")
    expected_configs = dict(configurations(root))
    if receipt["configs"].keys() != {path.relative_to(root).as_posix() for path in expected_configs}:
        raise ValueError("The study requires all 11 formal configurations and their preflight counterparts.")
    for path, expected in expected_configs.items():
        require_digest(path, receipt["configs"][path.relative_to(root).as_posix()])
        if deferred._read_json(path) != expected:
            raise ValueError(f"Unexpected recipe at {path}.")
    return receipt


class RawTraceRun(deferred._Run):
    def archives_predictions(self):
        return True


@dataclass(frozen=True)
class Evaluation(SCHEDULER.Work):
    tasks: tuple[str, ...] = ()
    prompt: bool = False

    def complete(self):
        path, = self.outputs
        if not path.is_file():
            return False
        scores = deferred._read_json(path).get("scores" if self.prompt else DEPTH_KEY, {})
        if set(scores) != set(self.tasks):
            return False
        predictions = (path.parent.parent / "predictions" / path.stem if self.prompt else
                       path.parent / "predictions" / path.stem.replace("evaluation-", "stage-", 1))
        return all(prediction_matches(predictions / f"{task}.json", point) for task, point in scores.items())


def planned_jobs(root, *, canary=False):
    tasks = TASKS[:CANARY_STAGES] if canary else TASKS
    trace = root / "trace"
    reference, queries = trace / "frozen-reference.json", trace / "frozen-queries.pt"
    prerequisites = [
        SCHEDULER.Work("TRACE frozen Ouro", (*WORKER, "frozen-worker", "--config", str(config_path(root, "lora"))),
                       reference.with_suffix(".log"), outputs=(reference,)),
        SCHEDULER.Work("TRACE frozen prompt queries",
                       (*PROMPTS, "queries", "--config", str(config_path(root, "hide-prompt")), "--queries", str(queries)),
                       queries.with_suffix(".log"), outputs=(queries,)),
    ]
    evaluations, trainings = [], []
    for arm in ARMS:
        path = config_path(root, arm)
        directory = path.parent
        prompt = arm in PROMPT_ARMS
        train_command = (*PROMPTS, "train") if prompt else TRAIN
        checkpoints = tuple(directory / f"stage-{stage}.pt" for stage in range(1, len(tasks) + 1))
        trainings.append(SCHEDULER.Work(f"TRACE {arm} training", (*train_command, "--config", str(path)),
                                        directory / "train.log", reference,
                                        outputs=(directory / "training.json", *checkpoints)))
        for stage, checkpoint in enumerate(checkpoints, 1):
            if prompt:
                command = (*PROMPTS, "evaluate", "--queries", str(queries),
                           "--first", str(stage), "--last", str(stage))
                journal = directory / "evaluation" / f"stage-{stage}.json"
                inputs = (checkpoint, queries)
            else:
                command = (*WORKER, "evaluate-worker", "--stage", str(stage))
                journal = directory / MAIN.journal_name(stage)
                inputs = (checkpoint,)
            evaluations.append(Evaluation(f"TRACE {arm} vLLM stage {stage}", (*command, "--config", str(path)),
                                          directory / f"eval-{stage}.log", reference, (journal,), inputs,
                                          DEPTH, tasks, prompt))
    return prerequisites + evaluations + trainings


def native_probes(root):
    jobs = []
    for arm in ("ours-rank8", "ours-rank32"):
        path = config_path(root, arm)
        proof = root / f"{arm}-native.json"
        command = (*WORKER, "fold-worker", "--config", str(path), "--proof", str(proof))
        inputs = tuple(path.parent / f"stage-{stage}.pt" for stage in range(1, CANARY_STAGES + 1))
        jobs.append(SCHEDULER.Work(f"TRACE {arm} fold parity", command, proof.with_suffix(".log"),
                                   outputs=(proof,), checkpoints=inputs))
    proof = root / "prompt-native.json"
    command = (sys.executable, str(PROMPT_PREFLIGHT), "--config", str(config_path(root, "hide-prompt")),
               "--output", str(proof))
    jobs.append(SCHEDULER.Work("TRACE soft-prompt gradients and vLLM parity", command,
                               proof.with_suffix(".log"), outputs=(proof,)))
    return jobs


def fold_proof(path, proof):
    import gc

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = import_module("experiments.trace-crg-shared-fisher-seed11.preflight")
    config = Config(**deferred._read_json(path))
    run = RawTraceRun(config)
    states = {name: native.verify_stage(run, stage, config) for name, stage in (("first", 1), ("last", 2))}
    with sdpa_kernel(SDPBackend.MATH):
        prompts, expected = native.TRACE.transformer_readouts(config, DEPTH, states)
    gc.collect()
    torch.cuda.empty_cache()
    actual, checked = native.native_readouts(config, states, prompts)
    error = max(native.TRACE.max_error(actual[name], values) for name, values in expected.items())
    reload_error = native.TRACE.max_error(actual["last"], actual["reloaded"])
    change = native.TRACE.max_error(actual["last"], actual["first"])
    if error > .5 or reload_error > .05 or change < .005 or checked != dict.fromkeys(("first", "last", "reloaded"), [48]):
        raise ValueError(f"Ouro vLLM parity failed for rank {config.rank}: {error=}, {reload_error=}, {change=}.")
    record = {"status": "passed", "source_sha256": source_hash(), "config_sha256": dataset_hash(path),
              "backend_max_logprob_error": error, "roundtrip_max_logprob_error": reload_error,
              "stage_max_logprob_change": change, "checked_worker_projections": checked}
    write_json(proof, record)
    event("native_ce_ouro_fold", **record)


def reference_inputs(root, receipt, *, canary=False):
    config = recipe(root, "lora", canary=canary)
    reference, queries = (root / "trace" / name for name in ("frozen-reference.json", "frozen-queries.pt"))
    frozen = deferred._read_json(reference)
    tasks = list(TASKS[:CANARY_STAGES] if canary else TASKS)
    manifest = Path(config.manifest)
    manifest_digest = receipt["manifest_sha256"]
    protocol = signature_for_evaluation(config, manifest_digest)
    if (frozen["meta"] != {"evaluation": protocol, "evaluator": receipt["evaluator"]}
            or frozen["scores"].keys() != {"0"} or frozen["scores"]["0"].keys() != {DEPTH_KEY}):
        raise ValueError(f"Unexpected frozen evaluator or task protocol in {reference}.")
    scores = frozen["scores"]["0"][DEPTH_KEY]
    examples = {task: evaluation_records(config, manifest, task, DEPTH) for task in tasks}
    identities = {task: deferred._sample_identity(rows) for task, rows in examples.items()}
    samples = {task: archive()["samples"][task] for task in tasks}
    if not canary and identities != {task: (sample["count"], sample["ids_sha256"]) for task, sample in samples.items()}:
        raise ValueError("The full TRACE test IDs differ from the archived input protocol.")
    benchmark = {"order": tasks, "epochs": config.epochs, "examples": examples, "samples": samples,
                 "identities": identities, "manifest_sha256": manifest_digest}
    raw = MAIN.audit_row_predictions(reference.parent, 0, scores, benchmark)
    cache = cached_inputs(queries)
    if cache["meta"] != query_signature(config, manifest, tasks) or set(cache["tasks"]) != set(tasks):
        raise ValueError(f"Incompatible frozen prompt queries in {queries}.")
    for task, rows in examples.items():
        check_task(cache["tasks"][task], rows, task)
    return benchmark | {"query_cache": {"path": str(queries), "sha256": dataset_hash(queries)},
                        "frozen_reference": {"scores": scores, "path": str(reference),
                                             "sha256": dataset_hash(reference), "rescored_predictions": raw,
                                             **frozen["meta"]}}


def audit_run(root, arm, benchmark, receipt, *, canary=False):
    path = config_path(root, arm)
    directory = path.parent
    setting = recipe(root, arm, canary=canary)
    prompt = isinstance(setting, PromptConfig)
    config = setting.training if prompt else setting
    if config.auxiliary_depth_weight or config.initial_stage_checkpoint or (directory / "replay.json").exists():
        raise ValueError(f"Expected fresh terminal-readout-only training in {directory}.")
    training_path = directory / "training.json"
    training = deferred._read_json(training_path)
    meta = MAIN.check_training_complete(training, benchmark, training_path)
    started = deferred._read_json(directory / "started.json")
    if any(point.get("source_sha256") != receipt["source_sha256"] or "initial_source_sha256" in point
           for point in (meta, started)):
        raise ValueError(f"Unexpected training provenance in {directory}.")
    if prompt:
        identity = checkpoint_identity(setting)
        if any(point.get(key) != value for point in (meta, started) for key, value in identity.items()):
            raise ValueError(f"Unexpected prompt configuration or manifest in {directory}.")
        finalize_prompt(setting, path)
        result = deferred._read_json(directory / "results.json")
    else:
        if not canary:
            SHARED.JOBS.verify_training(config, receipt["source_sha256"])
        with patch.object(deferred, "_Run", RawTraceRun):
            result = deferred.finalize(config)
    depth_rows = result["scores"]
    if depth_rows["0"][DEPTH_KEY] != benchmark["frozen_reference"]["scores"]:
        raise ValueError(f"Training and evaluation used different frozen scores in {directory}.")
    matrix = {stage: row[DEPTH_KEY] for stage, row in depth_rows.items() if stage != "0"}
    MAIN.validate_grid(matrix, benchmark["identities"], directory)

    encoded = MAIN.encoded_train_counts(directory / "train.log")
    if canary:
        if any(encoded.get(task) != CANARY_CAP for task in benchmark["order"]):
            raise ValueError(f"The canary in {directory} did not encode all training examples.")
        budget = result["steps"]
    else:
        budget = MAIN.training_budget(result["steps"], benchmark, directory, encoded=encoded)
    records, predictions = {}, {}
    files = [path, directory / "started.json", directory / "train.log", training_path, directory / "results.json"]
    earlier, first_factors = None, None
    for stage, task in enumerate(benchmark["order"], 1):
        key = str(stage)
        step = result["steps"][key]
        location = f"{directory} stage {stage} ({task})"
        if not isfinite(step["loss"]) or step.get("auxiliary_loss", 0.) != 0:
            raise ValueError(f"The saved task loss in {location} includes an auxiliary readout or is nonfinite.")
        if canary and (step["updates"] != CANARY_CAP // CANARY_BATCH or step["tokens"] <= 0):
            raise ValueError(f"Unexpected real training exposure in {location}.")
        if not canary:
            prior = archive()["methods"]["ours-rank8"]["training"][key]
            if any(budget[key][field] != prior[field] for field in MAIN.EXPOSURE_FIELDS):
                raise ValueError(f"Supervised example, token or optimizer exposure changed in {location}.")
        checkpoint = directory / f"stage-{stage}.pt"
        if config.method == "shared_fisher_lora":
            expected = None if canary else archive()["methods"]["ours-rank8"]["training"][key]["calibration"]["tokens"]
            SHARED.check_calibration(step, config, location, expected_tokens=expected)
            penalty = step["mean_weighted_regularizer"]
            if not isfinite(penalty) or (penalty <= 0 if stage > 1 and config.strength else penalty != 0):
                raise ValueError(f"Unexpected historical penalty in {location}.")
            earlier = FISHER_REPORT.check_stage(checkpoint, stage, config, earlier, step)
            if stage == 1:
                first_factors = FISHER_REPORT.factor_digest(earlier)
            budget[key]["fisher_tensor_bytes"] = sum(tensor_bytes(layer["all"]["history"]) for layer in earlier.values())
            budget[key]["mean_weighted_regularizer"] = penalty
        if prompt:
            journal = directory / "evaluation" / f"stage-{stage}.json"
            header = deferred._read_json(journal)
            evaluator = receipt["evaluator"] | {"input_mode": "soft_prompt_embeddings",
                                                "max_model_len": config.max_length + setting.length}
            if header.get("query_cache_sha256") != benchmark["query_cache"]["sha256"] or header.get("evaluator") != evaluator:
                raise ValueError(f"Unexpected prompt queries or runtime in {journal}.")
        else:
            journal = directory / MAIN.journal_name(stage)
            header = deferred._read_json(journal)["_meta"]
        records[key] = MAIN.checkpoint(checkpoint, header["checkpoint_sha256"])
        predictions.update(MAIN.audit_row_predictions(directory, stage, matrix[key], benchmark, prompt=prompt))
        files.append(journal)
    return {"origin": "fresh native-readout-only Ouro training and vLLM evaluation", "run_directory": str(directory),
            "config": payload(setting), "matrix": matrix, "training": budget,
            "metrics": MAIN.metrics(matrix, benchmark["frozen_reference"]["scores"], benchmark["order"]),
            "artifacts": {"files": {file.relative_to(root).as_posix(): dataset_hash(file) for file in files},
                          "checkpoints": records, "stage1_factors_sha256": first_factors,
                          "rescored_predictions": predictions}}


def certify_preflight(root, receipt):
    work = root / "preflight"
    benchmark = reference_inputs(work, receipt, canary=True)
    for arm in ARMS:
        audit_run(work, arm, benchmark, receipt, canary=True)
    files = [config_path(work, arm).parent / "results.json" for arm in ARMS]
    for job in native_probes(work):
        proof, = job.outputs
        data = deferred._read_json(proof)
        config = Path(job.command[job.command.index("--config") + 1])
        digest = receipt["configs"][config.relative_to(root).as_posix()]
        if (data["status"] != "passed" or data["source_sha256"] != receipt["source_sha256"]
                or data["config_sha256"] != digest):
            raise ValueError(f"Invalid real-weight native preflight proof in {proof}.")
        files.append(proof)
    files.extend((work / "trace" / "frozen-reference.json", work / "trace" / "frozen-queries.pt"))
    write_if_unset(work / "receipt.json", {"status": "passed", "source_sha256": receipt["source_sha256"],
                   "preparation_sha256": dataset_hash(root / "preparation.json"), "arms": list(ARMS),
                   "files": {path.relative_to(root).as_posix(): dataset_hash(path) for path in files}})


def check_preflight(root, receipt):
    path = root / "preflight" / "receipt.json"
    proof = deferred._read_json(path)
    work = path.parent
    expected = {file.relative_to(root).as_posix() for file in
                [*(config_path(work, arm).parent / "results.json" for arm in ARMS),
                 *(job.outputs[0] for job in native_probes(work)),
                 work / "trace" / "frozen-reference.json", work / "trace" / "frozen-queries.pt"]}
    if (proof.get("status") != "passed" or proof.get("source_sha256") != receipt["source_sha256"]
            or proof.get("preparation_sha256") != dataset_hash(root / "preparation.json")
            or proof.get("arms") != list(ARMS) or proof.get("files", {}).keys() != expected):
        raise ValueError(f"Invalid real-weight Ouro preflight seal in {path}.")
    for relative, digest in proof["files"].items():
        require_digest(root / relative, digest)


def verify_fresh_runs(root, receipt):
    for arm in ARMS:
        setting = recipe(root, arm)
        if not isinstance(setting, PromptConfig):
            SHARED.JOBS.verify_training(setting, receipt["source_sha256"])
            continue
        directory = config_path(root, arm).parent
        started = directory / "started.json"
        if (directory / "replay.json").exists() or (any(directory.glob("*.pt")) and not started.is_file()):
            raise ValueError(f"Prompt training artifacts lack fresh-run provenance in {directory}.")
        if started.is_file():
            meta = deferred._read_json(started)
            identity = checkpoint_identity(setting)
            if any(meta.get(key) != value for key, value in identity.items()):
                raise ValueError(f"Wrong prompt provenance in {started}.")


def run_journals(root, action, receipt, gpus):
    if not gpus or gpus - PHYSICAL_GPUS or gpus - SCHEDULER.gpu_inventory().keys():
        raise ValueError("Choose available physical GPU indices within 0–3.")
    if action == "preflight":
        work = root / "preflight"
        jobs = [*planned_jobs(work, canary=True), *native_probes(work)]
    else:
        check_preflight(root, receipt)
        verify_fresh_runs(root, receipt)
        jobs = planned_jobs(root)
    failures = SCHEDULER.schedule(jobs, jobs, root, receipt, gpus, limit=len(gpus))
    if failures:
        raise RuntimeError("\n".join(failures))
    if action == "preflight":
        certify_preflight(root, receipt)
        check_preflight(root, receipt)
    else:
        produce_report(root, receipt)


def produce_report(root, receipt, output=None):
    check_preflight(root, receipt)
    benchmark = reference_inputs(root, receipt)
    runs = {arm: audit_run(root, arm, benchmark, receipt) for arm in ARMS}
    MAIN.assert_matched_budgets(runs)
    methods = {arm: runs[arm] for arm in FISHER_REPORT.LABELS}
    ablations = {arm: runs[arm] for arm in FISHER_REPORT.ABLATIONS}
    result = {key: benchmark[key] for key in ("order", "samples", "frozen_reference", "query_cache")}
    summary = {"model": "Ouro-1.4B", "depth": DEPTH, "seed": 11, "auxiliary_depth_weight": 0.,
               "source_sha256": receipt["source_sha256"], "output_root": str(root),
               "preparation_sha256": dataset_hash(root / "preparation.json"),
               "preflight_sha256": dataset_hash(root / "preflight" / "receipt.json"),
               "coverage": {"matrices": len(ARMS), "stages": len(ARMS) * len(TASKS),
                            "cells": len(ARMS) * len(TASKS) ** 2},
               "benchmarks": {"trace": result | {"methods": methods, "ablations": ablations}}}
    output = root / "report" if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    for table, filename, title, labels, ablation in (
        (methods, "matrices", "Ouro TRACE 主比较", FISHER_REPORT.LABELS, False),
        (ablations, "ablations", "Ouro TRACE 的 Fisher 消融", FISHER_REPORT.ABLATIONS, True),
    ):
        matrix = MAIN.render_matrices("trace", result | {"methods": table}, labels=labels)
        (output / f"trace-{filename}.md").write_text(matrix, encoding="utf-8")
        document = [f"# {title}", "", "TRACE 官方顺序 1，种子 11。所有训练仅监督 Ouro 原生第四轮。",
                    "", *FISHER_REPORT.metrics_table(table, labels, ablation=ablation), "",
                    f"[完整阶段矩阵](trace-{filename}.md) · [分数与溯源](summary.json)", ""]
        name = "ablation-summary.md" if ablation else "main-summary.md"
        (output / name).write_text("\n".join(document), encoding="utf-8")
    write_json(output / "summary.json", summary)
    return summary


def status(root):
    prepared(root)
    for work, canary in ((root, False), (root / "preflight", True)):
        tasks = TASKS[:CANARY_STAGES] if canary else TASKS
        phase = "preflight" if canary else "formal"
        jobs = planned_jobs(work, canary=canary)
        for arm in ARMS:
            directory = config_path(work, arm).parent
            evaluated = sum(job.log.parent == directory and job.depth == DEPTH and job.complete() for job in jobs)
            checkpoints = sum((directory / f"stage-{stage}.pt").is_file() for stage in range(1, len(tasks) + 1))
            print(f"{phase:<9} {arm:<16} checkpoints {checkpoints}/{len(tasks)} · evaluation rows {evaluated}/{len(tasks)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "status", "report",
                                           "frozen-worker", "evaluate-worker", "fold-worker"))
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Experiment root directory.")
    parser.add_argument("--report-dir", type=Path, help="Destination for the audited report.")
    parser.add_argument("--gpus", type=int, nargs="+", choices=sorted(PHYSICAL_GPUS), default=sorted(PHYSICAL_GPUS))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--stage", type=int)
    options = parser.parse_args()
    action = options.action
    if action.endswith("-worker"):
        if options.config is None:
            parser.error("A worker requires --config.")
        if action == "fold-worker":
            if options.proof is None:
                parser.error("A fold worker requires --proof.")
            fold_proof(options.config, options.proof)
            return
        config = Config(**deferred._read_json(options.config))
        with patch.object(deferred, "_Run", RawTraceRun):
            if action == "frozen-worker":
                deferred.frozen_depth(config, DEPTH, Path(config.frozen_reference))
            else:
                if options.stage is None:
                    parser.error("An evaluation worker requires --stage.")
                deferred.evaluate_depth(config, DEPTH, first_stage=options.stage, last_stage=options.stage)
        return

    root = options.output.resolve()
    if action == "status":
        status(root)
        return

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    root.mkdir(parents=True, exist_ok=True)
    with SCHEDULER.supervisor(root):
        if action == "prepare":
            prepare(root)
        elif action == "report":
            produce_report(root, prepared(root), options.report_dir)
        else:
            if len(set(options.gpus)) != len(options.gpus):
                parser.error("Choose distinct physical GPU indices.")
            run_journals(root, action, prepared(root), set(options.gpus))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None

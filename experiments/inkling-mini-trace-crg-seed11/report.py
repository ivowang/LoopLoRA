"""Audit the 16 native-depth Inkling trajectories and render their full score matrices."""

import argparse
from importlib import import_module
from math import isfinite
from pathlib import Path

from looplora.deferred import _read_json
from looplora.inkling_vllm import INKLING_VLLM_VERSION
from looplora.metrics import summarize_run
from looplora.prompt_evaluation import cached_inputs, check_task, query_signature
from looplora.report import _table
from looplora.reproduce import require_digest, saved_settings
from looplora.run import Config, dataset_hash, load_rows, signature_for_evaluation, write_json


STUDY = import_module(f"experiments.{Path(__file__).resolve().parent.name}.runner")
FISHER_REPORT = import_module("experiments.trace-crg-shared-fisher-seed11.report")
MAIN = STUDY.MAIN
LABELS = {arm: label for arm, label in MAIN.LABELS.items() if arm != "ours"} | {
    "ours-rank8": "Ours (rank 8)", "ours-rank32": "Ours (rank 32)",
}
TITLES = {"trace": "TRACE official order 1", "crg": "CRG Algorithmic"}
DEPTH = STUDY.DEPTH
DEPTH_KEY = str(DEPTH)


def coverage(task_counts):
    methods = len(STUDY.ARMS)
    return {"matrices": methods * len(task_counts), "stages": methods * sum(task_counts.values()),
            "cells": methods * sum(count * count for count in task_counts.values())}


def benchmark_inputs(root, name, receipt, tokens):
    archived = STUDY.archive()[name]
    order = archived["order"]
    samples = archived["samples"]
    examples = {task: load_rows(STUDY.MANIFESTS[name], task, "test") for task in order}
    identities = {task: (sample["count"], sample["ids_sha256"]) for task, sample in samples.items()}
    path = root / name / "frozen-reference.json"
    payload = _read_json(path)
    config = STUDY.recipe(root, name, "lora")
    manifest_digest = receipt["manifest_sha256"][name]
    protocol = signature_for_evaluation(config, manifest_digest)
    meta = payload["meta"]
    evaluator = meta["evaluator"]
    if (meta["evaluation"] != protocol or evaluator.get("source_sha256") != receipt["source_sha256"]
            or evaluator.get("hf_snapshot_weights_sha256") != receipt["model_weight_sha256"]
            or evaluator.get("backend") != "vllm" or payload["scores"].keys() != {"0"}
            or (evaluator.get("packages", {}).get("vllm") or {}).get("version") != INKLING_VLLM_VERSION
            or payload["scores"]["0"].keys() != {DEPTH_KEY}):
        raise ValueError(f"Incompatible frozen evaluator or protocol in {path}.")
    frozen = payload["scores"]["0"][DEPTH_KEY]
    MAIN.validate_row(frozen, identities, path)
    raw = {}
    for task in order:
        file = root / name / "predictions" / f"stage-0-depth-{DEPTH}" / f"{task}.json"
        raw[file.relative_to(root).as_posix()] = MAIN.audit_predictions(file, task, examples[task], frozen[task])
    queries = root / name / "frozen-queries.pt"
    cache = cached_inputs(queries)
    if cache["meta"] != query_signature(config, STUDY.MANIFESTS[name], order) or set(cache["tasks"]) != set(order):
        raise ValueError(f"The shared prompt query cache differs from the benchmark recipe in {queries}.")
    for task in order:
        check_task(cache["tasks"][task], examples[task], task)
    return {"name": name, "order": order, "samples": samples, "examples": examples, "identities": identities,
            "epochs": config.epochs, "manifest_sha256": manifest_digest, "token_audit": tokens, "protocol": protocol,
            "frozen_reference": {"path": str(path), "sha256": dataset_hash(path), "scores": frozen,
                                 "rescored_predictions": raw, **meta},
            "query_cache": {"path": str(queries), "sha256": dataset_hash(queries)}}


def audit_prompt_journal(journal, stage, config, checkpoint_digest, settings_digest, benchmark, source):
    data = _read_json(journal)
    expected = {"stage": stage, "depth": DEPTH, "checkpoint_sha256": checkpoint_digest,
                "config_sha256": settings_digest, "source_sha256": source,
                "manifest_sha256": benchmark["manifest_sha256"],
                "query_cache_sha256": benchmark["query_cache"]["sha256"]}
    engine = {"input_mode": "soft_prompt_embeddings", "max_model_len": config.training.max_length + config.length}
    if (any(data.get(field) != value for field, value in expected.items())
            or data.get("evaluator") != (benchmark["frozen_reference"]["evaluator"] | engine)):
        raise ValueError(f"Unexpected prompt checkpoint, query cache, evaluator or source in {journal}.")
    return data["scores"]


def audit_lora_journal(journal, stage, config, checkpoint_digest, benchmark):
    data = _read_json(journal)
    expected = {"stage": stage, "depth": DEPTH, "checkpoint_sha256": checkpoint_digest,
                "config": saved_settings(config), "evaluation": benchmark["protocol"],
                "evaluator": benchmark["frozen_reference"]["evaluator"]}
    if data.get("_meta") != expected or data.keys() != {"_meta", DEPTH_KEY}:
        raise ValueError(f"Unexpected adapter checkpoint, evaluator or protocol in {journal}.")
    return data[DEPTH_KEY]


def audit_run(root, name, arm, benchmark, receipt):
    path = STUDY.config_path(root, name, arm)
    directory = path.parent
    config_payload = _read_json(path)
    config_digest = dataset_hash(path)
    prompt = arm in STUDY.PROMPT_ARMS
    setting = STUDY.recipe(root, name, arm)
    config = setting.training if prompt else Config(**config_payload)
    training_path = directory / "training.json"
    result_path = directory / "results.json"
    training = _read_json(training_path)
    result = _read_json(result_path)
    meta = MAIN.check_training_complete(training, benchmark, training_path)
    if (meta["source_sha256"] != receipt["source_sha256"] or (directory / "replay.json").exists()
            or config.initial_stage_checkpoint):
        raise ValueError(f"Unexpected provenance for the fresh trajectory in {directory}.")
    if prompt:
        expected = {"config": config_payload, "manifest_sha256": benchmark["manifest_sha256"],
                    "model_revision": ["thinkingmachines/Inkling-2-Mini-Base", STUDY.MODEL_REVISION]}
        if any(meta.get(field) != value for field, value in expected.items()):
            raise ValueError(f"Unexpected prompt recipe or model revision in {training_path}.")
        result_meta = meta
    else:
        STUDY.CRG.verify_training(config, receipt["source_sha256"])
        result_meta = meta | {"evaluator": benchmark["frozen_reference"]["evaluator"]}
    encoded = MAIN.encoded_train_counts(directory / "train.log")
    budgets = MAIN.training_budget(training["steps"], benchmark, directory, encoded=encoded)
    matrix, checkpoints, predictions = {}, {}, {}
    files = [path, training_path, directory / "train.log", result_path]
    previous = None
    for stage, task in enumerate(benchmark["order"], 1):
        key = str(stage)
        location = f"{directory} stage {stage} ({task})"
        budget = budgets[key]
        train_tokens = benchmark["token_audit"][task]["train"]["target_tokens"]
        if (budget["tokens"] != train_tokens * config.epochs
                or budget.get("target_tokens_by_epoch", [train_tokens] * config.epochs) != [train_tokens] * config.epochs):
            raise ValueError(f"Target token exposure differs from the Inkling token audit at {location}.")
        checkpoint = directory / f"stage-{stage}.pt"
        checkpoint_digest = dataset_hash(checkpoint)
        if prompt:
            journal = directory / "evaluation" / f"stage-{stage}.json"
            scores = audit_prompt_journal(journal, stage, setting, checkpoint_digest, config_digest,
                                          benchmark, receipt["source_sha256"])
        else:
            journal = directory / f"evaluation-{stage}-depth-{DEPTH}.json"
            scores = audit_lora_journal(journal, stage, config, checkpoint_digest, benchmark)
        if config.method == "shared_fisher_lora":
            expected_tokens = benchmark["token_audit"][task]["calibration"]["target_tokens"]
            FISHER_REPORT.STUDY.check_calibration(budget, config, location, expected_tokens=expected_tokens)
            penalty = training["steps"][key]["mean_weighted_regularizer"]
            if not isfinite(penalty) or (penalty != 0 if stage == 1 else penalty <= 0):
                raise ValueError(f"Unexpected shared Fisher penalty at {location}.")
            budget["mean_weighted_regularizer"] = penalty
            previous = FISHER_REPORT.check_stage(checkpoint, stage, config, previous, budget)
        stage_dir = f"stage-{stage}" if prompt else f"stage-{stage}-depth-{DEPTH}"
        for test_task, rows in benchmark["examples"].items():
            file = directory / "predictions" / stage_dir / f"{test_task}.json"
            predictions[file.relative_to(root).as_posix()] = MAIN.audit_predictions(file, test_task, rows,
                                                                                      scores[test_task])
        matrix[key] = scores
        checkpoints[key] = {"file": checkpoint.relative_to(root).as_posix(), "sha256": checkpoint_digest,
                            "bytes": checkpoint.stat().st_size}
        files.append(journal)

    MAIN.validate_grid(matrix, benchmark["identities"], directory)
    cube = {stage: {DEPTH_KEY: row} for stage, row in ({"0": benchmark["frozen_reference"]["scores"]} | matrix).items()}
    summary = summarize_run(cube, benchmark["order"], (DEPTH,), DEPTH)
    if (result["scores"] != cube or result["steps"] != training["steps"]
            or result["meta"] != result_meta or result["summary"] != summary):
        raise ValueError(f"Final scores disagree with the audited checkpoints and journals in {result_path}.")
    metrics = summary[DEPTH_KEY]
    return {"origin": "fresh Inkling training and evaluation", "matrix": matrix, "config": config_payload,
            "training": budgets, "metrics": metrics | {"bwt_trace": metrics["bwt"] * (len(matrix) - 1) / len(matrix)},
            "artifacts": {"files": {file.relative_to(root).as_posix(): dataset_hash(file) for file in files},
                          "checkpoints": checkpoints, "rescored_predictions": predictions}}


def render_summary(summary):
    lines = ["# Inkling 2 Mini Base on TRACE and CRG", "",
             "All stages used three recurrent passes and greedy vLLM decoding on the full held-out splits. "
             "Each trajectory started from the same frozen checkpoint.", ""]
    fields = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
    headings = ["Method", "Final", "Immediate", "Acquisition", "Backward transfer", "Forward transfer"]
    for name, benchmark in summary["benchmarks"].items():
        lines.extend([f"## {TITLES[name]}", ""])
        rows = [[LABELS[arm], *(MAIN.percent(result["metrics"][field], signed=field in fields[2:]) for field in fields)]
                for arm, result in benchmark["methods"].items()]
        lines.extend([*_table(headings, rows), "", f"[Full stage-by-task matrices]({name}-matrices.md)", ""])
    return "\n".join(lines)


def render_matrices(name, benchmark):
    order = benchmark["order"]
    frozen = benchmark["frozen_reference"]["scores"]
    score = "TRACE task scores" if name == "trace" else "exact pass@1"
    lines = [f"# {TITLES[name]} stage-by-task scores", "",
             f"Cells show {score} as percentages. Depth 3, seed 11.", ""]
    for arm, result in benchmark["methods"].items():
        rows = [["0 · Frozen", *(MAIN.percent(frozen[task]["score"]) for task in order)]]
        rows.extend([f"{stage} · {task}", *(MAIN.percent(result["matrix"][str(stage)][other]["score"]) for other in order)]
                    for stage, task in enumerate(order, 1))
        lines.extend([f"## {LABELS[arm]}", "", *_table(["Stage · trained task", *order], rows), ""])
    return "\n".join(lines)


def build_report(root, output):
    receipt = STUDY.prepared(root)
    STUDY.check_preflight(root, receipt)
    tokens = _read_json(root / "token-audit.json")
    benchmarks = {}
    counts = dict.fromkeys(("matrices", "stages", "cells"), 0)
    for name in STUDY.TASKS:
        print(f"Auditing {TITLES[name]} stages and predictions.", flush=True)
        benchmark = benchmark_inputs(root, name, receipt, tokens[name])
        runs = {arm: audit_run(root, name, arm, benchmark, receipt) for arm in STUDY.ARMS}
        MAIN.assert_matched_budgets(runs)
        counts["matrices"] += len(runs)
        counts["stages"] += sum(len(run["matrix"]) for run in runs.values())
        counts["cells"] += sum(len(row) for run in runs.values() for row in run["matrix"].values())
        benchmarks[name] = {key: benchmark[key] for key in
                            ("order", "samples", "manifest_sha256", "frozen_reference", "query_cache")}
        benchmarks[name]["methods"] = runs
    if counts != coverage({name: len(tasks) for name, tasks in STUDY.TASKS.items()}):
        raise ValueError(f"The audited matrix coverage is incomplete. Observed {counts}.")
    summary = {"model": "thinkingmachines/Inkling-2-Mini-Base", "model_revision": STUDY.MODEL_REVISION,
               "depth": DEPTH, "seed": 11, "backend": "vllm", "coverage": counts, "benchmarks": benchmarks,
               "source_sha256": receipt["source_sha256"], "output_root": str(root),
               "preparation_sha256": dataset_hash(root / "preparation.json"),
               "preflight_sha256": dataset_hash(root / "preflight/receipt.json"),
               "token_audit_sha256": receipt["token_audit_sha256"]}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    for name, benchmark in benchmarks.items():
        (output / f"{name}-matrices.md").write_text(render_matrices(name, benchmark), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STUDY.OUTPUT)
    parser.add_argument("--output", type=Path, help="Report directory. Defaults to ROOT/report.")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "report"
    build_report(root, output)


if __name__ == "__main__":
    main()

"""Audit the four full CRG Algorithmic trajectories and report their outcomes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from looplora.metrics import summarize_run
from looplora.report import _table


ORDER = "algorithmic"
DEPTH = 4
DEPTH_KEY = str(DEPTH)
SEED = 11
METHODS = {
    "looplora": ("looplora_spectral", "LoopLoRA"),
    "o_lora": ("o_lora", "O-LoRA"),
    "sd_lora": ("sd_lora", "SD-LoRA"),
    "inflora": ("inflora", "InfLoRA"),
}
TRAIN_COUNTS = ("train_examples", "updates", "tokens", "padded_tokens", "trainable_parameters",
                "adapter_state_tensor_bytes")
EXPOSURE_COUNTS = ("train_examples", "example_exposures", "updates", "tokens")


def score_row_metrics(scores):
    for task, point in scores.items():
        count, correct, valid = (point.get(field) for field in ("count", "correct", "format_valid"))
        score = point.get("score")
        if (any(type(value) is not int for value in (count, correct, valid)) or count < 1
                or not 0 <= correct <= valid <= count
                or type(score) not in (int, float) or score != correct / count):
            raise ValueError(f"Inconsistent CRG correctness or format counts for {task}.")
    count = sum(point["count"] for point in scores.values())
    correct = sum(point["correct"] for point in scores.values())
    valid = sum(point["format_valid"] for point in scores.values())
    return {
        "count": count, "correct": correct, "format_valid_count": valid,
        "pass_at_1_macro": mean(point["score"] for point in scores.values()),
        "pass_at_1_micro": correct / count,
        "format_valid_macro": mean(point["format_valid"] / point["count"] for point in scores.values()),
        "format_valid_micro": valid / count,
    }


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _audit_predictions(path, point, sample_identity, task, examples):
    from looplora.crg_scoring import score_crg_example
    from looplora.deferred import _sample_identity

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != point.get("predictions_sha256"):
        raise ValueError(f"Prediction SHA-256 mismatch in {path}.")
    records = json.loads(raw)
    if not isinstance(records, list) or any(
        not isinstance(record, dict) or not isinstance(record.get("id"), str)
        or not isinstance(record.get("prediction"), str)
        or record.get("finish_reason") not in ("stop", "length")
        or type(record.get("format_valid")) is not bool or type(record.get("correct")) is not bool
        or (record["correct"] and not record["format_valid"])
        for record in records
    ):
        raise ValueError(f"Invalid prediction records in {path}.")
    if _sample_identity(records) != sample_identity:
        raise ValueError(f"Prediction sample IDs or count differ from the manifest in {path}.")
    if any(sum(record[field] for record in records) != point[field] for field in ("correct", "format_valid")):
        raise ValueError(f"Prediction outcomes differ from aggregate counts in {path}.")
    for record, example in zip(records, examples, strict=True):
        rescored = score_crg_example(task, record["prediction"], example)
        if rescored != (record["format_valid"], record["correct"]):
            raise ValueError(f"Rescored CRG outcomes differ in {path} for sample {record['id']}.")
    return dict(Counter(record["finish_reason"] for record in records))


def _audit_score_row(root, directory, stage, scores, samples, examples):
    if not isinstance(scores, dict) or scores.keys() != samples.keys():
        raise ValueError(f"Incomplete or unexpected task coverage at stage {stage} in {directory}.")
    metrics = score_row_metrics(scores)
    verified = {}
    for task, sample in samples.items():
        point = scores[task]
        sample_identity = sample["count"], sample["ids_sha256"]
        if (point["count"], point.get("ids_sha256")) != sample_identity or "panel" in point:
            raise ValueError(f"Score sample IDs or count differ from the manifest for {task} at stage {stage} in {directory}.")
        path = directory / "predictions" / f"stage-{stage}-depth-{DEPTH}" / f"{task}.json"
        finish_reasons = _audit_predictions(path, point, sample_identity, task, examples[task])
        verified[task] = point | {"predictions_path": path.relative_to(root).as_posix(), "finish_reasons": finish_reasons}
    return verified, metrics


def _training_resources(steps, order, config, path):
    stages = {str(stage): task for stage, task in enumerate(order, start=1)}
    if steps.keys() != stages.keys():
        raise ValueError(f"Incomplete training stage coverage in {path}.")
    resources = {}
    for stage, task in stages.items():
        step = steps[stage]
        if step.get("task") != task or any(type(step.get(field)) is not int or step[field] < 0 for field in TRAIN_COUNTS):
            raise ValueError(f"Invalid task or training counts at stage {stage} in {path}.")
        examples = step["train_examples"]
        epochs = step["epochs"]
        batch = config.effective_batch
        expected_updates = config.epochs * ((examples + batch - 1) // batch)
        if (examples < 1 or step["updates"] != expected_updates or len(epochs) != config.epochs
                or [epoch["epoch"] for epoch in epochs] != list(range(1, config.epochs + 1))
                or any(type(epoch["target_tokens"]) is not int or epoch["target_tokens"] < 1 for epoch in epochs)
                or step["tokens"] != sum(epoch["target_tokens"] for epoch in epochs)
                or step["padded_tokens"] < step["tokens"]):
            raise ValueError(f"Inconsistent training exposures at stage {stage} in {path}.")
        seconds = step.get("seconds")
        peak = step.get("peak_bytes")
        if (type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0
                or (peak is not None and (type(peak) is not int or peak < 0))
                or (config.device.startswith("cuda") and peak is None)):
            raise ValueError(f"Invalid time or peak memory at stage {stage} in {path}.")
        resources[stage] = {field: step[field] for field in
                            ("task", *TRAIN_COUNTS, "epochs", "seconds", "peak_bytes", "calibration", "inflora")
                            if field in step}
        resources[stage]["example_exposures"] = examples * len(epochs)
        if "calibration" in step:
            resources[stage]["calibration_seconds"] = step["calibration"]["seconds"]
        if "inflora" in step:
            inflora = step["inflora"]
            resources[stage]["calibration_seconds"] = inflora["initialize_seconds"] + inflora["memory_seconds"]
    return resources


def _read_run(root, name, method, order, samples, examples, frozen, manifest_digest):
    from looplora.deferred import _read_json
    from looplora.reproduce import saved_settings
    from looplora.run import Config, dataset_hash, signature_for_evaluation

    directory = root / "train" / ORDER / name
    config_path = directory / "config.json"
    config = Config(**_read_json(config_path))
    config.validate()
    reference_meta = frozen["meta"]
    if (config.method != method or config.order != ORDER or config.model != "ouro" or config.seed != SEED
            or config.train_depth != DEPTH or tuple(config.depths) != (DEPTH,) or config.stage_limit
            or config.eval_split != "test" or config.eval_cap or config.panel_cap or config.eval_backend != "vllm"
            or not config.full_task_grid or not config.deferred_evaluation):
        raise ValueError(f"Expected the full depth-{DEPTH} CRG test recipe in {config_path}.")
    protocol = signature_for_evaluation(config, manifest_digest)
    if protocol != reference_meta["evaluation"]:
        raise ValueError(f"Evaluation protocol differs from the frozen reference in {config_path}.")

    training_path = directory / "training.json"
    training = _read_json(training_path)
    training_meta = training["meta"]
    settings = saved_settings(config)
    if (training["done"] != len(order) or training_meta["order"] != order
            or training_meta["config"] != settings or training_meta["evaluation"] != protocol
            or training["scores"] != frozen["scores"]):
        raise ValueError(f"Expected completed, matched CRG training in {training_path}.")
    resources = _training_resources(training["steps"], order, config, training_path)

    evaluator = reference_meta["evaluator"]
    expected_meta = {"config": settings, "evaluation": protocol, "evaluator": evaluator, "depth": DEPTH}
    scores = dict(frozen["scores"])
    matrix, stage_metrics, checkpoints, shards = {}, {}, {}, {}
    for stage in range(1, len(order) + 1):
        key = str(stage)
        path = directory / f"evaluation-{stage}-depth-{DEPTH}.json"
        shard = _read_json(path)
        meta = shard["_meta"]
        digest = meta.get("checkpoint_sha256")
        if (shard.keys() != {"_meta", DEPTH_KEY} or meta.get("stage") != stage or not _is_digest(digest)
                or any(meta.get(field) != value for field, value in expected_meta.items())):
            raise ValueError(f"Incompatible evaluation shard metadata in {path}.")
        row = shard[DEPTH_KEY]
        matrix[key], stage_metrics[key] = _audit_score_row(root, directory, stage, row, samples, examples)
        scores[key] = {DEPTH_KEY: row}
        checkpoints[key] = digest
        shards[key] = dataset_hash(path)

    result_path = directory / "results.json"
    result = _read_json(result_path)
    computed = summarize_run(scores, order, [DEPTH], DEPTH)
    if (result["scores"] != scores or result["steps"] != training["steps"]
            or result["meta"] != training_meta | {"evaluator": evaluator} or result["summary"] != computed):
        raise ValueError(f"Finalized results differ from verified evaluation shards or training in {result_path}.")
    continual = computed[DEPTH_KEY]
    metrics = stage_metrics[str(len(order))] | {
        "final_macro": continual["average"], "immediate": continual["immediate"], "tlg": continual["acquisition"],
        "bwt": continual["bwt"], "fwt": continual["forward_transfer"],
    }
    return {
        "metrics": metrics, "matrix": matrix, "stage_metrics": stage_metrics, "training": resources,
        "per_task": continual["per_task"],
        "artifacts": {
            "config_sha256": dataset_hash(config_path), "training_sha256": dataset_hash(training_path),
            "results_sha256": dataset_hash(result_path), "evaluation_shard_sha256": shards,
            "checkpoint_sha256": checkpoints,
        },
    }


def summarize(root):
    from looplora.crg_scoring import CRG_TASKS
    from looplora.deferred import _read_json, _sample_identity
    from looplora.run import dataset_hash, load_rows, verify_split_hash

    manifest_path = root / "data" / "manifest.json"
    manifest = _read_json(manifest_path)
    digest = dataset_hash(manifest_path)
    order = manifest["orders"].get(ORDER)
    if manifest.get("suite") != "crg" or order != list(CRG_TASKS):
        raise ValueError(f"Expected the official CRG Algorithmic task order in {manifest_path}.")
    samples = {task: manifest["tasks"][task]["splits"]["test"] for task in order}
    if any(type(sample.get("count")) is not int or sample["count"] < 1
           or not _is_digest(sample.get("ids_sha256")) or not _is_digest(sample.get("sha256"))
           for sample in samples.values()):
        raise ValueError(f"Missing test sample identities in {manifest_path}.")
    examples = {}
    for task, sample in samples.items():
        verify_split_hash(manifest_path, manifest, task, "test")
        rows = load_rows(manifest_path, task, "test")
        if _sample_identity(rows) != (sample["count"], sample["ids_sha256"]):
            raise ValueError(f"Test rows differ from the manifest for {task}.")
        examples[task] = rows

    frozen_path = root / "frozen-reference.json"
    frozen = _read_json(frozen_path)
    if (frozen["scores"].keys() != {"0"} or frozen["scores"]["0"].keys() != {DEPTH_KEY}
            or frozen["meta"]["evaluation"].get("manifest_sha256") != digest
            or frozen["meta"]["evaluator"].get("backend") != "vllm"):
        raise ValueError(f"Incompatible CRG frozen reference in {frozen_path}.")
    frozen_scores, frozen_metrics = _audit_score_row(root, root, 0, frozen["scores"]["0"][DEPTH_KEY], samples, examples)
    runs = {name: _read_run(root, name, method, order, samples, examples, frozen, digest)
            for name, (method, _) in METHODS.items()}
    exposure = {
        tuple(tuple(step[field] for field in EXPOSURE_COUNTS) for step in run["training"].values())
        for run in runs.values()
    }
    if len(exposure) != 1:
        raise ValueError("Training examples, updates or target-token exposures differ across CRG methods.")
    checkpoints = {item for run in runs.values() for item in run["artifacts"]["checkpoint_sha256"].values()}
    shards = len(runs) * len(order)
    if len(checkpoints) != shards:
        raise ValueError("Expected a distinct CRG checkpoint for each trained stage and method.")

    return {
        "version": 1, "order": order, "seed": SEED, "depth": DEPTH,
        "evaluation": frozen["meta"]["evaluation"], "evaluator": frozen["meta"]["evaluator"],
        "manifest_sha256": digest, "frozen_reference_sha256": dataset_hash(frozen_path),
        "samples": samples, "frozen": {"scores": frozen_scores, "metrics": frozen_metrics}, "methods": runs,
        "coverage": {"methods": len(runs), "stages_per_method": len(order), "trained_shards": shards,
                     "score_cells": (shards + 1) * len(order), "generations": (shards + 1) * frozen_metrics["count"]},
    }


def render_markdown(summary):
    def percent(value):
        return f"{100 * value:.2f}"

    order, runs = summary["order"], summary["methods"]
    frozen = summary["frozen"]
    comparison = []
    for name, run in runs.items():
        metrics = run["metrics"]
        comparison.append([
            METHODS[name][1], percent(metrics["final_macro"]), percent(metrics["immediate"]),
            f"{100 * metrics['tlg']:+.2f}", f"{100 * metrics['bwt']:+.2f}",
            f"{100 * metrics['fwt']:+.2f}", percent(metrics["format_valid_macro"]),
        ])
    lines = [
        "# SFT on CRG Algorithmic", "",
        f"Ouro-1.4B, seed {summary['seed']}, and four loops for training and inference. "
        f"The frozen reference and all {summary['coverage']['trained_shards']} trained stages use the same "
        f"{frozen['metrics']['count']:,} test items, with {summary['coverage']['generations']:,} greedy generations.", "",
        "Pass@1 and format validity are percentages averaged across tasks. Transfer and gain use percentage points. "
        "Immediate averages the score at each task’s own training stage. TLG averages the gain from one stage "
        "before each task to its training stage. BWT averages final minus immediate over the first nine tasks. "
        "FWT averages pre-training minus frozen scores over the last nine tasks.", "",
        *_table(["Method", "Final macro pass@1", "Immediate", "TLG", "BWT", "FWT", "Final format validity"], comparison),
        "", "## Frozen stage 0", "",
        f"Macro pass@1 is {percent(frozen['metrics']['pass_at_1_macro'])}% and macro format validity is "
        f"{percent(frozen['metrics']['format_valid_macro'])}%.", "",
        *_table(["Stage", *order], [["0", *(percent(frozen["scores"][task]["score"]) for task in order)]]),
        "", "## Pass@1 by training stage", "",
    ]
    for name, run in runs.items():
        rows = []
        for stage, trained in enumerate(order, start=1):
            scores = run["matrix"][str(stage)]
            cells = [percent(scores[task]["score"]) for task in order]
            cells[stage - 1] = f"**{cells[stage - 1]}**"
            rows.append([f"{stage} · {trained}", *cells])
        lines.extend([f"### {METHODS[name][1]}", "", *_table(["Stage · trained task", *order], rows), ""])
    lines.extend(["## Training and resources", "",
                  "Example exposures include all epochs. Padded tokens count the training batches, including padding. "
                  "State bytes include the adapters and continual-learning tensors stored after each stage. "
                  "Peak GiB is the stage’s peak allocated GPU memory. Optimization and calibration times are in seconds.", ""])
    resources = []
    for name, run in runs.items():
        for stage, row in run["training"].items():
            peak = row.get("peak_bytes")
            calibration = row.get("calibration_seconds")
            resources.append([
                METHODS[name][1], stage, f"{row['train_examples']:,}", f"{row['example_exposures']:,}",
                f"{row['updates']:,}", f"{row['tokens']:,}", f"{row['padded_tokens']:,}",
                f"{row['trainable_parameters']:,}", f"{row['adapter_state_tensor_bytes']:,}",
                f"{peak / 2**30:.2f}" if peak is not None else "—", f"{row['seconds']:.2f}",
                f"{calibration:.2f}" if calibration is not None else "—",
            ])
    lines.extend(_table(["Method", "Stage", "Train examples", "Example exposures", "Updates", "Target tokens",
                         "Padded tokens", "Trainable parameters", "State bytes", "Peak GiB", "Optimization s",
                         "Calibration s"], resources))
    return "\n".join(lines) + "\n"


def build_report(root, output=None):
    from looplora.run import write_json

    summary = summarize(root)
    output = output or root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Formal output containing the raw prediction files.")
    parser.add_argument("--output", type=Path, help="Report directory, defaulting to ROOT/report.")
    args = parser.parse_args()
    try:
        summary = build_report(args.root, args.output)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {summary['coverage']['trained_shards']} depth-{DEPTH} shards and the frozen reference.")


if __name__ == "__main__":
    main()

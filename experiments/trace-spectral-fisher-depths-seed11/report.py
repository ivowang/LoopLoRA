"""Verify and report TRACE hard spectral Fisher at readout depths 2, 3, and 4."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean

from looplora.data import ORDERS as TASK_ORDERS, _sha256 as file_sha256
from looplora.metrics import summarize_depth, summarize_run
from looplora.report import _table


ARCHIVE = Path(__file__).resolve().parent.parent / "trace-spectral-vllm-seed11"
ARCHIVE_SHA256 = "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282"
PREFLIGHT_HELPERS = {"trace-spectral-rank32-seed11/preflight.py", "trace-spectral-fisher-routing-seed11/preflight.py"}
ORDERS = ("order1", "order2")
TASKS = TASK_ORDERS["trace"]["order1"]
STAGES = tuple(str(stage) for stage in range(1, len(TASKS) + 1))
DEPTHS = (2, 3, 4)
ARCHIVED_DEPTHS = (2, 4)
DEPTH_KEYS = tuple(map(str, DEPTHS))
DEPTH_PAIRS = ((3, 2), (4, 3), (4, 2))
EVALUATION_OVERRIDES = {"depths": list(DEPTHS), "primary_depths": list(DEPTHS)}
PATH_OVERRIDES = ("manifest", "cache_dir", "run_dir", "frozen_reference")
LABELS = {"fisher234": "Fisher (2, 3, 4)", "fisher24": "Fisher (2, 4) replay"}
COMPARISON = "fisher234_minus_fisher24"
METRICS = {"average": "Final", "immediate": "Immediate", "bwt": "BWT"}
TRAINABLE_PARAMETERS = 1_573_248
COUNT_FIELDS = ("task", "updates", "tokens", "padded_tokens", "trainable_parameters", "adapter_state_tensor_bytes")
CALIBRATION_FIELDS = ("tokens", "tokens_by_depth", "rank")
SCHEDULE_FIELDS = ("warmup_updates", "ramp_updates", "hard_updates", "sigma_learning_rate")


def read_json(path, expected_sha256=None):
    data = path.read_bytes()
    if expected_sha256 is not None and sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch in {path}.")
    try:
        result = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}.") from error
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return result


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def source_directory(order):
    return f"reference/train/{order}/looplora"


def run_directory(order, method):
    mode = "train" if method == "fisher234" else "replay"
    return f"{mode}/{order}/{method}"


def archive_json(index, relative):
    return read_json(ARCHIVE / relative, index["files"][relative])


def read_preparation(root, index, archived_meta):
    path = root / "preparation.json"
    receipt = read_json(path)
    configs = {f"{run_directory(order, method)}/config.json" for order in ORDERS for method in LABELS}
    replays = {f"{run_directory(order, 'fisher24')}/{name}.json"
               for order in ORDERS for name in ("replay", "training")}
    templates = {order: index["files"][f"{source_directory(order)}/config.json"] for order in ORDERS}
    sources = {order: {f"{name}_sha256": index["files"][f"{source_directory(order)}/{name}.json"]
                       for name in ("results", "training")} for order in ORDERS}
    evaluator = archived_meta["evaluator"] | {"source_sha256": receipt["source_sha256"]}
    helpers = receipt["preflight_helpers_sha256"]
    digests = (*receipt["configs"].values(), *receipt["files"].values(), *helpers.values(),
               *(receipt[key] for key in ("source_sha256", "runner_sha256", "preflight_sha256")))
    if (receipt["version"] != 1 or receipt["archive_sha256"] != ARCHIVE_SHA256
            or receipt["manifest_sha256"] != index["manifest_sha256"] or receipt["templates"] != templates
            or receipt["replay_sources"] != sources or receipt["evaluator"] != evaluator
            or receipt["configs"].keys() != configs or receipt["files"].keys() != replays
            or helpers.keys() != PREFLIGHT_HELPERS
            or receipt["source_sha256"] == index["source_sha256"] or not all(map(is_digest, digests))):
        raise ValueError(f"Unexpected preparation receipt in {path}.")
    return receipt


def sample_identity(point):
    return {key: point[key] for key in ("count", "ids_sha256")}


def recorded_samples(archive_scores):
    full = {task: sample_identity(point) for task, point in archive_scores["4"].items()}
    panel = {task: sample_identity(point) for task, point in archive_scores["2"].items()}
    if (full.keys() != set(TASKS) or panel.keys() != set(TASKS)
            or sum(point["count"] for point in full.values()) != 7794
            or sum(point["count"] for point in panel.values()) != 1817
            or any(panel[task] != sample_identity(point.get("panel", point))
                   for task, point in archive_scores["4"].items())):
        raise ValueError("Unexpected full test or panel sample IDs in the locked archive.")
    return {"full": full, "panel": panel}


def validate_point(point, identity, location):
    if (not isinstance(point, dict) or type(point.get("score")) not in (int, float)
            or not math.isfinite(point["score"]) or not 0 <= point["score"] <= 1):
        raise ValueError(f"Invalid score in {location}.")
    if type(point.get("count")) is not int or any(point.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Mismatched sample IDs or count in {location}.")


def validate_grid(scores, samples, location, *, stages=("0", *STAGES)):
    if scores.keys() != set(stages):
        raise ValueError(f"Unexpected stage inventory in {location}.")
    for stage, depths in scores.items():
        if depths.keys() != set(DEPTH_KEYS):
            raise ValueError(f"Expected depths 2, 3, and 4 at stage {stage} in {location}.")
        for depth, points in depths.items():
            if points.keys() != set(TASKS):
                raise ValueError(f"Expected all eight tasks at stage {stage}, depth {depth} in {location}.")
            for task, point in points.items():
                cell = f"{location}, stage {stage}, depth {depth}, task {task}"
                full, panel = samples["full"][task], samples["panel"][task]
                validate_point(point, full, cell)
                if full != panel:
                    validate_point(point.get("panel"), panel, f"{cell}, panel")
                elif "panel" in point:
                    raise ValueError(f"Unexpected duplicate panel in {cell}.")


def read_frozen(root, archived_meta, receipt, samples):
    path = root / "frozen-reference.json"
    frozen = read_json(path)
    expected = {"evaluation": archived_meta["evaluation"] | EVALUATION_OVERRIDES,
                "evaluator": receipt["evaluator"]}
    if frozen["meta"] != expected:
        raise ValueError(f"Unexpected evaluator or evaluation settings in {path}.")
    validate_grid(frozen["scores"], samples, path, stages=("0",))
    for depth in DEPTH_KEYS:
        shard = root / f"frozen-depth-{depth}.json"
        if read_json(shard) != {"meta": expected, "scores": {"0": {depth: frozen["scores"]["0"][depth]}}}:
            raise ValueError(f"Frozen reference differs from frozen shard {shard}.")
    return frozen


def read_source_run(index, order, frozen):
    relative = source_directory(order)
    template = archive_json(index, f"{relative}/config.json")
    training = archive_json(index, f"{relative}/training.json")
    result = archive_json(index, f"{relative}/results.json")
    tasks = list(TASK_ORDERS["trace"][order])
    meta = training["meta"]
    if (template["order"] != order or template["method"] != "looplora_spectral" or template["rank"] != 8
            or template["train_depth"] != 4 or meta["order"] != tasks or meta["git"] != index["source_commit"]
            or meta["source_sha256"] != index["source_sha256"] or meta["evaluation"] != frozen["meta"]["evaluation"]
            or training["done"] != len(STAGES) or training["scores"] != frozen["scores"]
            or result["meta"] != meta | {"evaluator": frozen["meta"]["evaluator"]}
            or result["steps"] != training["steps"] or result["scores"]["0"] != training["scores"]["0"]):
        raise ValueError(f"Unexpected archived hard Fisher training provenance for {order}.")
    entries = index["fresh_checkpoints"][order]
    if entries.keys() != set(STAGES):
        raise ValueError(f"Missing archived checkpoint identities for {order}.")
    stages = {stage: {"file": f"stage-{stage}.pt", "sha256": entries[stage]["sha256"]} for stage in STAGES}
    if any(Path(entries[stage]["path"]).name != item["file"] or not is_digest(item["sha256"])
           for stage, item in stages.items()):
        raise ValueError(f"Invalid archived checkpoint identities for {order}.")
    return template, training, stages


def training_counts(steps):
    return {
        stage: {key: step[key] for key in COUNT_FIELDS} | {
            "epoch_target_tokens": [epoch["target_tokens"] for epoch in step["epochs"]],
            "calibration": {key: step["calibration"][key] for key in CALIBRATION_FIELDS},
            "spectral_schedule": {key: step["spectral"][key] for key in SCHEDULE_FIELDS},
        }
        for stage, step in steps.items()
    }


def verify_fresh_training(training, original, path):
    steps, reference = training_counts(training["steps"]), training_counts(original["steps"])
    for stage, counts in steps.items():
        expected = reference[stage]
        new_fisher, old_fisher = counts["calibration"], expected["calibration"]
        preserved = old_fisher["tokens"]
        if (preserved <= 0 or old_fisher["tokens_by_depth"] != {"2": preserved, "4": preserved}
                or new_fisher != old_fisher | {"tokens_by_depth": dict.fromkeys(DEPTH_KEYS, preserved)}):
            raise ValueError(f"Fisher calibration depth or target token count differs at stage {stage} in {path}.")
        if counts | {"calibration": old_fisher} != expected or counts["trainable_parameters"] != TRAINABLE_PARAMETERS:
            raise ValueError(f"Training budget, spectral schedule, or adapter size differs at stage {stage} in {path}.")


def verify_shards(directory, result, expected_stages):
    names = {f"evaluation-{stage}-depth-{depth}.json" for stage in STAGES for depth in DEPTH_KEYS}
    if {path.name for path in directory.glob("evaluation-*.json")} != names:
        raise ValueError(f"Unexpected evaluation shard inventory in {directory}.")
    metadata = {key: result["meta"][key] for key in ("config", "evaluation", "evaluator")}
    checkpoints, shards = {}, {}
    for stage in STAGES:
        checkpoint = expected_stages[stage]["sha256"] if expected_stages is not None else None
        weights = directory / f"stage-{stage}.pt"
        if checkpoint is None and weights.is_file():
            checkpoint = file_sha256(weights)
        shards[stage] = {}
        for depth in DEPTHS:
            depth_key = str(depth)
            path = directory / f"evaluation-{stage}-depth-{depth}.json"
            shard = read_json(path)
            digest = shard["_meta"].get("checkpoint_sha256")
            if not is_digest(digest) or (checkpoint is not None and digest != checkpoint):
                raise ValueError(f"Checkpoint SHA-256 mismatch in {path}.")
            checkpoint = digest
            expected_meta = metadata | {"stage": int(stage), "depth": depth, "checkpoint_sha256": digest}
            if shard != {"_meta": expected_meta, depth_key: result["scores"][stage][depth_key]}:
                raise ValueError(f"Results or provenance differ from the evaluation shard in {path}.")
            shards[stage][depth_key] = file_sha256(path)
        checkpoints[stage] = checkpoint
    return {"checkpoint_sha256": checkpoints, "evaluation_sha256": shards}


def read_run(root, order, method, receipt, frozen, samples, source):
    relative = run_directory(order, method)
    directory = root / relative
    fresh = method == "fisher234"
    template, original, source_stages = source
    config_path = directory / "config.json"
    config = read_json(config_path, receipt["configs"][f"{relative}/config.json"])
    paths = {key: config[key] for key in PATH_OVERRIDES}
    run_dir = Path(paths["run_dir"])
    fisher = {"spectral_fisher_depths": list(DEPTHS)} if fresh else {}
    updates = paths | EVALUATION_OVERRIDES | fisher
    canonical = dict(config)
    if not fresh and canonical.get("spectral_fisher_depths") == list(ARCHIVED_DEPTHS):
        del canonical["spectral_fisher_depths"]
    if (canonical != template | updates or not all(Path(name).is_absolute() for name in paths.values())
            or run_dir.parts[-3:] != Path(relative).parts
            or Path(paths["frozen_reference"]) != run_dir.parents[2] / "frozen-reference.json"):
        raise ValueError(f"Configuration differs from the locked hard Fisher recipe in {config_path}.")

    training_path = directory / "training.json"
    training = read_json(training_path, receipt["files"].get(f"{relative}/training.json"))
    meta, old_meta = training["meta"], original["meta"]
    expected_meta = old_meta | {"config": old_meta["config"] | updates, "evaluation": frozen["meta"]["evaluation"]}
    tasks = list(TASK_ORDERS["trace"][order])
    if (training["done"] != len(STAGES) or training["steps"].keys() != set(STAGES)
            or any(training["steps"][stage]["task"] != task for stage, task in zip(STAGES, tasks, strict=True))):
        raise ValueError(f"Expected completed training in official {order} task order in {training_path}.")

    replay_path = directory / "replay.json"
    if fresh:
        expected_meta.update(source_sha256=receipt["source_sha256"], torch=receipt["evaluator"]["torch_version"],
                             git=meta["git"], cuda_visible_devices=meta["cuda_visible_devices"])
        if (meta != expected_meta or not re.fullmatch(r"[a-f0-9]{40}", meta["git"])
                or training["scores"] != frozen["scores"] or replay_path.exists()):
            raise ValueError(f"Expected fresh training with the common frozen reference in {training_path}.")
        verify_fresh_training(training, original, training_path)
    else:
        replay = read_json(replay_path, receipt["files"][f"{relative}/replay.json"])
        expected_replay = {"directory": replay["directory"], "config": old_meta["config"],
                           "evaluation": old_meta["evaluation"], "stages": source_stages}
        if replay != expected_replay or not Path(replay["directory"]).is_absolute():
            raise ValueError(f"Replay source or checkpoints differ from the locked archive in {replay_path}.")
        expected_meta["replay_of"] = receipt["replay_sources"][order]["results_sha256"]
        if meta != expected_meta or training["scores"] or training["steps"] != original["steps"]:
            raise ValueError(f"Replay training record differs from the locked archive in {training_path}.")

    result_path = directory / "results.json"
    result = read_json(result_path)
    scores = result["scores"]
    if (result["meta"] != meta | {"evaluator": frozen["meta"]["evaluator"]}
            or result["steps"] != training["steps"] or scores["0"] != frozen["scores"]["0"]):
        raise ValueError(f"Results differ from the training record or common frozen reference in {result_path}.")
    validate_grid(scores, samples, result_path)
    if result["summary"] != summarize_run(scores, tasks, DEPTHS, template["train_depth"]):
        raise ValueError(f"Stored summary differs from the score grid in {result_path}.")

    artifacts = {f"{name}_sha256": file_sha256(directory / f"{name}.json")
                 for name in ("config", "training", "results")}
    if not fresh:
        artifacts["replay_sha256"] = receipt["files"][f"{relative}/replay.json"]
    return {
        "config": config, "training_git": meta["git"], "training_source_sha256": meta["source_sha256"],
        "training_counts": training_counts(result["steps"]), "views": score_views(result),
        "artifacts": artifacts | verify_shards(directory, result, None if fresh else source_stages),
    }


def score_views(result):
    scores, tasks = result["scores"], result["meta"]["order"]
    panels = {stage: {depth: {task: point.get("panel", point) for task, point in row.items()}
                      for depth, row in depths.items()} for stage, depths in scores.items()}
    views = {}
    for depth in DEPTH_KEYS:
        for cube, view, metrics in ((scores, depth, result["summary"][depth]),
                                    (panels, f"{depth}_panel", summarize_depth(panels, tasks, int(depth)))):
            views[view] = {"metrics": metrics,
                           "matrix": {stage: {task: cube[stage][depth][task]["score"] for task in TASKS}
                                      for stage in STAGES}}
    return views


def compare_views(left, right):
    changes = {stage: {task: score - right["matrix"][stage][task] for task, score in row.items()}
               for stage, row in left["matrix"].items()}
    left_metrics, right_metrics = left["metrics"], right["metrics"]
    return {metric: left_metrics[metric] - right_metrics[metric] for metric in METRICS} | {
        "final_by_task": changes[STAGES[-1]], "matrix": changes,
        "final_gain_over_frozen": ((left_metrics["average"] - left_metrics["frozen_average"])
                                   - (right_metrics["average"] - right_metrics["frozen_average"])),
    }


def order_metrics(runs):
    views = {method: run["views"] for method, run in runs.items()}
    depth_increments = {
        method: {f"{later}_minus_{earlier}": compare_views(entries[str(later)], entries[str(earlier)])
                 for later, earlier in DEPTH_PAIRS}
        for method, entries in views.items()
    }
    return {
        "metrics": {method: {view: data["metrics"] for view, data in entries.items()}
                    for method, entries in views.items()},
        "depth_increments": depth_increments,
        "comparisons": {COMPARISON: {view: compare_views(views["fisher234"][view], views["fisher24"][view])
                                     for view in views["fisher234"]}},
    }


def across_orders(orders):
    delta_keys = (*METRICS, "final_gain_over_frozen")
    section_keys = {"metrics": tuple(METRICS), "depth_increments": delta_keys, "comparisons": delta_keys}
    combined = {}
    for name, metric_keys in section_keys.items():
        first, second = (orders[order][name] for order in ORDERS)
        combined[name] = {
            method: {view: {key: mean((metrics[key], second[method][view][key])) for key in metric_keys}
                     for view, metrics in views.items()}
            for method, views in first.items()
        }
    return combined


def summarize(root):
    index = read_json(ARCHIVE / "artifacts.json", ARCHIVE_SHA256)
    archived_frozen_path = "reference/frozen-reference.json"
    archive_frozen = archive_json(index, archived_frozen_path)
    receipt = read_preparation(root, index, archive_frozen["meta"])
    samples = recorded_samples(archive_frozen["scores"]["0"])
    frozen = read_frozen(root, archive_frozen["meta"], receipt, samples)
    orders, fresh_hashes, replay_hashes, locations = {}, [], [], set()
    for order in ORDERS:
        source = read_source_run(index, order, archive_frozen)
        runs = {method: read_run(root, order, method, receipt, frozen, samples, source) for method in LABELS}
        for method, hashes in (("fisher234", fresh_hashes), ("fisher24", replay_hashes)):
            run = runs[method]
            hashes.extend(run["artifacts"]["checkpoint_sha256"].values())
            locations.add(tuple(run["config"][key] for key in ("manifest", "cache_dir", "frozen_reference")))
        orders[order] = {"task_order": list(TASK_ORDERS["trace"][order]), "runs": runs} | order_metrics(runs)
    if len(set(fresh_hashes)) != len(fresh_hashes) or set(fresh_hashes) & set(replay_hashes):
        raise ValueError("Expected distinct fresh checkpoint digests for all stages and both official orders.")
    if len(locations) != 1:
        raise ValueError("Expected a common manifest, cache, and frozen reference for all four runs.")

    run_count = len(ORDERS) * len(LABELS)
    shards = run_count * len(STAGES) * len(DEPTHS)
    return {
        "version": 1, "seed": index["seed"],
        "protocol": frozen["meta"] | {
            "samples": samples,
            "full_examples_per_depth": sum(point["count"] for point in samples["full"].values()),
            "panel_examples_per_depth": sum(point["count"] for point in samples["panel"].values()),
            "fisher_depths": {"fisher234": list(DEPTHS), "fisher24": list(ARCHIVED_DEPTHS)},
            "capacity": {"total_rank": 8, "components_per_band": 2, "band_count": 4,
                         "trainable_parameters": TRAINABLE_PARAMETERS},
            "coverage": {"runs": run_count, "fresh_runs": len(ORDERS), "replay_runs": len(ORDERS),
                         "stages_per_run": len(STAGES), "depth_shards": shards, "score_cells": shards * len(TASKS)},
        },
        "provenance": {
            "preparation": receipt, "preparation_sha256": file_sha256(root / "preparation.json"),
            "frozen_reference_sha256": file_sha256(root / "frozen-reference.json"),
            "frozen_shard_sha256": {depth: file_sha256(root / f"frozen-depth-{depth}.json") for depth in DEPTH_KEYS},
            "archived_frozen_reference_sha256": index["files"][archived_frozen_path],
        },
        "orders": orders,
        "across_orders": across_orders(orders),
    }


def percent(value, *, signed=False):
    return f"{100 * value:+.2f}" if signed else f"{100 * value:.2f}"


def metric_cells(values, *, signed=False):
    return [percent(values[key], signed=signed) for key in METRICS]


def render_summary(summary):
    protocol = summary["protocol"]
    version = protocol["evaluator"]["packages"]["vllm"]["version"]
    lines = [
        "# TRACE hard spectral Fisher readout depths", "",
        f"Frozen Ouro-1.4B, seed {summary['seed']}, both official eight-task orders, and one vLLM {version} protocol. "
        "Both trajectories use nominal rank 8, two components per band, and 1,573,248 trainable adapter parameters "
        "per stage. The treatment fits joint historical Fisher at readout depths 2, 3, and 4. The control replays "
        "the archived hard spectral checkpoints fit with Fisher at depths 2 and 4.", "",
        f"Every checkpoint is scored at depths 2, 3, and 4 on the same {protocol['full_examples_per_depth']:,} "
        "held-out examples per depth. The JSON also provides scores on the locked "
        f"{protocol['panel_examples_per_depth']:,}-example panel.", "",
        "Final is the task macro-average at stage 8. Immediate averages scores after each task's own training stage. "
        "Backward transfer (BWT) averages final minus immediate scores over the first seven tasks. Scores use "
        "percentages. Differences use percentage points.", "",
    ]
    sections = [("Mean across both orders", summary["across_orders"])]
    sections.extend((f"Official order {order[-1]}", summary["orders"][order]) for order in ORDERS)
    delta_labels = ["Δ Final", "Δ Immediate", "Δ BWT"]
    for heading, section in sections:
        metric_rows = [
            [depth, label, *metric_cells(section["metrics"][method][depth])]
            for depth in DEPTH_KEYS for method, label in LABELS.items()
        ]
        comparisons = section["comparisons"][COMPARISON]
        comparison_rows = [[depth, *metric_cells(comparisons[depth], signed=True)] for depth in DEPTH_KEYS]
        depth_rows = []
        for later, earlier in DEPTH_PAIRS:
            for method, label in LABELS.items():
                delta = section["depth_increments"][method][f"{later}_minus_{earlier}"]
                depth_rows.append([f"{later} − {earlier}", label, *metric_cells(delta, signed=True),
                                   percent(delta["final_gain_over_frozen"], signed=True)])
        lines.extend([f"## {heading}", "", *_table(["Inference depth", "Method", *METRICS.values()], metric_rows), ""])
        lines.extend(["### Fisher (2, 3, 4) minus Fisher (2, 4) replay", "",
                      *_table(["Inference depth", *delta_labels], comparison_rows), ""])
        lines.extend(["### Inference depth increments on the same full test samples", "",
                      *_table(["Inference depth change", "Method", *delta_labels, "Δ final gain over frozen"],
                              depth_rows), ""])
    return "\n".join(lines)


def render_matrices(order, section):
    lines = [f"# TRACE full-test score matrices for official order {order[-1]}", "",
             "Scores are percentages. Columns follow official order 1. The training task is bold in each row.", ""]
    for depth in DEPTH_KEYS:
        lines.extend([f"## Inference depth {depth}", ""])
        for method, label in LABELS.items():
            matrix = section["runs"][method]["views"][depth]["matrix"]
            rows = []
            for stage, trained in zip(STAGES, section["task_order"], strict=True):
                cells = [percent(matrix[stage][task]) for task in TASKS]
                position = TASKS.index(trained)
                cells[position] = f"**{cells[position]}**"
                rows.append([f"{stage} · {trained}", *cells])
            lines.extend([f"### {label}", "", *_table(["Stage and training task", *TASKS], rows), ""])
    return "\n".join(lines)


def write_report(output, summary):
    documents = {
        "summary.json": json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        "summary.md": render_summary(summary),
    } | {f"{order}-matrices.md": render_matrices(order, section) for order, section in summary["orders"].items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, text in documents.items():
        path = output / name
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"Existing report differs at {path}.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Formal run directory or copy of its JSON artifacts.")
    parser.add_argument("--output", type=Path, help="Report directory, defaulting to ROOT/report.")
    args = parser.parse_args()
    output = args.output or args.root / "report"
    try:
        write_report(output, summarize(args.root))
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()

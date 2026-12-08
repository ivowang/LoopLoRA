"""Verify and report the full TRACE joint-Fisher routing comparison."""

import argparse
from pathlib import Path
import re
from statistics import mean

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _read_json, _validate_point
from looplora.metrics import summarize_depth, summarize_run
from looplora.reproduce import require_digest, saved_settings, write_if_unset
from looplora.run import Config, dataset_hash, signature_for_evaluation
from looplora.spectral_experiments import config_bytes
from looplora.training import METHODS


ARCHIVE = Path(__file__).resolve().parent.parent / "trace-spectral-vllm-seed11"
ARCHIVE_SHA256 = "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282"
ORDERS = ("order1", "order2")
STAGES = tuple(str(stage) for stage in range(1, 9))
DEPTHS = (2, 4)
ARMS = {"learned": "looplora_spectral_learned", "gain": "looplora_spectral_gain"}
LABELS = {"learned": "Learned component routing", "gain": "Scalar gain",
          "hard": "Archived hard Fisher", "inflora": "Archived static InfLoRA"}
VIEWS = {"2": "Depth 2, paired panel", "4": "Depth 4, full test", "4_panel": "Depth 4, paired panel"}
METRICS = {"average": "Final", "immediate": "Immediate", "bwt": "BWT"}
COMPARISONS = (
    ("learned", "gain"), ("learned", "hard"), ("gain", "hard"), ("learned", "inflora"), ("gain", "inflora"),
)
WORK_COUNTS = ("task", "updates", "tokens", "padded_tokens")
CALIBRATION_COUNTS = ("tokens", "tokens_by_depth", "rank")
PROFILE_SETTINGS = {"spectral_ramp": 0., "spectral_sigma_lr_scale": 2.5, "spectral_route_lr": .01}
PATH_SETTINGS = ("manifest", "cache_dir", "run_dir", "frozen_reference")


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def hard_directory(order):
    return f"reference/train/{order}/looplora"


def archive_file(index, relative):
    return require_digest(ARCHIVE / relative, index["files"][relative])


def read_preparation(root, index):
    path = root / "preparation.json"
    receipt = _read_json(path)
    config_paths = {f"train/{order}/{arm}/config.json" for order in ORDERS for arm in ARMS}
    templates = {order: index["files"][f"{hard_directory(order)}/config.json"] for order in ORDERS}
    if (receipt["version"] != 1 or receipt["archive_sha256"] != ARCHIVE_SHA256
            or receipt["manifest_sha256"] != index["manifest_sha256"] or receipt["templates"] != templates
            or receipt["configs"].keys() != config_paths
            or not all(is_digest(digest) for digest in receipt["configs"].values())
            or not all(is_digest(receipt[key]) for key in ("source_sha256", "runner_sha256", "preflight_sha256"))):
        raise ValueError(f"Unexpected formal preparation receipt in {path}.")
    return receipt


def sample_identity(point):
    return point["count"], point["ids_sha256"]


def validate_grid(scores, tasks, reference, location, *, stages=("0", *STAGES)):
    if scores.keys() != set(stages):
        raise ValueError(f"Unexpected stage inventory in {location}.")
    for stage, depths in scores.items():
        if depths.keys() != {"2", "4"}:
            raise ValueError(f"Expected depths 2 and 4 at stage {stage} in {location}.")
        for depth, points in depths.items():
            if points.keys() != set(tasks):
                raise ValueError(f"Expected all eight tasks at stage {stage}, depth {depth} in {location}.")
            for task, point in points.items():
                cell = f"{location}, stage {stage}, depth {depth}, task {task}"
                expected = reference[depth][task]
                _validate_point(point, sample_identity(expected), cell)
                if ("panel" in expected) != ("panel" in point):
                    raise ValueError(f"Unexpected paired panel coverage in {cell}.")
                if depth == "4":
                    panel = point.get("panel", point)
                    _validate_point(panel, sample_identity(depths["2"][task]), f"{cell}, paired panel")


def read_frozen(root, receipt, archive):
    path = root / "frozen-reference.json"
    frozen = _read_json(path)
    evaluator = archive["meta"]["evaluator"] | {"source_sha256": receipt["source_sha256"]}
    if frozen["meta"] != archive["meta"] | {"evaluator": evaluator}:
        raise ValueError(f"Frozen reference evaluator or protocol differs from the locked archive in {path}.")
    validate_grid(frozen["scores"], TASK_ORDERS["trace"]["order1"], archive["scores"]["0"], path, stages=("0",))
    return frozen


def verify_shards(directory, result, *, index=None, archived_directory=None, expected_checkpoints=None):
    names = {f"evaluation-{stage}-depth-{depth}.json" for stage in STAGES for depth in DEPTHS}
    if {path.name for path in directory.glob("evaluation-*.json")} != names:
        raise ValueError(f"Unexpected depth-shard inventory in {directory}.")
    metadata = {key: result["meta"][key] for key in ("config", "evaluation", "evaluator")}
    checkpoints, shards = {}, {}
    for stage in STAGES:
        checkpoint = None if expected_checkpoints is None else expected_checkpoints[stage]["sha256"]
        shards[stage] = {}
        for depth in DEPTHS:
            depth_key = str(depth)
            name = f"evaluation-{stage}-depth-{depth}.json"
            path = directory / name if index is None else archive_file(index, f"{archived_directory}/{name}")
            payload = _read_json(path)
            digest = payload["_meta"].get("checkpoint_sha256")
            if not is_digest(digest) or (checkpoint is not None and digest != checkpoint):
                raise ValueError(f"Checkpoint SHA-256 mismatch in {path}.")
            checkpoint = digest
            expected_meta = metadata | {"stage": int(stage), "depth": depth, "checkpoint_sha256": checkpoint}
            if payload != {"_meta": expected_meta, depth_key: result["scores"][stage][depth_key]}:
                raise ValueError(f"Results or provenance differ from the depth shard in {path}.")
            shards[stage][depth_key] = dataset_hash(path)
        checkpoints[stage] = checkpoint
    return {"checkpoint_sha256": checkpoints, "evaluation_sha256": shards}


def verify_result(result, config, frozen, archive, path):
    tasks = list(TASK_ORDERS["trace"][config.order])
    meta, scores = result["meta"], result["scores"]
    if (meta["config"] != saved_settings(config) or meta["order"] != tasks
            or any(meta[key] != frozen["meta"][key] for key in ("evaluation", "evaluator"))
            or scores["0"] != frozen["scores"]["0"] or result["steps"].keys() != set(STAGES)
            or any(result["steps"][stage]["task"] != task for stage, task in zip(STAGES, tasks, strict=True))):
        raise ValueError(f"Unexpected run settings, order, evaluator, or frozen scores in {path}.")
    validate_grid(scores, tasks, archive["scores"]["0"], path)
    if result["summary"] != summarize_run(scores, tasks, config.depths, config.train_depth):
        raise ValueError(f"Stored summary differs from the score grid in {path}.")


def read_archived_run(index, archive, order, method):
    relative = hard_directory(order) if method == "hard" else f"reference/replay/{order}/inflora"
    config_path = archive_file(index, f"{relative}/config.json")
    result_path = archive_file(index, f"{relative}/results.json")
    training_path = archive_file(index, f"{relative}/training.json")
    config_data = _read_json(config_path)
    config, result = Config(**config_data), _read_json(result_path)
    verify_result(result, config, archive, archive, result_path)
    training = _read_json(training_path)
    if training["steps"] != result["steps"]:
        raise ValueError(f"Archived training record differs from {result_path}.")
    expected = (index["fresh_checkpoints"][order] if method == "hard"
                else _read_json(archive_file(index, f"{relative}/replay.json"))["stages"])
    shards = verify_shards(config_path.parent, result, index=index, archived_directory=relative,
                           expected_checkpoints=expected)
    return config_data, result, shards


def work_counts(steps, *, fisher):
    counts = {}
    for stage, step in steps.items():
        counts[stage] = {key: step[key] for key in WORK_COUNTS}
        if fisher:
            counts[stage]["calibration"] = {key: step["calibration"][key] for key in CALIBRATION_COUNTS}
    return counts


def verify_training(training, config, arm, signature, frozen, hard, receipt, path):
    method = METHODS[config.method]
    meta, steps = training["meta"], training["steps"]
    expected_meta = {
        "config": saved_settings(config), "evaluation": signature, "method_recipe": method.recipe,
        "order": hard["meta"]["order"], "source_sha256": receipt["source_sha256"],
        "train_model_revision": signature["model_revision"], "torch": frozen["meta"]["evaluator"]["torch_version"],
    }
    if (training["done"] != len(STAGES) or steps.keys() != set(STAGES)
            or any(meta.get(key) != value for key, value in expected_meta.items())
            or training["scores"] != frozen["scores"]
            or {"initial_source_sha256", "replay_of", "evaluator"} & meta.keys()
            or path.with_name("replay.json").exists()):
        raise ValueError(f"Expected completed fresh training on the formal protocol in {path}.")
    if work_counts(steps, fisher=True) != work_counts(hard["steps"], fisher=True):
        raise ValueError(f"Training or calibration counts differ from the locked hard Fisher run in {path}.")
    for stage, step in steps.items():
        warm = hard["steps"][stage]["spectral"]["warmup_updates"]
        expected_schedule = {"routing": arm, "warmup_updates": warm, "ramp_updates": 0,
                             "profile_updates": step["updates"] - warm, "route_learning_rate": config.spectral_route_lr,
                             "sigma_learning_rate": config.learning_rate * config.spectral_sigma_lr_scale}
        if any(step["spectral"].get(key) != value for key, value in expected_schedule.items()):
            raise ValueError(f"Routing or optimization schedule differs at stage {stage} in {path}.")


def read_fresh_run(root, receipt, frozen, archive, order, arm, template, hard):
    relative = f"train/{order}/{arm}/config.json"
    path = require_digest(root / relative, receipt["configs"][relative])
    config_data = _read_json(path)
    config = Config(**config_data)
    expected = template | PROFILE_SETTINGS | {"method": ARMS[arm]}
    expected.update({key: config_data[key] for key in PATH_SETTINGS})
    if config_bytes(config_data) != config_bytes(expected) or config.order != order:
        raise ValueError(f"Configuration differs from the locked formal recipe in {path}.")
    config.validate()
    run_dir = Path(config.run_dir)
    if (not run_dir.is_absolute() or run_dir.parts[-3:] != ("train", order, arm)
            or Path(config.frozen_reference) != run_dir.parents[2] / "frozen-reference.json"):
        raise ValueError(f"Expected the arm's run directory and shared frozen-reference path in {path}.")
    signature = signature_for_evaluation(config, receipt["manifest_sha256"])
    if signature != frozen["meta"]["evaluation"]:
        raise ValueError(f"Evaluation signature differs from the frozen protocol in {path}.")

    training_path = path.with_name("training.json")
    training = _read_json(training_path)
    verify_training(training, config, arm, signature, frozen, hard, receipt, training_path)
    result_path = path.with_name("results.json")
    result = _read_json(result_path)
    verify_result(result, config, frozen, archive, result_path)
    if (result["meta"] != training["meta"] | {"evaluator": frozen["meta"]["evaluator"]}
            or result["steps"] != training["steps"]):
        raise ValueError(f"Results differ from the completed training record in {result_path}.")
    return config_data, result, verify_shards(path.parent, result)


def score_views(result):
    scores = result["scores"]
    panel = {stage: {"4": {task: point.get("panel", point) for task, point in depths["4"].items()}}
             for stage, depths in scores.items()}
    paired = summarize_depth(panel, result["meta"]["order"], 4)
    return {
        view: {"metrics": paired if view == "4_panel" else result["summary"][view],
               "matrix": {stage: {task: point["score"] for task, point in cube[stage][depth].items()}
                          for stage in STAGES}}
        for view, cube, depth in (("2", scores, "2"), ("4", scores, "4"), ("4_panel", panel, "4"))
    }


def metric_difference(left, right):
    return {metric: left[metric] - right[metric] for metric in METRICS}


def compare_views(left, right):
    left_scores, right_scores = left["matrix"], right["matrix"]
    changes = {stage: {task: score - right_scores[stage][task] for task, score in row.items()}
               for stage, row in left_scores.items()}
    differences = [delta for row in changes.values() for delta in row.values()]
    return metric_difference(left["metrics"], right["metrics"]) | {
        "final_by_task": changes[STAGES[-1]],
        "compared_score_cells": len(differences),
        "changed_score_cells": sum(delta != 0 for delta in differences),
        "max_absolute_score_delta": max(map(abs, differences)),
    }


def report_run(config, result, shards, directory, *, fisher):
    views = score_views(result)
    deep, shallow = views["4_panel"], views["2"]
    paired_gain = compare_views(deep, shallow)
    paired_gain["final_gain_over_frozen"] = paired_gain["average"] - (
        deep["metrics"]["frozen_average"] - shallow["metrics"]["frozen_average"]
    )
    return {
        "config": config, "training_git": result["meta"]["git"], "training_source_sha256": result["meta"]["source_sha256"],
        "artifacts": {f"{name}_sha256": dataset_hash(directory / f"{name}.json")
                      for name in ("config", "training", "results")} | shards,
        "training_counts": work_counts(result["steps"], fisher=fisher),
        "adapter_size_by_stage": {
            stage: {key: step[key] for key in ("trainable_parameters", "adapter_state_tensor_bytes")}
            for stage, step in result["steps"].items()
        },
        "views": views,
        "depth_4_minus_2_paired": paired_gain,
    }


def mean_metrics(values, keys=METRICS):
    return {metric: mean(value[metric] for value in values) for metric in keys}


def across_orders(orders):
    runs = [order["arms"] | order["references"] for order in orders.values()]
    comparisons = {
        name: {view: mean_metrics([order["comparisons"][name][view] for order in orders.values()])
               for view in VIEWS}
        for name in orders[ORDERS[0]]["comparisons"]
    }
    return {
        "metrics": {
            method: {view: mean_metrics([run[method]["views"][view]["metrics"] for run in runs]) for view in VIEWS}
            for method in LABELS
        },
        "depth_4_minus_2_paired": {
            method: mean_metrics([run[method]["depth_4_minus_2_paired"] for run in runs],
                                 (*METRICS, "final_gain_over_frozen"))
            for method in LABELS
        },
        "comparisons": comparisons,
    }


def summarize(root):
    index = _read_json(require_digest(ARCHIVE / "artifacts.json", ARCHIVE_SHA256))
    receipt = read_preparation(root, index)
    archived_path = archive_file(index, "reference/frozen-reference.json")
    archive = _read_json(archived_path)
    frozen = read_frozen(root, receipt, archive)
    orders, checkpoints, frozen_paths = {}, set(), set()
    for order in ORDERS:
        hard_config, hard, hard_shards = read_archived_run(index, archive, order, "hard")
        inf_config, inf, inf_shards = read_archived_run(index, archive, order, "inflora")
        references = {
            "hard": report_run(hard_config, hard, hard_shards, ARCHIVE / hard_directory(order), fisher=True),
            "inflora": report_run(inf_config, inf, inf_shards, ARCHIVE / f"reference/replay/{order}/inflora", fisher=False),
        }
        arms = {}
        for arm in ARMS:
            config, result, shards = read_fresh_run(root, receipt, frozen, archive, order, arm, hard_config, hard)
            frozen_paths.add(config["frozen_reference"])
            checkpoints.update(shards["checkpoint_sha256"].values())
            arms[arm] = report_run(config, result, shards, root / "train" / order / arm, fisher=True)
        runs = arms | references
        orders[order] = {
            "task_order": hard["meta"]["order"], "arms": arms, "references": references,
            "comparisons": {f"{left}_minus_{right}": {
                view: compare_views(runs[left]["views"][view], runs[right]["views"][view]) for view in VIEWS
            } for left, right in COMPARISONS},
        }
    run_count = len(ORDERS) * len(ARMS)
    archived_checkpoints = {digest for order in orders.values() for run in order["references"].values()
                            for digest in run["artifacts"]["checkpoint_sha256"].values()}
    if len(checkpoints) != run_count * len(STAGES) or checkpoints & archived_checkpoints:
        raise ValueError("Expected distinct fresh checkpoint digests for all training stages and arms.")
    if len(frozen_paths) != 1:
        raise ValueError("The four fresh runs must point to the same frozen-reference path.")

    frozen_scores = frozen["scores"]["0"]
    task_count = len(frozen_scores["2"])
    samples = {
        depth: {task: {key: point[key] for key in ("count", "ids_sha256")} for task, point in row.items()}
        for depth, row in frozen_scores.items()
    }
    return {
        "version": 1, "seed": index["seed"],
        "protocol": {
            "evaluation": frozen["meta"]["evaluation"], "evaluator": frozen["meta"]["evaluator"],
            "samples": samples, "backend_version": index["evaluator"]["version"],
            "coverage": {"runs": run_count, "stages_per_run": len(STAGES),
                         "depth_shards": run_count * len(STAGES) * len(DEPTHS),
                         "score_cells": run_count * len(STAGES) * len(DEPTHS) * task_count,
                         "depth_4_paired_cells": run_count * len(STAGES) * task_count},
        },
        "provenance": {
            "preparation_sha256": dataset_hash(root / "preparation.json"), "preparation": receipt,
            "frozen_reference_sha256": dataset_hash(root / "frozen-reference.json"),
            "archived_frozen_reference_sha256": dataset_hash(archived_path),
        },
        "orders": orders,
        "across_orders": across_orders(orders),
    }


def percent(value, *, signed=False):
    return f"{100 * value:+.2f}" if signed else f"{100 * value:.2f}"


def table_row(cells):
    return "| " + " | ".join(cells) + " |"


def table_header(labels, text_columns):
    return [table_row(labels), table_row(["---"] * text_columns + ["---:"] * (len(labels) - text_columns))]


def metric_cells(values, *, signed=False):
    return [percent(values[key], signed=signed) for key in METRICS]


def render_summary(summary):
    version = summary["protocol"]["backend_version"]
    lines = [
        "# TRACE joint-Fisher spectral routing", "",
        f"Ouro-1.4B, seed {summary['seed']}, both official eight-task orders, and vLLM {version}. "
        "Learned component routing and scalar gain use rank 8, joint historical Fisher, the same training budget, "
        "and one frozen Ouro reference. At inference the hard Fisher reference uses two components per loop, "
        "while the two fresh arms can use all eight. The archived hard Fisher run uses a 5× amplitude "
        "learning-rate scale and a 10% ramp. The two fresh arms use a 2.5× scale and zero ramp. "
        "The static InfLoRA scores come from the archived vLLM replay.", "",
        "Final is the eight-task mean at stage 8. Immediate is the mean after each task's own training stage. "
        "Backward transfer (BWT) averages final minus immediate scores over the first seven tasks. "
        "Scores are percentages and differences are percentage points. The paired panels use the same sample IDs "
        "at both depths.", "",
    ]
    sections = [("Mean across both orders", summary["across_orders"])]
    for name in ORDERS:
        order = summary["orders"][name]
        runs = order["arms"] | order["references"]
        sections.append((f"Official order {name[-1]}", {
            "metrics": {method: {view: run["views"][view]["metrics"] for view in VIEWS} for method, run in runs.items()},
            "depth_4_minus_2_paired": {method: run["depth_4_minus_2_paired"] for method, run in runs.items()},
            "comparisons": order["comparisons"],
        }))

    delta_labels = ["Δ final", "Δ immediate", "Δ BWT"]
    for heading, section in sections:
        lines.extend([f"## {heading}", "",
                      *table_header(["Evaluation", "Method", *METRICS.values()], 2)])
        for view, label in VIEWS.items():
            for method, method_label in LABELS.items():
                lines.append(table_row([label, method_label, *metric_cells(section["metrics"][method][view])]))
        lines.extend(["", "### Depth 4 minus depth 2 on paired samples", "",
                      *table_header(["Method", *delta_labels, "Δ final gain over frozen"], 1)])
        for method, label in LABELS.items():
            delta = section["depth_4_minus_2_paired"][method]
            lines.append(table_row([label, *metric_cells(delta, signed=True),
                                    percent(delta["final_gain_over_frozen"], signed=True)]))
        lines.extend(["", "### Method differences", "",
                      *table_header(["Evaluation", "Comparison", *delta_labels], 2)])
        for view, label in VIEWS.items():
            for left, right in COMPARISONS:
                delta = section["comparisons"][f"{left}_minus_{right}"][view]
                lines.append(table_row([label, f"{LABELS[left]} − {LABELS[right]}", *metric_cells(delta, signed=True)]))
        lines.append("")
    return "\n".join(lines)


def render_matrices(order, summary):
    columns = TASK_ORDERS["trace"]["order1"]
    runs = summary["arms"] | {"hard": summary["references"]["hard"]}
    lines = [f"# TRACE score matrices for official order {order[-1]}", "",
             "Rows show scores after each training stage in percentages. Columns follow official order 1. "
             "The task trained at each stage is highlighted in bold.", ""]
    for view, label in VIEWS.items():
        lines.extend([f"## {label}", ""])
        for method, run in runs.items():
            lines.extend([f"### {LABELS[method]}", "", *table_header(["Stage and training task", *columns], 1)])
            matrix = run["views"][view]["matrix"]
            for stage, task in zip(STAGES, summary["task_order"], strict=True):
                row = [percent(matrix[stage][column]) for column in columns]
                index = columns.index(task)
                row[index] = f"**{row[index]}**"
                lines.append(table_row([f"{stage} · {task}", *row]))
            lines.append("")
    return "\n".join(lines)


def write_markdown(path, content):
    if path.is_file():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing report differs at {path}.")
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Formal run directory or a copy of its JSON artifacts.")
    parser.add_argument("--output", type=Path, help="Report directory, defaulting to ROOT/report.")
    args = parser.parse_args()
    output = args.output or args.root / "report"
    try:
        summary = summarize(args.root)
        output.mkdir(parents=True, exist_ok=True)
        write_if_unset(output / "summary.json", summary)
        write_markdown(output / "summary.md", render_summary(summary))
        for order, runs in summary["orders"].items():
            write_markdown(output / f"{order}-matrices.md", render_matrices(order, runs))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()

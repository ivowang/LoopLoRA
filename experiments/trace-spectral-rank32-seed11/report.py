"""Verify and report the hard spectral rank-32 TRACE replication from JSON artifacts."""

import argparse
from importlib import import_module
from math import isfinite
from pathlib import Path

from looplora.deferred import _read_json
from looplora.reproduce import require_digest, saved_settings, write_if_unset
from looplora.run import Config, dataset_hash, signature_for_evaluation
from looplora.spectral_experiments import config_bytes
from looplora.training import METHODS


routing = import_module("experiments.trace-spectral-fisher-routing-seed11.report")
ORDERS, STAGES, DEPTHS = routing.ORDERS, routing.STAGES, routing.DEPTHS
VIEWS, METRICS = routing.VIEWS, routing.METRICS
fisher_archive = Path(routing.__file__).resolve().parent
FISHER_ARCHIVE_SHA256 = "bbb1f26c828c739288ace2fc4d07685fa0b573ffbf67a005d71bfea5511ea995"
FROZEN = "reference/frozen-reference.json"
RANK = 32
LABELS = {"rank32": "Hard Fisher rank 32", "hard": "Hard Fisher rank 8", "static_inflora": "Static InfLoRA"}
COMPARISONS = ("hard", "static_inflora")
FP32_BYTES = 4


def run_directory(order):
    return f"train/{order}/rank32"


def verify_receipt(root):
    index = _read_json(require_digest(routing.ARCHIVE / "artifacts.json", routing.ARCHIVE_SHA256))
    fisher_index = _read_json(require_digest(fisher_archive / "artifacts.json", FISHER_ARCHIVE_SHA256))
    frozen_digest = fisher_index["files"][FROZEN]
    require_digest(fisher_archive / FROZEN, frozen_digest)
    path = root / "preparation.json"
    receipt = _read_json(path)
    expected = {
        "version": 1,
        "source_sha256": fisher_index["source_sha256"],
        "manifest_sha256": index["manifest_sha256"],
        "archive_sha256": routing.ARCHIVE_SHA256,
        "frozen_archive_sha256": FISHER_ARCHIVE_SHA256,
        "frozen_reference_sha256": frozen_digest,
        "templates": {order: index["files"][f"{routing.hard_directory(order)}/config.json"] for order in ORDERS},
    }
    fingerprints = ("runner_sha256", "preflight_sha256")
    if (receipt.keys() != expected.keys() | {"configs", *fingerprints}
            or any(receipt[key] != value for key, value in expected.items())
            or receipt["configs"].keys() != {f"{run_directory(order)}/config.json" for order in ORDERS}
            or not all(routing.is_digest(receipt[key]) for key in fingerprints)
            or not all(routing.is_digest(digest) for digest in receipt["configs"].values())):
        raise ValueError(f"Unexpected formal preparation receipt in {path}.")
    require_digest(root / "frozen-reference.json", frozen_digest)
    archive = _read_json(routing.archive_file(index, FROZEN))
    frozen = routing.read_frozen(root, receipt, archive)
    return receipt, index, fisher_index, archive, frozen


def nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def verify_training(directory, training, config, signature, frozen, hard, receipt):
    meta, steps = training["meta"], training["steps"]
    path = directory / "training.json"
    started_path = directory / "started.json"
    started = _read_json(started_path)
    expected_meta = {
        "config": saved_settings(config), "evaluation": signature, "method_recipe": METHODS[config.method].recipe,
        "order": hard["meta"]["order"], "source_sha256": receipt["source_sha256"],
        "train_model_revision": signature["model_revision"], "torch": frozen["meta"]["evaluator"]["torch_version"],
    }
    # A resumed process may have a different visible GPU or Git commit with identical runtime sources.
    for record, location in ((started, started_path), (meta, path)):
        if {key: value for key, value in record.items() if key not in {"git", "cuda_visible_devices"}} != expected_meta:
            raise ValueError(f"Unexpected fresh training provenance in {location}.")
    if (training["done"] != len(STAGES) or steps.keys() != set(STAGES)
            or training["scores"] != frozen["scores"] or directory.joinpath("replay.json").exists()):
        raise ValueError(f"Expected completed fresh training with the locked frozen reference in {path}.")
    if routing.work_counts(steps, fisher=True) != routing.work_counts(hard["steps"], fisher=True):
        raise ValueError(f"Training or calibration counts differ from hard Fisher rank 8 in {path}.")

    diagnostics = {}
    rank_multiplier = config.rank // hard["meta"]["config"]["rank"]
    for stage, step in steps.items():
        reference = hard["steps"][stage]
        location = f"stage {stage} in {path}"
        total = step["updates"]
        warm = max(1, min(total - 1, round(total * config.spectral_warmup)))
        ramp = min(total - warm - 1, max(1, round(total * config.spectral_ramp)))
        schedule = {"warmup_updates": warm, "ramp_updates": ramp, "hard_updates": total - warm - ramp,
                    "sigma_learning_rate": config.learning_rate * config.spectral_sigma_lr_scale}
        spectral = step["spectral"]
        norms = spectral["phase_norms"]
        if (schedule != {key: value for key, value in spectral.items() if key != "phase_norms"}
                or schedule != {key: reference["spectral"][key] for key in schedule}
                or len(norms) != config.train_depth or not all(map(nonnegative, norms))):
            raise ValueError(f"Hard spectral optimization schedule or loop norms differ at {location}.")

        # Each historical stage adds one FP32 spectral branch and one fixed-size Fisher sketch per projection.
        reference_parameters = reference["trainable_parameters"]
        parameters = reference_parameters * rank_multiplier
        state_bytes = reference["adapter_state_tensor_bytes"] + int(stage) * FP32_BYTES * (parameters - reference_parameters)
        if step["trainable_parameters"] != parameters or step["adapter_state_tensor_bytes"] != state_bytes:
            raise ValueError(f"Unexpected rank-32 adapter parameter or state size at {location}.")

        epochs = step["epochs"]
        losses = ("loss", "auxiliary_loss")
        epoch_counts = [{key: row[key] for key in ("epoch", "target_tokens")} for row in epochs]
        expected_epochs = [{key: row[key] for key in ("epoch", "target_tokens")} for row in reference["epochs"]]
        if epoch_counts != expected_epochs or not all(nonnegative(row[key]) for row in [step, *epochs] for key in losses):
            raise ValueError(f"Depth-4 or auxiliary depth-2 CE record differs at {location}.")

        calibration = step["calibration"]
        trace, captured = calibration["trace_sum"], calibration["captured_trace_sum"]
        regularizer = step["mean_weighted_regularizer"]
        if (not all(map(nonnegative, (trace, captured, regularizer))) or not 0 < captured <= 1.00001 * trace
                or (regularizer == 0) != (stage == "1")):
            raise ValueError(f"Unexpected historical Fisher evidence at {location}.")
        diagnostics[stage] = {"spectral": spectral, "calibration": calibration, "mean_weighted_regularizer": regularizer,
                              "cross_entropy": {"depth_2": step["auxiliary_loss"], "depth_4": step["loss"], "epochs": epochs}}
    return diagnostics, dataset_hash(started_path)


def read_fresh(root, order, receipt, archive, frozen, template, hard):
    relative = f"{run_directory(order)}/config.json"
    path = require_digest(root / relative, receipt["configs"][relative])
    payload = _read_json(path)
    expected = template | {"rank": RANK} | {key: payload[key] for key in routing.PATH_SETTINGS}
    if config_bytes(payload) != config_bytes(expected) or payload["order"] != order:
        raise ValueError(f"Expected the locked hard Fisher recipe with rank 32 and relocated paths in {path}.")
    config = Config(**payload)
    config.validate()
    run_dir = Path(config.run_dir)
    if (not run_dir.is_absolute() or run_dir.parts[-3:] != ("train", order, "rank32")
            or Path(config.frozen_reference) != run_dir.parents[2] / "frozen-reference.json"):
        raise ValueError(f"Unexpected run or frozen-reference path in {path}.")
    signature = signature_for_evaluation(config, receipt["manifest_sha256"])
    if signature != frozen["meta"]["evaluation"]:
        raise ValueError(f"Evaluation protocol differs from the locked reference in {path}.")

    training = _read_json(path.with_name("training.json"))
    diagnostics, started_digest = verify_training(path.parent, training, config, signature, frozen, hard, receipt)
    result_path = path.with_name("results.json")
    result = _read_json(result_path)
    routing.verify_result(result, config, frozen, archive, result_path)
    if (result["meta"] != training["meta"] | {"evaluator": frozen["meta"]["evaluator"]}
            or result["steps"] != training["steps"]):
        raise ValueError(f"Results differ from completed training in {result_path}.")
    shards = routing.verify_shards(path.parent, result)
    run = routing.report_run(payload, result, shards, path.parent, fisher=True)
    run["artifacts"]["started_sha256"] = started_digest
    return run, diagnostics


def frozen_views(reference):
    scores = reference["scores"]["0"]
    return scores | {"4_panel": {task: point.get("panel", point) for task, point in scores["4"].items()}}


def across_orders(orders):
    return {
        "metrics": {method: {
            view: routing.mean_metrics([order[method]["views"][view]["metrics"] for order in orders.values()],
                                       (*METRICS, "frozen_average"))
            for view in VIEWS} for method in LABELS},
        "paired_panel": {method: routing.mean_metrics([order["paired_panel"][method] for order in orders.values()],
                                                      (*METRICS, "final_gain_over_frozen")) for method in LABELS},
        "contrasts": {name: {
            view: routing.mean_metrics([order["contrasts"][name][view] for order in orders.values()]) for view in VIEWS
        } for name in orders[ORDERS[0]]["contrasts"]},
    }


def summarize(root):
    receipt, index, fisher_index, archive, frozen = verify_receipt(root)
    orders, fresh_checkpoints, reference_checkpoints = {}, [], set()
    frozen_scores = {"rank32": frozen_views(frozen), "archived_references": frozen_views(archive)}
    for order in ORDERS:
        hard_config, hard, hard_shards = routing.read_archived_run(index, archive, order, "hard")
        inf_config, inf, inf_shards = routing.read_archived_run(index, archive, order, "inflora")
        if (hard_config["method"] != "looplora_spectral" or inf_config["method"] != "inflora"
                or hard_config["rank"] != 8 or inf_config["rank"] != 8
                or any(step["inflora"]["min_rank"] != 8 or step["inflora"]["max_rank"] != 8 for step in inf["steps"].values())):
            raise ValueError(f"Unexpected hard Fisher or static InfLoRA rank in the locked {order} references.")
        references = {
            "hard": routing.report_run(hard_config, hard, hard_shards,
                                       routing.ARCHIVE / routing.hard_directory(order), fisher=True),
            "static_inflora": routing.report_run(inf_config, inf, inf_shards,
                                                 routing.ARCHIVE / f"reference/replay/{order}/inflora", fisher=False),
        }
        rank32, diagnostics = read_fresh(root, order, receipt, archive, frozen, hard_config, hard)
        fresh_checkpoints.extend(rank32["artifacts"]["checkpoint_sha256"].values())
        for ref in references.values():
            reference_checkpoints.update(ref["artifacts"]["checkpoint_sha256"].values())
        runs = {"rank32": rank32} | references
        orders[order] = runs | {
            "order": hard["meta"]["order"], "frozen": frozen_scores, "training": diagnostics,
            "paired_panel": {method: run["depth_4_minus_2_paired"] for method, run in runs.items()},
            "contrasts": {f"rank32_minus_{method}": {
                view: routing.compare_views(rank32["views"][view], runs[method]["views"][view]) for view in VIEWS
            } for method in COMPARISONS},
        }
    for profiles in fisher_index["checkpoints"].values():
        reference_checkpoints.update(entry["sha256"] for stages in profiles.values() for entry in stages.values())
    unique = set(fresh_checkpoints)
    if len(unique) != len(ORDERS) * len(STAGES) or unique & reference_checkpoints:
        raise ValueError("Expected distinct fresh checkpoints for every rank-32 training stage and order.")
    if len({order["rank32"]["config"]["frozen_reference"] for order in orders.values()}) != 1:
        raise ValueError("Both fresh orders must record the same frozen-reference path.")

    task_count = len(frozen_scores["rank32"]["2"])
    shard_count = len(fresh_checkpoints) * len(DEPTHS)
    return {
        "version": 1,
        "seed": index["seed"],
        "contract": {
            "preparation": receipt, "preparation_sha256": dataset_hash(root / "preparation.json"),
            "evaluation": frozen["meta"]["evaluation"], "evaluator": frozen["meta"]["evaluator"],
            "archived_evaluator": archive["meta"]["evaluator"],
            "archived_frozen_reference_sha256": index["files"][FROZEN],
            "backend_version": index["evaluator"]["version"],
            "samples": {view: {task: {"count": point["count"], "ids_sha256": point["ids_sha256"]}
                               for task, point in row.items()} for view, row in frozen_scores["rank32"].items()},
            "coverage": {"runs": len(ORDERS), "stages_per_run": len(STAGES), "depth_shards": shard_count,
                         "trained_score_cells": shard_count * task_count,
                         "depth_4_paired_cells": len(fresh_checkpoints) * task_count},
        },
        "comparison": {
            "rank_per_task_per_projection": {"rank32": RANK, "hard": 8, "static_inflora": 8},
            "rank_per_task_per_round": {"rank32": RANK // 4, "hard": 2, "static_inflora": 8},
        },
        "orders": orders,
        "across_orders": across_orders(orders),
    }


def render_summary(summary):
    contract = summary["contract"]
    lines = [
        "# TRACE hard spectral LoopLoRA at rank 32", "",
        f"Ouro-1.4B, seed {summary['seed']}, both official eight-task orders, and vLLM {contract['backend_version']}. "
        "The fresh hard Fisher run allocates 32 descending singular components per task and projection, eight per round. "
        "This matches the rank-8 update that one static InfLoRA task contributes to one round. "
        "Rank-32 LoopLoRA has a larger trainable parameter budget. The hard rank-8 reference uses two components per round.", "",
        "The two hard Fisher settings use the same CE weights, warm-up, ramp, amplitude learning rate, and Fisher "
        "calibration recipe. Final is the mean across all tasks at stage 8. Immediate is the mean at each task's "
        "training stage. Backward transfer (BWT) averages final minus immediate over the first seven tasks. "
        "Absolute scores are percentages and differences are percentage points.", "",
        "Depth 2 and the depth-4 paired panel use the same sample IDs. The full depth-4 test uses all test examples. "
        "Frozen scores and gains over frozen use the reference recorded with each run.", "",
        "[Order 1 score matrices](order1-matrices.md) · [Order 2 score matrices](order2-matrices.md)", "",
        "## Adapter budget", "",
        *routing.table_header(["Order", "Method", "Trainable parameters per stage", "Stage-8 adapter state bytes"], 2),
    ]
    for order, runs in summary["orders"].items():
        for method, label in LABELS.items():
            size = runs[method]["adapter_size_by_stage"][STAGES[-1]]
            lines.append(routing.table_row([order[-1], label, f"{size['trainable_parameters']:,}",
                                            f"{size['adapter_state_tensor_bytes']:,}"]))
    lines.extend(["", "Adapter state includes each method's continual-learning tensors.", ""])
    sections = [("Mean across both orders", summary["across_orders"])]
    for order, runs in summary["orders"].items():
        sections.append((f"Official order {order[-1]}", {
            "metrics": {method: {view: runs[method]["views"][view]["metrics"] for view in VIEWS} for method in LABELS},
            "paired_panel": runs["paired_panel"], "contrasts": runs["contrasts"],
        }))
    delta_labels = ["Δ final", "Δ immediate", "Δ BWT"]
    for heading, section in sections:
        lines.extend([f"## {heading}", "", *routing.table_header(["Evaluation", "Method", "Frozen", *METRICS.values()], 2)])
        for view, label in VIEWS.items():
            for method, method_label in LABELS.items():
                values = section["metrics"][method][view]
                lines.append(routing.table_row([label, method_label, routing.percent(values["frozen_average"]),
                                                *routing.metric_cells(values)]))
        lines.extend(["", "### Method differences", "", *routing.table_header(["Evaluation", "Comparison", *delta_labels], 2)])
        for view, label in VIEWS.items():
            for method in COMPARISONS:
                delta = section["contrasts"][f"rank32_minus_{method}"][view]
                lines.append(routing.table_row([label, f"{LABELS['rank32']} − {LABELS[method]}",
                                                *routing.metric_cells(delta, signed=True)]))
        lines.extend(["", "### Depth 4 minus depth 2 on paired samples", "",
                      *routing.table_header(["Method", *delta_labels, "Δ final gain over frozen"], 1)])
        for method, label in LABELS.items():
            paired = section["paired_panel"][method]
            lines.append(routing.table_row([label, *routing.metric_cells(paired, signed=True),
                                            routing.percent(paired["final_gain_over_frozen"], signed=True)]))
        lines.append("")
    return "\n".join(lines)


def render_matrices(order, runs):
    columns = routing.TASK_ORDERS["trace"]["order1"]
    lines = [f"# TRACE score matrices for official order {order[-1]}", "",
             "Scores are percentages. Columns follow official order 1. Each row highlights its training task.", ""]
    for view, label in VIEWS.items():
        lines.extend([f"## {label}", ""])
        for method, method_label in LABELS.items():
            lines.extend([f"### {method_label}", "", *routing.table_header(["Stage and training task", *columns], 1)])
            matrix = runs[method]["views"][view]["matrix"]
            for stage, task in zip(STAGES, runs["order"], strict=True):
                row = [routing.percent(matrix[stage][column]) for column in columns]
                active = columns.index(task)
                row[active] = f"**{row[active]}**"
                lines.append(routing.table_row([f"{stage} · {task}", *row]))
            lines.append("")
    return "\n".join(lines)


def build_report(root, output=None):
    summary = summarize(root)
    output = output or root / "report"
    output.mkdir(parents=True, exist_ok=True)
    write_if_unset(output / "summary.json", summary)
    routing.write_markdown(output / "summary.md", render_summary(summary))
    for order, runs in summary["orders"].items():
        routing.write_markdown(output / f"{order}-matrices.md", render_matrices(order, runs))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Formal run directory or its JSON archive.")
    parser.add_argument("--output", type=Path, help="Output directory, defaulting to ROOT/report.")
    args = parser.parse_args()
    output = args.output or args.root / "report"
    try:
        build_report(args.root, output)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()

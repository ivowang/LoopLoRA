"""Verify the TRACE seed-11 vLLM results and render reports from JSON artifacts."""

import argparse
from dataclasses import replace
from pathlib import Path
import re

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _read_json, _validate_point
from looplora.metrics import summarize_depth, summarize_run
from looplora.reproduce import TRAINING_COUNTS, read_bundle, require_digest, saved_settings, write_if_unset
from looplora.run import Config, EVALUATOR_SETTINGS, dataset_hash, eval_plan, signature_for_evaluation


EXPERIMENTS = Path(__file__).resolve().parent.parent
ORDERS = ("order1", "order2")
DEPTHS = (2, 4)
STAGES = tuple(range(1, 9))
LABELS = {"looplora": "LoopLoRA (fresh)", "inflora": "InfLoRA", "lora": "LoRA",
          "o-lora": "O-LoRA", "sd-lora": "SD-LoRA", "looplora_replay": "LoopLoRA (archived replay)"}
METHODS = tuple(method for method in LABELS if method != "looplora_replay")
VIEWS = {"2": "Depth 2, paired panel", "4": "Depth 4, full test", "4_panel": "Depth 4, paired panel"}
METRICS = {"average": "Final", "frozen_average": "Frozen", "immediate": "Immediate",
           "acquisition": "Acquisition", "bwt": "BWT", "forward_transfer": "FWT"}


def read_preparation(root):
    receipt = _read_json(root / "preparation.json")
    config_paths = {f"replay/{order}/{method}/config.json" for order in ORDERS for method in METHODS}
    config_paths.update(f"train/{order}/looplora/config.json" for order in ORDERS)
    replay_paths = {f"replay/{order}/{method}/{name}.json" for order in ORDERS for method in METHODS
                    for name in ("training", "replay")}
    if (receipt["version"] != 1 or receipt["configs"].keys() != config_paths
            or receipt["files"].keys() != replay_paths or receipt["archives"].keys() != set(ORDERS)):
        raise ValueError(f"Unexpected prepared run inventory in {root / 'preparation.json'}.")
    for path, digest in receipt["files"].items():
        require_digest(root / path, digest)
    return receipt


def read_history(order, receipt):
    bundle = EXPERIMENTS / f"trace-{order}-seed11"
    index_hash = receipt["archives"][order]["index_sha256"]
    require_digest(bundle / "artifacts.json", index_hash)
    index, runs = read_bundle(bundle)
    if runs.keys() != set(METHODS) or index["data_manifest_sha256"] != receipt["manifest_sha256"]:
        raise ValueError(f"Unexpected historical method or sample inventory in {bundle}.")
    return index, runs


def verify_grid(scores, config, reference, location):
    order = list(TASK_ORDERS["trace"][config.order])
    if scores.keys() != {str(stage) for stage in (0, *STAGES)}:
        raise ValueError(f"Expected stages 0–8 in {location}.")
    for stage in (0, *STAGES):
        depths = scores[str(stage)]
        if depths.keys() != {str(depth) for depth in DEPTHS}:
            raise ValueError(f"Expected depths 2 and 4 at stage {stage} in {location}.")
        for depth, tasks in eval_plan(config, order, stage).items():
            points = depths[str(depth)]
            if points.keys() != set(tasks):
                raise ValueError(f"Unexpected task coverage at stage {stage}, depth {depth} in {location}.")
            for task, point in points.items():
                cell = f"{location}, stage {stage}, depth {depth}, task {task}"
                expected = reference[str(depth)][task]
                _validate_point(point, (expected["count"], expected["ids_sha256"]), cell)
                if "panel" in expected:
                    panel = expected["panel"]
                    _validate_point(point.get("panel"), (panel["count"], panel["ids_sha256"]), f"{cell}, paired panel")
                elif "panel" in point:
                    raise ValueError(f"Unexpected paired panel in {cell}.")


def training_counts(steps):
    return {stage: {key: point[key] for key in TRAINING_COUNTS} for stage, point in steps.items()}


def read_verified(root, mode, order, method, original, historical, index, frozen, receipt):
    relative = f"{mode}/{order}/{method}/config.json"
    path = root / relative
    config_sha = receipt["configs"][relative]
    config = Config(**_read_json(require_digest(path, config_sha)))
    config.validate()
    expected = replace(original, manifest=config.manifest, run_dir=config.run_dir, cache_dir=config.cache_dir,
                       frozen_reference=config.frozen_reference, eval_backend="vllm", full_task_grid=True)
    settings = saved_settings(config)
    if saved_settings(expected) != settings or tuple(config.depths) != DEPTHS or config.seed != 11:
        raise ValueError(f"Configuration differs from the locked seed-11 vLLM recipe in {path}.")

    training_path = path.with_name("training.json")
    training = _read_json(training_path)
    meta, steps = training["meta"], training["steps"]
    signature = signature_for_evaluation(config, receipt["manifest_sha256"])
    task_order = list(TASK_ORDERS["trace"][order])
    common = {"config": settings, "evaluation": signature, "order": task_order,
              "method_recipe": historical["meta"]["method_recipe"], "train_model_revision": signature["model_revision"]}
    recorded_frozen = {} if mode == "replay" else frozen["scores"]
    if (training["done"] != len(STAGES) or steps.keys() != {str(stage) for stage in STAGES}
            or any(steps[str(stage)]["task"] != task for stage, task in enumerate(task_order, 1))
            or any(meta.get(key) != value for key, value in common.items())
            or training["scores"] != recorded_frozen):
        raise ValueError(f"Unexpected training recipe, stage coverage or frozen model in {training_path}.")
    counts = training_counts(steps)
    if counts != training_counts(historical["steps"]):
        raise ValueError(f"Training counts differ from the historical run in {training_path}.")

    entry = index["methods"][method]
    if mode == "replay":
        replay_path = path.with_name("replay.json")
        replay = _read_json(replay_path)
        archive_meta = {key: value for key, value in historical["meta"].items() if key != "evaluator"}
        if (meta != archive_meta | {"config": settings, "replay_of": entry["results_sha256"]}
                or steps != historical["steps"] or replay["config"] != archive_meta["config"]
                or replay["stages"] != entry["stages"]):
            raise ValueError(f"Replay disagrees with the historical checkpoint inventory or training in {replay_path}.")
    elif (meta.get("source_sha256") != receipt["source_sha256"] or "initial_source_sha256" in meta
          or "replay_of" in meta or path.with_name("replay.json").exists()):
        raise ValueError(f"Expected fresh training from the prepared source in {training_path}.")

    result_path = path.with_name("results.json")
    result = _read_json(result_path)
    evaluator = frozen["meta"]["evaluator"]
    engine = {key: getattr(config, key) for key in EVALUATOR_SETTINGS if key != "eval_backend"}
    archived_evaluator = historical["meta"]["evaluator"]
    if (frozen["meta"] != {"evaluation": signature, "evaluator": evaluator}
            or evaluator.get("engine") != engine
            or evaluator.get("hf_snapshot_weights_sha256") != index["model"]["weights"]["model.safetensors"]
            or evaluator.get("hf_snapshot_implementation_sha256") != archived_evaluator["hf_snapshot_implementation_sha256"]
            or result["meta"] != meta | {"evaluator": evaluator}
            or result["steps"] != steps or result["scores"]["0"] != frozen["scores"]["0"]):
        raise ValueError(f"Unexpected evaluator, training record or frozen reference in {result_path}.")
    scores = result["scores"]
    verify_grid(scores, config, historical["scores"]["0"], result_path)

    checksums = {}
    for stage in STAGES:
        stage_key = str(stage)
        checkpoint = entry["stages"][stage_key]["sha256"] if mode == "replay" else None
        for depth in DEPTHS:
            journal = path.with_name(f"evaluation-{stage}-depth-{depth}.json")
            shard = _read_json(journal)
            digest = shard["_meta"].get("checkpoint_sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid checkpoint SHA-256 in {journal}.")
            if checkpoint is None:
                checkpoint = digest
            if digest != checkpoint:
                raise ValueError(f"Checkpoint SHA-256 mismatch in {journal}.")
            expected_meta = {"config": settings, "evaluation": signature, "evaluator": evaluator,
                             "stage": stage, "depth": depth, "checkpoint_sha256": checkpoint}
            depth_key = str(depth)
            if shard != {"_meta": expected_meta, depth_key: scores[stage_key][depth_key]}:
                raise ValueError(f"Result differs from its depth shard in {journal}.")
        checksums[stage_key] = checkpoint
    if result["summary"] != summarize_run(scores, task_order, config.depths, config.train_depth):
        raise ValueError(f"Stored summary differs from its scores in {result_path}.")

    return result, {"config_sha256": config_sha, "training_sha256": dataset_hash(training_path),
                    "results_sha256": dataset_hash(result_path), "checkpoint_sha256": checksums,
                    "training_counts": counts}


def score_views(result):
    panel = {stage: {"4": {task: point.get("panel", point) for task, point in depths["4"].items()}}
             for stage, depths in result["scores"].items()}
    return result["summary"] | {"4_panel": summarize_depth(panel, result["meta"]["order"], 4)}


def compare(current, reference, current_metrics, reference_metrics):
    """Compute deltas on the stages and samples available in the reference run."""
    comparisons = {}
    for view in VIEWS:
        depth = "4" if view == "4_panel" else view

        def score(point):
            return point.get("panel", point)["score"] if view == "4_panel" else point["score"]

        differences = [score(current["scores"][stage][depth][task]) - score(point)
                       for stage, depths in reference["scores"].items() if stage != "0"
                       for task, point in depths[depth].items()]
        comparisons[view] = {
            **{metric: current_metrics[view][metric] - reference_metrics[view][metric] for metric in METRICS},
            "compared_score_cells": len(differences),
            "changed_score_cells": sum(delta != 0 for delta in differences),
            "max_absolute_score_delta": max(map(abs, differences)),
        }
    return comparisons


def summarize(root):
    receipt = read_preparation(root)
    frozen_path = root / "frozen-reference.json"
    frozen = _read_json(frozen_path)
    evaluator = frozen["meta"]["evaluator"]
    version = (evaluator.get("packages", {}).get("vllm") or {}).get("version")
    if (evaluator.get("backend") != "vllm" or evaluator.get("source_sha256") != receipt["source_sha256"]
            or frozen["meta"]["evaluation"]["manifest_sha256"] != receipt["manifest_sha256"]
            or frozen["scores"].keys() != {"0"} or not isinstance(version, str) or not version):
        raise ValueError(f"Expected the shared frozen vLLM reference in {frozen_path}.")
    reference = {"backend": "vllm", "backend_version": version, "evaluator": evaluator,
                 "evaluation": frozen["meta"]["evaluation"], "source_sha256": receipt["source_sha256"],
                 "manifest_sha256": receipt["manifest_sha256"], "frozen_reference_sha256": dataset_hash(frozen_path),
                 "preparation_sha256": dataset_hash(root / "preparation.json")}
    summaries, matrices = {}, {}
    for order in ORDERS:
        index, history = read_history(order, receipt)
        archived_metrics, replay_metrics, evaluator_deltas, replay_results = {}, {}, {}, {}
        artifacts = {"replay": {}, "historical": {}}
        for method in METHODS:
            original, historical = history[method]
            historical_evaluator = historical["meta"]["evaluator"]
            if (original.eval_backend != "transformers"
                    or historical_evaluator.get("backend", "transformers") != "transformers"):
                raise ValueError(f"Expected the historical Transformers result for {order}, {method}.")
            verify_grid(historical["scores"], original, historical["scores"]["0"], f"archive {order}, {method}")
            replay, info = read_verified(root, "replay", order, method, original, historical, index, frozen, receipt)
            replay_results[method] = replay
            replay_metrics[method] = score_views(replay)
            archived_metrics[method] = score_views(historical)
            evaluator_deltas[method] = compare(replay, historical, replay_metrics[method], archived_metrics[method])
            artifacts["replay"][method] = info
            artifacts["historical"][method] = {"config_sha256": index["methods"][method]["config_sha256"],
                                               "results_sha256": index["methods"][method]["results_sha256"],
                                               "evaluator": historical_evaluator}
        original, historical = history["looplora"]
        fresh, info = read_verified(root, "train", order, "looplora", original, historical, index, frozen, receipt)
        artifacts["train"] = {"looplora": info}
        artifacts["historical_index_sha256"] = receipt["archives"][order]["index_sha256"]
        fresh_metrics = score_views(fresh)
        summaries[order] = {
            "task_order": fresh["meta"]["order"],
            "main": replay_metrics | {"looplora": fresh_metrics},
            "looplora_replay": replay_metrics["looplora"],
            "historical_transformers": archived_metrics,
            "fresh_vs_replay": compare(fresh, replay_results["looplora"], fresh_metrics, replay_metrics["looplora"]),
            "replay_vs_historical": evaluator_deltas,
            "artifacts": artifacts,
        }
        matrices[order] = {method: (fresh if method == "looplora" else replay_results[method])["scores"]
                           for method in METHODS}
        matrices[order]["looplora_replay"] = replay_results["looplora"]["scores"]
    return {"seed": 11, "reference": reference, "orders": summaries}, matrices


def percent(value, *, signed=False):
    return f"{100 * value:+.2f}" if signed else f"{100 * value:.2f}"


def table_row(cells):
    return "| " + " | ".join(cells) + " |"


def table_header(labels, text_columns):
    return [table_row(labels), table_row(["---"] * text_columns + ["---:"] * (len(labels) - text_columns))]


def difference_cells(values):
    changed = f"{values['changed_score_cells']} / {values['compared_score_cells']}"
    return [*(percent(values[key], signed=True) for key in METRICS),
            changed, percent(values["max_absolute_score_delta"])]


def render_summary(summary):
    version = summary["reference"]["backend_version"]
    lines = [
        "# TRACE main reproduction on vLLM", "",
        f"Ouro-1.4B, seed 11, both official eight-task orders, and a shared frozen reference on vLLM {version}. "
        "The main comparison uses freshly trained hard-spectral LoopLoRA with joint historical Fisher and "
        "replays the archived InfLoRA, LoRA, O-LoRA, and SD-LoRA checkpoints.", "",
        "Final, frozen, and immediate scores are percentages. Acquisition, backward transfer (BWT), forward "
        "transfer (FWT), and all differences are in percentage points. The paired views use identical prompts "
        "at depths 2 and 4.", "",
        "The replay and historical Transformers runs evaluate the same archived checkpoints on matched sample "
        "IDs. These score differences reflect the change in evaluation environment. Changed-cell counts and "
        "maximum absolute differences cover the trained stages available in both runs.", "",
    ]
    for order, metrics in summary["orders"].items():
        lines.extend([f"## Official order {order[-1]}", "", "### Main comparison on vLLM", "",
                      *table_header(["Evaluation", "Method", *METRICS.values()], 2)])
        for depth, view in VIEWS.items():
            for method in METHODS:
                values = metrics["main"][method][depth]
                lines.append(table_row([view, LABELS[method], *(percent(values[key]) for key in METRICS)]))
        delta_labels = [f"Δ {name.lower()}" for name in METRICS.values()] + ["Changed cells", "Max absolute Δ"]
        lines.extend(["", "### Fresh LoopLoRA minus archived LoopLoRA on vLLM", "",
                      *table_header(["Evaluation", "Replay final", *delta_labels], 1)])
        for depth, view in VIEWS.items():
            replay_final = percent(metrics["looplora_replay"][depth]["average"])
            lines.append(table_row([view, replay_final, *difference_cells(metrics["fresh_vs_replay"][depth])]))
        lines.extend(["", "### Archived checkpoint replay on vLLM minus historical Transformers", "",
                      *table_header(["Evaluation", "Method", "Historical final", *delta_labels], 2)])
        for depth, view in VIEWS.items():
            for method in METHODS:
                label = "LoopLoRA" if method == "looplora" else LABELS[method]
                old_final = percent(metrics["historical_transformers"][method][depth]["average"])
                lines.append(table_row([view, label, old_final,
                                        *difference_cells(metrics["replay_vs_historical"][method][depth])]))
        lines.append("")
    return "\n".join(lines)


def render_matrices(order, runs):
    columns = TASK_ORDERS["trace"]["order1"]
    tasks = TASK_ORDERS["trace"][order]
    lines = [f"# TRACE score matrices for official order {order[-1]}", "",
             "Scores are percentages. Rows show the results after each training stage, with the trained task "
             "in bold. Columns follow official order 1 in both reports.", ""]
    for depth in map(str, DEPTHS):
        lines.extend([f"## {VIEWS[depth]}", ""])
        for method, scores in runs.items():
            lines.extend([f"### {LABELS[method]}", "", *table_header(["Stage and training task", *columns], 1)])
            for stage, task in enumerate(tasks, 1):
                points = scores[str(stage)][depth]
                cells = [percent(points[column]["score"]) for column in columns]
                index = columns.index(task)
                cells[index] = f"**{cells[index]}**"
                lines.append(table_row([f"{stage} · {task}", *cells]))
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
    parser.add_argument("--root", type=Path, required=True, help="Prepared run directory or a copy of its JSON artifacts.")
    parser.add_argument("--output", type=Path, help="Report directory, defaulting to ROOT/report.")
    args = parser.parse_args()
    output = args.output or args.root / "report"
    summary, matrices = summarize(args.root)
    output.mkdir(parents=True, exist_ok=True)
    write_if_unset(output / "summary.json", summary)
    write_markdown(output / "summary.md", render_summary(summary))
    for order, scores in matrices.items():
        write_markdown(output / f"{order}-matrices.md", render_matrices(order, scores))
    print(output)


if __name__ == "__main__":
    main()

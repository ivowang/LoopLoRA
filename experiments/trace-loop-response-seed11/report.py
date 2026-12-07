"""Audit all eight completed TRACE runs and render matrices and factorial contrasts."""

import argparse
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from looplora.deferred import _read_json, _validate_point
from looplora.metrics import summarize_depth, summarize_run
from looplora.reproduce import saved_settings, write_if_unset
from looplora.run import signature_for_evaluation

from runner import DEPTHS, METHODS, ORDERS, STAGES, TASK_ORDERS, TASKS, archived_static, config_paths, load_prepared


LABELS = dict(zip(METHODS, ("Free joint", "Free diagonal", "Tied joint", "Tied diagonal"), strict=True))
VIEWS = {"depth_2_panel": "Depth 2, paired panel", "depth_4_full": "Depth 4, full test",
         "depth_4_panel": "Depth 4, paired panel"}
METRICS = {"average": "Final average", "immediate": "Immediate average", "acquisition": "Acquisition",
           "bwt": "BWT", "forward_transfer": "FWT"}
DIAGNOSTIC_METRICS = {"nll_decrease": "New-task NLL decrease", "mean_kl": "Mean old-task KL",
                      "final_kl": "Final old-task KL"}
COUNTS = ("task", "updates", "tokens", "padded_tokens")


def validate_point(point, reference, location):
    _validate_point(point, (reference["count"], reference["ids_sha256"]), location)
    panel = reference.get("panel")
    if panel is not None:
        _validate_point(point.get("panel"), (panel["count"], panel["ids_sha256"]), f"{location} panel")
    elif "panel" in point:
        raise ValueError(f"Unexpected panel in {location}.")


def read_verified(path, config, receipt, frozen):
    result = _read_json(path)
    meta = result["meta"]
    source = receipt["source_sha256"]
    signature = signature_for_evaluation(config, receipt["manifest_sha256"])
    order = list(TASK_ORDERS["trace"][config.order])
    if (meta["config"] != saved_settings(config) or meta["evaluation"] != signature or meta["order"] != order
            or meta["source_sha256"] != source or "initial_source_sha256" in meta
            or meta["evaluator"]["source_sha256"] != source or meta["evaluator"]["backend"] != "vllm"
            or frozen["meta"] != {"evaluation": signature, "evaluator": meta["evaluator"]}):
        raise ValueError(f"Result metadata differs from the prepared recipe, source or frozen reference in {path}.")
    scores, steps = result["scores"], result["steps"]
    expected_steps = {str(stage) for stage in STAGES}
    if steps.keys() != expected_steps or scores.keys() != expected_steps | {"0"} or scores["0"] != frozen["scores"]["0"]:
        raise ValueError(f"Incomplete stage coverage or different frozen scores in {path}.")
    checkpoint_digests = {}
    for stage in (0, *STAGES):
        depths = scores[str(stage)]
        if depths.keys() != {str(depth) for depth in DEPTHS}:
            raise ValueError(f"Missing evaluated depth at stage {stage} in {path}.")
        if stage and steps[str(stage)]["task"] != order[stage - 1]:
            raise ValueError(f"Unexpected training task at stage {stage} in {path}.")
        checkpoints = set()
        for depth, points in depths.items():
            if points.keys() != TASKS:
                raise ValueError(f"Incomplete stage {stage} depth {depth} matrix row in {path}.")
            for task, point in points.items():
                validate_point(point, scores["0"][depth][task], f"{path}, stage {stage}, depth {depth}, {task}")
            if stage:
                journal = path.with_name(f"evaluation-{stage}-depth-{depth}.json")
                payload = _read_json(journal)
                shard = payload["_meta"]
                checks = {"config": meta["config"], "evaluation": signature, "evaluator": meta["evaluator"],
                          "stage": stage, "depth": int(depth)}
                if payload[depth] != points or any(shard[key] != value for key, value in checks.items()):
                    raise ValueError(f"Result differs from depth journal {journal}.")
                checkpoints.add(shard["checkpoint_sha256"])
        if stage:
            if len(checkpoints) != 1:
                raise ValueError(f"Stage {stage} depth journals used different checkpoints in {path}.")
            checkpoint_digests[str(stage)] = checkpoints.pop()
    if result["summary"] != summarize_run(scores, order, config.depths, config.train_depth):
        raise ValueError(f"Stored summary differs from its scores in {path}.")
    return result, checkpoint_digests


def read_diagnostics(path, result, checkpoints, receipt):
    payload = _read_json(path)
    meta = payload["meta"]
    evaluator = meta["evaluator"]
    run = result["meta"]
    order = list(run["order"])
    mask = {"split": "dev", "seed": run["config"]["eval_seed"], "max_prompts_per_task": 16,
            "max_positions_per_task": 256, "target_offsets_base": 0,
            "excluded_splits": ["test", "train", "calibration"]}
    expected_evaluator = {"backend": "transformers", "device": run["config"]["device"],
                          "dtype": run["config"]["dtype"], "probability_dtype": "float32",
                          "batch_size": 4, "source_sha256": receipt["source_sha256"],
                          "script_sha256": receipt["diagnostics_sha256"]}
    for key in ("hf_snapshot_weights_sha256", "hf_snapshot_implementation_sha256"):
        expected_evaluator[key] = run["evaluator"][key]
    if (meta["config"] != run["config"] or meta["order"] != order or meta["depths"] != list(DEPTHS)
            or meta["manifest_sha256"] != receipt["manifest_sha256"] or meta["mask"] != mask
            or meta["model_revision"] != run["evaluation"]["model_revision"]
            or any(evaluator.get(key) != value for key, value in expected_evaluator.items())
            or any(meta["checkpoints"][stage]["sha256"] != digest for stage, digest in checkpoints.items())):
        raise ValueError(f"Unexpected diagnostics recipe, masks, evaluator or checkpoints in {path}.")
    stages = payload["stages"]
    if stages.keys() != checkpoints.keys() or payload["masks"].keys() != TASKS:
        raise ValueError(f"Incomplete diagnostic coverage in {path}.")
    metrics = {}
    for depth in map(str, DEPTHS):
        nll, kl = [], []
        for stage, task in enumerate(order, 1):
            point = stages[str(stage)][depth]
            if (point["new_task"] != task or point["old_tasks"].keys() != set(order[:stage - 1])
                    or not isfinite(point["new_nll_decrease"])):
                raise ValueError(f"Invalid diagnostics at stage {stage}, depth {depth} in {path}.")
            nll.append(point["new_nll_decrease"])
            if stage > 1:
                if not isfinite(point["old_forward_kl_macro"]):
                    raise ValueError(f"Nonfinite KL at stage {stage}, depth {depth} in {path}.")
                kl.append(point["old_forward_kl_macro"])
        metrics[depth] = {"nll_decrease": mean(nll), "mean_kl": mean(kl), "final_kl": kl[-1]}
    return payload, metrics


def read_training_response(result, config):
    stages = result["steps"]
    diagonal = config.method.endswith("_diagonal")
    figures = {}
    for stage in STAGES:
        step = stages[str(stage)]
        response = step["response"]
        predicted = response["final_predicted_kl"]
        for key in ("joint_kl", "diagonal_kl", "final_predicted_kl"):
            rows = response[key]
            if len(rows) != stage - 1 or any(len(row) != len(DEPTHS) for row in rows):
                raise ValueError(f"Invalid {key} coverage at stage {stage} in {config.run_dir}.")
            if any(not isfinite(value) or value < 0. for row in rows for value in row):
                raise ValueError(f"Invalid {key} estimate at stage {stage} in {config.run_dir}.")
        selected = response["diagonal_kl" if diagonal else "joint_kl"]
        if (any(not isclose(value, reference, rel_tol=1e-5, abs_tol=1e-9)
                for row, expected in zip(predicted, selected, strict=True)
                for value, reference in zip(row, expected, strict=True))
                or any(value > config.response_budget * (1 + 1e-4) for row in predicted for value in row)
                or not 0. <= response["final_update_rms"] <= config.response_radius * (1 + 1e-5)
                or not 0 <= response["retracted_steps"] <= step["updates"]):
            raise ValueError(f"Inconsistent response budget statistics at stage {stage} in {config.run_dir}.")
        figures[str(stage)] = response | {"task": step["task"], "updates": step["updates"],
                                         "initialization": step["response_initialization"]}
    return figures


def training_counts(result):
    return {stage: tuple(step[key] for key in COUNTS) for stage, step in result["steps"].items()}


def matched_panel(result):
    return {stage: {depth: {task: point.get("panel", point) for task, point in points.items()}
                    for depth, points in depths.items()} for stage, depths in result["scores"].items()}


def verify_history(archive, result):
    if training_counts(archive) != training_counts(result):
        raise ValueError("The formal runs and archived static InfLoRA have different training counts.")
    old, new = (item["meta"] for item in (archive, result))
    old_engine, new_engine = ({key: value for key, value in meta["evaluator"].items() if key != "source_sha256"}
                              for meta in (old, new))
    coverage_independent = {key: value for key, value in new["evaluation"].items() if key != "full_task_grid"}
    if old["evaluation"] != coverage_independent or old_engine != new_engine:
        return None
    for stage, depths in archive["scores"].items():
        for depth, points in depths.items():
            for task, point in points.items():
                validate_point(point, result["scores"][stage][depth][task],
                               f"archived static InfLoRA, stage {stage}, depth {depth}, {task}")
    return score_views(archive)


def score_views(result):
    scores = result["summary"]
    panel = summarize_depth(matched_panel(result), result["meta"]["order"], 4)
    views = dict(zip(VIEWS, (scores["2"], scores["4"], panel), strict=True))
    return {view: {metric: record[metric] for metric in METRICS} for view, record in views.items()}


def factorial(values):
    free_joint, free_diagonal, tied_joint, tied_diagonal = (values[method] for method in METHODS)
    return {
        "Free minus tied": mean((free_joint, free_diagonal)) - mean((tied_joint, tied_diagonal)),
        "Joint minus diagonal": mean((free_joint, tied_joint)) - mean((free_diagonal, tied_diagonal)),
        "Interaction": (free_joint - free_diagonal) - (tied_joint - tied_diagonal),
        "Joint minus diagonal, free": free_joint - free_diagonal,
        "Joint minus diagonal, tied": tied_joint - tied_diagonal,
    }


def group_contrasts(groups, metrics):
    return {view: {metric: factorial({method: arms[method][metric] for method in METHODS}) for metric in metrics}
            for view, arms in groups.items()}


def summarize(output):
    receipt, configs = load_prepared(output)
    frozen = _read_json(output / "frozen-reference.json")
    paths = config_paths(output)
    matrices, by_order, diagnostics, training, responses, dev_stages = {}, {}, {}, {}, {}, {}
    shared_masks, shared_evaluator = None, None
    for order in ORDERS:
        results, measured = {}, {}
        responses[order], dev_stages[order] = {}, {}
        for method in METHODS:
            path = paths[order, method]
            config = configs[order, method]
            result, checkpoints = read_verified(path.with_name("results.json"), config, receipt, frozen)
            dev, measured[method] = read_diagnostics(path.with_name("diagnostics.json"), result, checkpoints, receipt)
            masks, evaluator = dev["masks"], dev["meta"]["evaluator"]
            if shared_masks is not None and (masks != shared_masks or evaluator != shared_evaluator):
                raise ValueError(f"Development masks or evaluator differ between arms at {path}.")
            shared_masks, shared_evaluator = masks, evaluator
            responses[order][method] = read_training_response(result, config)
            dev_stages[order][method] = dev["stages"]
            results[method] = result
        diagnostics[order] = {depth: {method: measured[method][depth] for method in METHODS} for depth in map(str, DEPTHS)}
        anchor = results[METHODS[0]]
        training[order] = {metric: sum(step[metric] for step in anchor["steps"].values()) for metric in COUNTS[1:]}
        if any(training_counts(result) != training_counts(anchor) for result in results.values()):
            raise ValueError(f"Mismatched training budgets across the four arms for {order}.")
        _, archive = archived_static(order)
        history = verify_history(archive, anchor)
        values = {method: score_views(result) for method, result in results.items()}
        by_order[order] = {view: {method: values[method][view] for method in METHODS} for view in VIEWS}
        if history is not None:
            for view in VIEWS:
                by_order[order][view]["archived_static"] = history[view]
        matrices[order] = {method: result["scores"] for method, result in results.items()}
    by_order["mean"] = {view: {method: {metric: mean(by_order[order][view][method][metric] for order in ORDERS)
                                       for metric in METRICS} for method in METHODS} for view in VIEWS}
    contrasts = {order: group_contrasts(groups, METRICS) for order, groups in by_order.items()}
    diagnostic_contrasts = {order: group_contrasts(groups, DIAGNOSTIC_METRICS) for order, groups in diagnostics.items()}
    summary = {"seed": 11, "source_sha256": receipt["source_sha256"], "arm_metrics": by_order,
               "training_counts": training, "factorial_contrasts": contrasts, "diagnostics": diagnostics,
               "diagnostic_contrasts": diagnostic_contrasts, "development_evaluator": shared_evaluator,
               "development_masks": shared_masks, "development_stages": dev_stages, "training_response": responses}
    return summary, matrices


def percent(value, *, signed=False):
    return f"{100 * value:+.2f}" if signed else f"{100 * value:.2f}"


def render_summary(summary):
    lines = ["# TRACE loop-response factorial", "",
             "Ouro-1.4B, seed 11, with eight tasks in each official order. Scores use a 0–100 scale. "
             "Acquisition, BWT, FWT and the factorial contrasts are in points.", "",
             "The interaction is the joint-minus-diagonal contrast for free coefficients minus the same "
             "contrast for tied coefficients. The two-order mean weights both orders equally.", ""]
    for order, views in summary["arm_metrics"].items():
        label = f"Official order {order[-1]}" if order in ORDERS else "Two-order mean"
        lines.extend([f"## {label}", ""])
        for view, arms in views.items():
            lines.extend([f"### {VIEWS[view]}", "",
                          "| Method | " + " | ".join(METRICS.values()) + " |",
                          "| --- | " + " | ".join(["---:"] * len(METRICS)) + " |"])
            for method, values in arms.items():
                cells = [percent(values[metric]) for metric in METRICS]
                lines.append(f"| {LABELS.get(method, 'Archived static InfLoRA')} | " + " | ".join(cells) + " |")
            contrasts = summary["factorial_contrasts"][order][view]
            for contrast in contrasts["average"]:
                cells = [percent(contrasts[metric][contrast], signed=True) for metric in METRICS]
                lines.append(f"| {contrast} | " + " | ".join(cells) + " |")
            lines.append("")
        if order in ORDERS and "archived_static" not in views["depth_2_panel"]:
            lines.extend(["The historical static run used a different evaluation environment or protocol.", ""])
    lines.extend(["## Held-out development diagnostics", "",
                  "New-task NLL decreases average all eight stages. Mean old-task KL averages the per-stage "
                  "task means from stages 2–8, and final old-task KL is the stage-8 task mean. All values are "
                  "nats per target token.", ""])
    for order, depths in summary["diagnostics"].items():
        for depth, arms in depths.items():
            lines.extend([f"### Official order {order[-1]}, depth {depth}", "",
                          "| Method | " + " | ".join(DIAGNOSTIC_METRICS.values()) + " |",
                          "| --- | " + " | ".join(["---:"] * len(DIAGNOSTIC_METRICS)) + " |"])
            for method, values in arms.items():
                cells = [f"{values[metric]:.5f}" for metric in DIAGNOSTIC_METRICS]
                lines.append(f"| {LABELS[method]} | " + " | ".join(cells) + " |")
            contrasts = summary["diagnostic_contrasts"][order][depth]
            for contrast in contrasts["nll_decrease"]:
                cells = [f"{contrasts[metric][contrast]:+.5f}" for metric in DIAGNOSTIC_METRICS]
                lines.append(f"| {contrast} | " + " | ".join(cells) + " |")
            lines.append("")
    lines.extend(["## Training response estimates", "",
                  "The KL estimates average historical anchors within each stage, then average stages 2–8. "
                  "The preceding development tables measure held-out KL independently. Equal numerical limits on "
                  "the estimates can produce different held-out KL and update sizes.", "",
                  "| Order | Method | Depth 2 joint KL | Depth 2 diagonal KL | Depth 4 joint KL | "
                  "Depth 4 diagonal KL | Mean branch RMS | Retracted updates |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for order, arms in summary["training_response"].items():
        for method, stages in arms.items():
            stages = list(stages.values())
            risks = [mean(mean(row[i] for row in stage[key]) for stage in stages[1:])
                     for i in range(len(DEPTHS)) for key in ("joint_kl", "diagonal_kl")]
            size = mean(stage["final_update_rms"] for stage in stages)
            fraction = sum(stage["retracted_steps"] for stage in stages) / sum(stage["updates"] for stage in stages)
            values = [f"{risk:.5f}" for risk in risks] + [f"{size:.3f}", f"{fraction:.1%}"]
            lines.append(f"| {order[-1]} | {LABELS[method]} | " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines)


def render_matrices(order, runs):
    columns = TASK_ORDERS["trace"]["order1"]
    tasks = TASK_ORDERS["trace"][order]
    lines = [f"# TRACE score matrices for official order {order[-1]}", "",
             "Each row follows training on the indicated task. Bold highlights that task’s score. "
             "All scores use a 0–100 scale. Columns follow official order 1 in both reports.", ""]
    for depth, view in ((2, "depth_2_panel"), (4, "depth_4_full")):
        lines.extend([f"## {VIEWS[view]}", ""])
        for method in METHODS:
            lines.extend([f"### {LABELS[method]}", "", "| Stage and training task | " + " | ".join(columns) + " |",
                          "| --- | " + " | ".join(["---:"] * len(columns)) + " |"])
            for stage, task in enumerate(tasks, 1):
                points = runs[method][str(stage)][str(depth)]
                cells = [percent(points[column]["score"]) for column in columns]
                index = columns.index(task)
                cells[index] = f"**{cells[index]}**"
                lines.append(f"| {stage} · {task} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def write_markdown(path, content):
    if path.is_file():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing report differs at {path}.")
        return
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared run directory.")
    parser.add_argument("--output", type=Path, help="Report directory, defaulting to ROOT/report.")
    args = parser.parse_args()
    output = args.output or args.root / "report"
    summary, matrices = summarize(args.root)
    output.mkdir(parents=True, exist_ok=True)
    write_if_unset(output / "summary.json", summary)
    write_markdown(output / "summary.md", render_summary(summary))
    for order, runs in matrices.items():
        write_markdown(output / f"{order}-matrices.md", render_matrices(order, runs))
    print(output)


if __name__ == "__main__":
    main()

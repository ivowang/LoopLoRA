"""Verify and report the four-depth TRACE study from its JSON artifacts."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
from math import isclose, isfinite, ulp
from os import link
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from looplora.metrics import summarize_depth, summarize_run
from looplora.report import _table


base = import_module(f"experiments.{Path(__file__).resolve().parent.name}.report")
DEPTHS = (1, *base.DEPTHS)
DEPTH_KEYS = tuple(map(str, DEPTHS))
DEPTH_PAIRS = ((2, 1), (3, 2), (4, 3), (3, 1), (4, 2), (4, 1))
READOUTS = {"depths": list(DEPTHS), "primary_depths": list(DEPTHS)}
ACCURACY_TASKS = ("C-STANCE", "FOMC", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds")
FINAL_STAGE = base.STAGES[-1]
BASELINE_CONFIG = "train/order1/fisher234/config.json"
ABLATIONS = ("without_band_1", "without_band_2")


def json_text(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def validate_preflight(proof, identity, path):
    def within(value, low, high=float("inf")):
        return type(value) in (int, float) and isfinite(value) and low <= value <= high

    errors = proof["hf_max_logprob_errors"]
    changes = (proof["band_ablation_max_logprob_changes"], proof["hf_band_ablation_max_logprob_changes"])
    if (any(proof.get(key) != value for key, value in identity.items())
            or errors.keys() != {"first", "last", "reloaded", *ABLATIONS}
            or any(not within(value, 0., .5) for value in errors.values())
            or not within(proof["different_stage_max_logprob_change"], .005)
            or not within(proof["reload_max_logprob_error"], 0., .05)
            or any(bands.keys() != {"1", "2"} or not within(bands["1"], .005)
                   or not within(bands["2"], 0., 1e-5) for bands in changes)
            or any(type(proof[key]) is not int or proof[key] <= 0 for key in ("prompt_count", "target_count"))):
        raise ValueError(f"Depth-1 checkpoint restore, backend parity or band ablation failed in {path}. {proof}")


def read_side_receipts(root, side, main):
    completion_path = side / "completion.json"
    completion = base.read_json(completion_path)
    runs = {
        base.run_directory(order, method): run
        for order, section in main["orders"].items()
        for method, run in section["runs"].items()
    }
    evaluation_names = {
        f"{relative}/evaluation-{stage}-depth-1.json" for relative in runs for stage in base.STAGES
    }
    digests = ("preparation_sha256", "preflight_sha256", "frozen_sha256")
    if (completion["version"] != 1 or completion.keys() != {"version", "evaluations", *digests}
            or completion["evaluations"].keys() != evaluation_names
            or not all(base.is_digest(value) for value in (
                *(completion[name] for name in digests), *completion["evaluations"].values()))):
        raise ValueError(f"Unexpected depth-1 completion receipt in {completion_path}.")

    path = side / "preparation.json"
    preparation = base.read_json(path, completion["preparation_sha256"])
    original = main["provenance"]["preparation"]
    expected = {
        "version": 1,
        "main_preparation_sha256": main["provenance"]["preparation_sha256"],
        "training_sources": {
            relative: run["artifacts"]["training_sha256"] for relative, run in runs.items()
        },
    } | {key: original[key] for key in ("source_sha256", "manifest_sha256", "archive_sha256", "evaluator")}
    if (any(preparation.get(key) != value for key, value in expected.items())
            or not all(base.is_digest(preparation[name]) for name in ("depth1_runner_sha256",
                                                                     "four_depth_report_sha256"))
            or preparation["configs"].keys() != {f"{relative}/config.json" for relative in runs}
            or preparation["files"].keys() != {f"{relative}/{name}.json"
                                               for relative in runs for name in ("replay", "training")}
            or not all(base.is_digest(value) for value in (
                *preparation["configs"].values(), *preparation["files"].values()))):
        raise ValueError(f"Depth-1 preparation differs from the verified main study in {path}.")

    canary = preparation["canary"]
    main_proof_path = root / "preflight/training-proof.json"
    original_config_sha = original["configs"][BASELINE_CONFIG]
    training_digest = canary["training_proof_sha256"]
    if canary["main_config_sha256"] != original_config_sha or not base.is_digest(training_digest):
        raise ValueError(f"Unexpected depth-1 training canary identity in {path}.")
    shared = {"status": "passed", "rank": main["protocol"]["capacity"]["total_rank"]}
    shared.update({key: original[key] for key in ("manifest_sha256", "source_sha256")})
    main_proof = base.read_json(main_proof_path, training_digest)
    proof_identity = shared | {"formal_config_sha256": original_config_sha}
    if any(main_proof.get(key) != value for key, value in proof_identity.items()):
        raise ValueError(f"Unexpected training canary in {main_proof_path}.")

    proof_path = side / "preflight/depth-1.json"
    proof = base.read_json(proof_path, completion["preflight_sha256"])
    proof_identity = shared | {
        "depth": 1, "training_proof_sha256": training_digest,
        "formal_config_sha256": preparation["configs"][BASELINE_CONFIG],
        "rank_capacity_per_projection": 16, "transformers_reference_sdpa_kernel": "MATH",
    }
    validate_preflight(proof, proof_identity, proof_path)
    return preparation, completion, proof


def validate_points(points, samples, location):
    if points.keys() != set(base.TASKS):
        raise ValueError(f"Expected all eight tasks in {location}.")
    for task, point in points.items():
        cell = f"{location}, task {task}"
        full, panel = samples["full"][task], samples["panel"][task]
        base.validate_point(point, full, cell)
        if full != panel:
            base.validate_point(point.get("panel"), panel, f"{cell}, panel")
        elif "panel" in point:
            raise ValueError(f"Unexpected duplicate panel in {cell}.")


def pass_at_1(points, location):
    tasks = {}
    for task in ACCURACY_TASKS:
        point = points[task]
        count = point["count"]
        result = point["score"] * count
        correct = round(result)
        if not isclose(result, correct, rel_tol=0, abs_tol=2 * ulp(float(count))):
            raise ValueError(f"Expected an integer correct-answer count in {location}, task {task}.")
        tasks[task] = base.sample_identity(point) | {"correct": correct, "pass_at_1": correct / count}
    correct = sum(task["correct"] for task in tasks.values())
    count = sum(task["count"] for task in tasks.values())
    return {
        "by_task": tasks, "macro": mean(task["pass_at_1"] for task in tasks.values()),
        "micro": {"correct": correct, "count": count, "pass_at_1": correct / count},
    }


def extend_run(root, side, order, method, run, meta, samples, frozen, preparation, completion):
    relative = base.run_directory(order, method)
    directory = side / relative
    artifacts = run["artifacts"]
    main_config = run["config"]
    recorded_side = Path(main_config["run_dir"]).parents[2] / "depth1"
    overrides = READOUTS | {
        "run_dir": str(recorded_side / relative),
        "frozen_reference": str(recorded_side / "frozen-depth-1.json"),
    }
    config_path = directory / "config.json"
    config = base.read_json(config_path, preparation["configs"][f"{relative}/config.json"])
    if config != main_config | overrides:
        raise ValueError(f"Depth-1 config changes settings beyond the readout and output paths in {config_path}.")

    main_results_path = root / relative / "results.json"
    result = base.read_json(main_results_path, artifacts["results_sha256"])
    original_meta = {key: value for key, value in result["meta"].items() if key != "evaluator"}
    settings = original_meta["config"] | overrides
    replay_path = directory / "replay.json"
    replay = base.read_json(replay_path, preparation["files"][f"{relative}/replay.json"])
    if method == "fisher234":
        expected_replay = {
            "directory": main_config["run_dir"], "config": original_meta["config"],
            "evaluation": original_meta["evaluation"],
            "stages": {stage: {"file": f"stage-{stage}.pt", "sha256": digest}
                       for stage, digest in artifacts["checkpoint_sha256"].items()},
        }
    else:
        expected_replay = base.read_json(root / relative / "replay.json", artifacts["replay_sha256"])
    if replay != expected_replay:
        raise ValueError(f"Depth-1 replay sources differ from the main study checkpoints in {replay_path}.")

    training_path = directory / "training.json"
    training = base.read_json(training_path, preparation["files"][f"{relative}/training.json"])
    if training != {
        "done": len(base.STAGES), "scores": {}, "steps": result["steps"],
        "meta": original_meta | {"config": settings, "evaluation": meta["evaluation"]},
    }:
        raise ValueError(f"Depth-1 replay training metadata differs from the main study in {training_path}.")

    if {path.name for path in directory.glob("evaluation-*.json")} != {
        f"evaluation-{stage}-depth-1.json" for stage in base.STAGES
    }:
        raise ValueError(f"Unexpected depth-1 shard inventory in {directory}.")
    scores = result["scores"]
    scores["0"]["1"] = frozen
    evaluations = {}
    for stage in base.STAGES:
        name = f"evaluation-{stage}-depth-1.json"
        path = directory / name
        digest = completion["evaluations"][f"{relative}/{name}"]
        shard = base.read_json(path, digest)
        checkpoint = artifacts["checkpoint_sha256"][stage]
        if shard["_meta"].get("checkpoint_sha256") != checkpoint:
            raise ValueError(f"Checkpoint SHA-256 mismatch in {path}.")
        expected_meta = meta | {"config": settings, "stage": int(stage), "depth": 1, "checkpoint_sha256": checkpoint}
        if shard.keys() != {"_meta", "1"} or shard["_meta"] != expected_meta:
            raise ValueError(f"Unexpected depth-1 shard protocol in {path}.")
        validate_points(shard["1"], samples, path)
        scores[stage]["1"] = shard["1"]
        evaluations[stage] = artifacts["evaluation_sha256"][stage] | {"1": digest}

    order_tasks = result["meta"]["order"]
    full_metrics = summarize_run(scores, order_tasks, DEPTHS, main_config["train_depth"])["1"]
    panels = {
        stage: {"1": {task: point.get("panel", point) for task, point in depths["1"].items()}}
        for stage, depths in scores.items()
    }
    views = dict(run["views"])
    for view, cube, metrics in (("1", scores, full_metrics),
                                ("1_panel", panels, summarize_depth(panels, order_tasks, 1))):
        views[view] = {"metrics": metrics, "matrix": {
            stage: {task: cube[stage]["1"][task]["score"] for task in base.TASKS} for stage in base.STAGES
        }}
    return run | {
        "views": views, "artifacts": artifacts | {"evaluation_sha256": evaluations},
        "pass_at_1": {
            stage: {depth: pass_at_1(scores[stage][depth], f"{relative}, stage {stage}, depth {depth}")
                    for depth in DEPTH_KEYS}
            for stage in base.STAGES
        },
    }


def summarize(root):
    main = base.summarize(root)
    main_summary_sha256 = sha256(json_text(main).encode("utf-8")).hexdigest()
    main_summary_path = root / "report/summary.json"
    if main_summary_path.is_file():
        base.read_json(main_summary_path, main_summary_sha256)

    side = root / "depth1"
    preparation, completion, proof = read_side_receipts(root, side, main)
    protocol = main["protocol"]
    samples = protocol["samples"]
    meta = {"evaluation": protocol["evaluation"] | READOUTS, "evaluator": protocol["evaluator"]}
    frozen_path = side / "frozen-depth-1.json"
    frozen = base.read_json(frozen_path, completion["frozen_sha256"])
    if (frozen.keys() != {"meta", "scores"} or frozen["meta"] != meta
            or frozen["scores"].keys() != {"0"} or frozen["scores"]["0"].keys() != {"1"}):
        raise ValueError(f"Unexpected frozen depth-1 protocol in {frozen_path}.")
    frozen_points = frozen["scores"]["0"]["1"]
    validate_points(frozen_points, samples, frozen_path)
    original_frozen = base.read_json(root / "frozen-reference.json", main["provenance"]["frozen_reference_sha256"])
    all_frozen = original_frozen["scores"]["0"] | {"1": frozen_points}

    orders = {}
    for order, section in main["orders"].items():
        runs = {
            method: extend_run(root, side, order, method, run, meta, samples, frozen_points, preparation, completion)
            for method, run in section["runs"].items()
        }
        metrics = base.order_metrics(runs)
        for method, run in runs.items():
            views = run["views"]
            for depth in base.DEPTH_KEYS:
                metrics["depth_increments"][method][f"{depth}_minus_1"] = base.compare_views(views[depth], views["1"])
        orders[order] = {"task_order": section["task_order"], "runs": runs} | metrics

    frozen_accuracy = {depth: pass_at_1(all_frozen[depth], f"frozen reference, depth {depth}") for depth in DEPTH_KEYS}
    coverage = protocol["coverage"]
    shard_count = coverage["depth_shards"] + len(completion["evaluations"])
    return {
        "version": 1, "seed": main["seed"],
        "protocol": protocol | {
            "evaluation": meta["evaluation"],
            "coverage": coverage | {"depth_shards": shard_count, "score_cells": shard_count * len(base.TASKS)},
        },
        "provenance": main["provenance"] | {
            "main_summary_sha256": main_summary_sha256,
            "depth1": {"preparation": preparation, "completion": completion, "preflight": proof,
                       "completion_sha256": base.file_sha256(side / "completion.json")},
        },
        "orders": orders,
        "across_orders": base.across_orders(orders),
        "frozen": {depth: {"average": mean(point["score"] for point in all_frozen[depth].values()),
                           "by_task": {task: point["score"] for task, point in all_frozen[depth].items()}}
                   for depth in DEPTH_KEYS},
        "pass_at_1": {
            "accuracy_tasks": list(ACCURACY_TASKS), "attempts_per_example": 1, "temperature": 0,
            "examples_per_depth": frozen_accuracy["1"]["micro"]["count"], "frozen": frozen_accuracy,
        },
    }


def accuracy_cells(scores):
    return [
        *(base.percent(scores["by_task"][task]["pass_at_1"]) for task in ACCURACY_TASKS),
        base.percent(scores["macro"]), base.percent(scores["micro"]["pass_at_1"]),
    ]


def render_summary(summary):
    protocol = summary["protocol"]
    vllm = protocol["evaluator"]["packages"]["vllm"]["version"]
    lines = [
        "# TRACE hard spectral Fisher at inference depths 1–4", "",
        f"Frozen Ouro-1.4B, seed {summary['seed']}, both official TRACE task orders, and vLLM {vllm}. "
        "The treatment fits Fisher jointly at depths 2, 3, and 4. The control replays the archived "
        "checkpoints fit at depths 2 and 4. Both use nominal rank 8. "
        "Inference depth 1 replays the same 32 stage checkpoints with the same evaluator and test samples.", "",
        f"Each stage and the frozen model use all {protocol['full_examples_per_depth']:,} test examples "
        "at every inference depth. Final is the eight-task macro-average at stage 8. Immediate averages "
        "each task’s score just after its training stage. Backward transfer (BWT) averages final minus "
        "immediate scores for the first seven tasks. Scores are percentages and differences are percentage points.", "",
        "## Official TRACE scores", "",
    ]
    sections = [("Mean across both orders", summary["across_orders"])]
    sections.extend((f"Official order {order[-1]}", summary["orders"][order]) for order in base.ORDERS)
    delta_labels = ["Δ Final", "Δ Immediate", "Δ BWT"]
    for heading, section in sections:
        metric_rows = [
            [depth, label, *base.metric_cells(section["metrics"][method][depth])]
            for depth in DEPTH_KEYS for method, label in base.LABELS.items()
        ]
        control = section["comparisons"][base.COMPARISON]
        control_rows = [[depth, *base.metric_cells(control[depth], signed=True)] for depth in DEPTH_KEYS]
        depth_rows = []
        for later, earlier in DEPTH_PAIRS:
            for method, label in base.LABELS.items():
                delta = section["depth_increments"][method][f"{later}_minus_{earlier}"]
                depth_rows.append([f"{later} − {earlier}", label, *base.metric_cells(delta, signed=True),
                                   base.percent(delta["final_gain_over_frozen"], signed=True)])
        lines.extend([
            f"### {heading}", "",
            *_table(["Inference depth", "Method", *base.METRICS.values()], metric_rows), "",
            "#### Fisher (2, 3, 4) minus Fisher (2, 4) replay", "",
            *_table(["Inference depth", *delta_labels], control_rows), "",
            "#### Inference depth increments", "",
            *_table(["Depth change", "Method", *delta_labels, "Δ final gain over frozen"], depth_rows), "",
        ])

    pass_scores = summary["pass_at_1"]
    lines.extend([
        "## Pass@1 on the five TRACE accuracy tasks", "",
        "The pinned evaluator greedily generates one answer per example. Each task’s pass@1 is the fraction "
        f"of its examples whose answer satisfies the task’s accuracy rule. The five tasks contain "
        f"{pass_scores['examples_per_depth']:,} examples per depth. ScienceQA compares the first answer character. The other four accuracy "
        "tasks compare the scored answer string. Macro weights tasks equally and micro weights examples equally. "
        "MeetingBank uses ROUGE-L, Py150 uses edit similarity, and 20Minuten uses SARI in the official "
        "eight-task score. [TRACE Table 4](https://arxiv.org/pdf/2310.06762#page=16)", "",
        "The JSON includes exact correct counts, denominators, and sample ID digests for every stage and depth.", "",
        "### Frozen model", "",
    ])
    headers = ["Inference depth", *ACCURACY_TASKS, "Macro", "Micro"]
    frozen_rows = [[depth, *accuracy_cells(pass_scores["frozen"][depth]), base.percent(summary["frozen"][depth]["average"])]
                   for depth in DEPTH_KEYS]
    lines.extend([*_table([*headers, "Official eight-task score"], frozen_rows), "", "### After stage 8", ""])
    final_rows = []
    for order, section in summary["orders"].items():
        for method, label in base.LABELS.items():
            scores = section["runs"][method]["pass_at_1"][FINAL_STAGE]
            final_rows.extend([order[-1], label, depth, *accuracy_cells(scores[depth])] for depth in DEPTH_KEYS)
    lines.extend([*_table(["Official order", "Method", *headers], final_rows), ""])
    return "\n".join(lines)


def render_matrices(order, section):
    lines = [f"# TRACE full-test score matrices for official order {order[-1]}", "",
             "Scores are percentages. Columns follow official order 1. The training task is bold in each row.", ""]
    for depth in DEPTH_KEYS:
        lines.extend([f"## Inference depth {depth}", ""])
        for method, label in base.LABELS.items():
            matrix = section["runs"][method]["views"][depth]["matrix"]
            rows = []
            for stage, trained in zip(base.STAGES, section["task_order"], strict=True):
                cells = [base.percent(matrix[stage][task]) for task in base.TASKS]
                position = base.TASKS.index(trained)
                cells[position] = f"**{cells[position]}**"
                rows.append([f"{stage} · {trained}", *cells])
            lines.extend([f"### {label}", "", *_table(["Stage and training task", *base.TASKS], rows), ""])
    return "\n".join(lines)


def write_report(output, summary):
    documents = {
        "four-depth-summary.json": json_text(summary),
        "four-depth-summary.md": render_summary(summary),
    } | {f"{order}-four-depth-matrices.md": render_matrices(order, section)
         for order, section in summary["orders"].items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, content in documents.items():
        path = output / name
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        try:
            link(temporary, path)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Existing report differs at {path}.") from None
        finally:
            temporary.unlink()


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

"""Verify and report the eight-depth TRACE study from its JSON artifacts."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from os import link
from pathlib import Path
import re
from statistics import mean
from tempfile import NamedTemporaryFile

from looplora.metrics import summarize_depth, summarize_run
from looplora.report import _table


BUNDLE = Path(__file__).resolve().parent
EXPERIMENTS = BUNDLE.parent
prior = import_module("experiments.trace-spectral-fisher-all-depths-seed11.report")
four_depth, base = prior.four_depth, prior.base
preflight = import_module(f"experiments.{BUNDLE.name}.preflight")
ORDERS, STAGES, TASKS = base.ORDERS, base.STAGES, base.TASKS
DEPTHS = tuple(range(1, 9))
DEPTH_KEYS = tuple(map(str, DEPTHS))
TRAIN_DEPTH = 4
FISHER_DEPTHS = [2, 3, 4]
DEPTH_PAIRS = (*zip(DEPTHS[1:], DEPTHS), (8, TRAIN_DEPTH))
READOUTS = {"depths": list(DEPTHS), "primary_depths": list(DEPTHS)}
METHODS = {"fisher234": "Hard spectral Fisher (2, 3, 4)", "inflora": "Static InfLoRA"}
COMPARISON = "fisher234_minus_inflora"
HELPERS = (
    "trace-spectral-fisher-all-depths-seed11/runner.py",
    "trace-spectral-vllm-seed11/runner.py",
    "trace-spectral-vllm-seed11/preflight.py",
)
FROZEN = "frozen-reference.json"
FROZEN_SOURCE = f"reference/{FROZEN}"
BUDGET_FIELDS = ("task", "updates", "tokens", "padded_tokens", "epoch_target_tokens")
INFLORA_BUDGET = ("initialize_tokens", "memory_tokens", "threshold")


@dataclass(frozen=True)
class Recipe:
    config: dict
    training: dict
    identity: dict
    old_checkpoints: dict
    overrides: dict


def run_directory(order, method):
    return Path("train") / order / method


def read_recipes(index, template, archived_meta):
    recipes = {}
    for order in ORDERS:
        relative = f"reference/train/{order}/fisher234"
        config_name = f"{relative}/config.json"
        config_sha = template["files"][config_name]
        config = base.read_json(prior.TEMPLATE / config_name, config_sha)
        training_name = f"{relative}/training.json"
        training = base.read_json(prior.TEMPLATE / training_name, template["files"][training_name])
        identity = {"archive_index_sha256": prior.TEMPLATE_SHA256, "config_sha256": config_sha,
                    "config": f"{prior.TEMPLATE.name}/{config_name}"}
        stages = template["checkpoints"][order]["fisher234"]
        recipes[order, "fisher234"] = Recipe(config, training, identity, stages, {})

        control = prior.read_inflora_source(index, order, archived_meta)
        origin = EXPERIMENTS / f"trace-{order}-seed11"
        config_name = "configs/inflora.json"
        config_sha = control["original"]["config_sha256"]
        config = base.read_json(origin / config_name, config_sha)
        overrides = {key: control["config"][key] for key in archived_meta["evaluator"]["engine"]}
        overrides.update(eval_backend="vllm", full_task_grid=True)
        evaluation_config = f"reference/replay/{order}/inflora/config.json"
        identity = {"archive_index_sha256": control["original"]["index_sha256"], "config_sha256": config_sha,
                    "config": f"{origin.name}/{config_name}",
                    "vllm_evaluation_config_sha256": index["files"][evaluation_config]}
        recipes[order, "inflora"] = Recipe(config, control["training"], identity, control["replay"]["stages"], overrides)

    for (order, method), recipe in recipes.items():
        config = recipe.config
        settings = {"order": order, "seed": 11, "model": "ouro", "rank": 8, "train_depth": TRAIN_DEPTH,
                    "stage_limit": 0, "initial_stage_checkpoint": None, "method": preflight.METHODS[method]}
        if method == "fisher234":
            settings |= {"continuation": "zero", "spectral_fisher_depths": FISHER_DEPTHS}
        tasks = base.TASK_ORDERS["trace"][order]
        training = recipe.training
        if (any(config.get(key) != value for key, value in settings.items())
                or config.get("spectral_gamma", 1.) != 1.
                or training["done"] != len(STAGES) or training["steps"].keys() != set(STAGES)
                or any(training["steps"][stage]["task"] != task for stage, task in zip(STAGES, tasks, strict=True))
                or recipe.old_checkpoints.keys() != set(STAGES)
                or any(not base.is_digest(item["sha256"]) for item in recipe.old_checkpoints.values())):
            raise ValueError(f"Unexpected archived recipe or training budget for {order} {method}.")
    return recipes


def package_sha256():
    # Match looplora.run.source_hash without importing the training dependencies.
    digest = sha256()
    for path in sorted((EXPERIMENTS.parent / "looplora").glob("*.py")):
        digest.update(path.name.encode() + b"\0" + bytes.fromhex(base.file_sha256(path)))
    return digest.hexdigest()


def read_preparation(root, index, archived_meta, recipes):
    path = root / "preparation.json"
    receipt = base.read_json(path)
    fingerprint = package_sha256()
    if receipt.get("source_sha256") != fingerprint:
        raise ValueError(f"Training source SHA-256 mismatch in {path}.")
    script_digests = {f"{script}_sha256": base.file_sha256(BUNDLE / f"{script}.py")
                      for script in ("runner", "preflight")}
    expected = {
        "version": 1, "archive_sha256": base.ARCHIVE_SHA256, "template_archive_sha256": prior.TEMPLATE_SHA256,
        "manifest_sha256": index["manifest_sha256"], "source_sha256": fingerprint,
        "evaluation": archived_meta["evaluation"] | READOUTS,
        "evaluator": archived_meta["evaluator"] | {"source_sha256": fingerprint},
        "recipe_sources": {order: {method: recipes[order, method].identity for method in METHODS} for order in ORDERS},
        "helper_sha256": {name: base.file_sha256(EXPERIMENTS / name) for name in HELPERS}, "files": {},
    } | script_digests
    configs = receipt["configs"]
    config_names = {(run_directory(order, method) / "config.json").as_posix() for order, method in recipes}
    if (receipt != expected | {"configs": configs} or configs.keys() != config_names
            or not all(map(base.is_digest, configs.values()))):
        raise ValueError(f"Unexpected preparation receipt in {path}.")
    return receipt


def read_preflight(root, receipt):
    directory = root / "preflight"
    names = {f"{method}-depth-{depth}.json" for method in METHODS for depth in DEPTHS}
    if {path.name for path in directory.glob("*-depth-*.json")} != names:
        raise ValueError(f"Unexpected preflight proof inventory in {directory}.")
    proofs, digests = {}, {}
    for method in METHODS:
        config = (run_directory(ORDERS[0], method) / "config.json").as_posix()
        identity = {"formal_config_sha256": receipt["configs"][config],
                    "source_sha256": receipt["source_sha256"], "manifest_sha256": receipt["manifest_sha256"]}
        proofs[method] = {}
        for depth in DEPTHS:
            path = directory / f"{method}-depth-{depth}.json"
            proof = base.read_json(path)
            try:
                preflight.validate_proof(proof, method, depth, identity)
            except ValueError as error:
                raise ValueError(f"Invalid preflight proof in {path}. {error}") from error
            proofs[method][str(depth)] = proof
            digests[path.name] = base.file_sha256(path)
    return {"proofs": proofs, "sha256": digests}


def validate_grid(scores, samples, location, stages):
    if scores.keys() != set(stages):
        raise ValueError(f"Unexpected stage inventory in {location}.")
    for stage, depths in scores.items():
        if depths.keys() != set(DEPTH_KEYS):
            raise ValueError(f"Expected depths 1 through 8 at stage {stage} in {location}.")
        for depth, points in depths.items():
            four_depth.validate_points(points, samples, f"{location}, stage {stage}, depth {depth}")


def read_frozen(root, receipt, samples):
    path = root / FROZEN
    frozen = base.read_json(path)
    meta = {key: receipt[key] for key in ("evaluation", "evaluator")}
    if frozen.keys() != {"meta", "scores"} or frozen["meta"] != meta:
        raise ValueError(f"Unexpected frozen reference protocol in {path}.")
    validate_grid(frozen["scores"], samples, path, ("0",))
    names = {f"frozen-depth-{depth}.json" for depth in DEPTH_KEYS}
    if {path.name for path in root.glob("frozen-depth-*.json")} != names:
        raise ValueError(f"Unexpected frozen shard inventory in {root}.")
    digests = {}
    for depth in DEPTH_KEYS:
        shard = root / f"frozen-depth-{depth}.json"
        if base.read_json(shard) != {"meta": meta, "scores": {"0": {depth: frozen["scores"]["0"][depth]}}}:
            raise ValueError(f"Merged frozen reference differs from {shard}.")
        digests[depth] = base.file_sha256(shard)
    return frozen, digests


def validate_training_meta(meta, expected, path):
    worker = {key: meta[key] for key in ("git", "cuda_visible_devices")}
    gpu = worker["cuda_visible_devices"]
    if (meta != expected | worker or not re.fullmatch(r"[a-f0-9]{40}", worker["git"])
            or (gpu is not None and (not isinstance(gpu, str) or not gpu))):
        raise ValueError(f"Expected fresh training from the prepared source in {path}.")


def training_counts(steps, method):
    if method == "fisher234":
        return base.training_counts(steps)
    return {
        stage: {key: step[key] for key in base.COUNT_FIELDS} | {
            "epoch_target_tokens": [epoch["target_tokens"] for epoch in step["epochs"]],
            "inflora": step["inflora"],
        }
        for stage, step in steps.items()
    }


def verify_training(steps, reference, method, path):
    current, original = (training_counts(rows, method) for rows in (steps, reference))
    for stage, counts in current.items():
        expected = original[stage]
        epochs = steps[stage]["epochs"]
        epoch_numbers = list(range(1, len(expected["epoch_target_tokens"]) + 1))
        if (any(counts[key] != expected[key] for key in BUDGET_FIELDS)
                or any(type(counts[key]) is not int or counts[key] <= 0 for key in base.COUNT_FIELDS[1:])
                or [epoch["epoch"] for epoch in epochs] != epoch_numbers
                or any(type(epoch["target_tokens"]) is not int or epoch["target_tokens"] <= 0 for epoch in epochs)
                or sum(counts["epoch_target_tokens"]) != counts["tokens"]):
            raise ValueError(f"Training budget differs at stage {stage} in {path}.")
        if method == "fisher234":
            calibration = counts["calibration"]
            tokens = calibration["tokens"]
            if (counts != expected or counts["trainable_parameters"] != base.TRAINABLE_PARAMETERS
                    or type(tokens) is not int or tokens <= 0
                    or calibration["tokens_by_depth"] != dict.fromkeys(map(str, FISHER_DEPTHS), tokens)):
                raise ValueError(f"Hard rank-8 Fisher budget or calibration differs at stage {stage} in {path}.")
        else:
            stats = counts["inflora"]
            rank = {key: stats[key] for key in ("min_rank", "max_rank", "zero_rank_projections")}
            if (counts["trainable_parameters"] != prior.INFLORA_PARAMETERS
                    or rank != {"min_rank": 8, "max_rank": 8, "zero_rank_projections": 0}
                    or any(type(value) is not int for value in rank.values())
                    or any(stats[key] != expected["inflora"][key] for key in INFLORA_BUDGET)):
                raise ValueError(f"Original InfLoRA rank or activation budget differs at stage {stage} in {path}.")
    return current


def verify_shards(directory, result):
    names = {f"evaluation-{stage}-depth-{depth}.json" for stage in STAGES for depth in DEPTH_KEYS}
    if {path.name for path in directory.glob("evaluation-*.json")} != names:
        raise ValueError(f"Unexpected evaluation shard inventory in {directory}.")
    common = {key: result["meta"][key] for key in ("config", "evaluation", "evaluator")}
    checkpoints, digests = {}, {}
    for stage in STAGES:
        weights = directory / f"stage-{stage}.pt"
        checkpoint = base.file_sha256(weights) if weights.is_file() else None
        digests[stage] = {}
        for depth in DEPTH_KEYS:
            path = directory / f"evaluation-{stage}-depth-{depth}.json"
            shard = base.read_json(path)
            shard_meta = shard["_meta"]
            declared = shard_meta.get("checkpoint_sha256")
            if not base.is_digest(declared) or (checkpoint is not None and declared != checkpoint):
                raise ValueError(f"Checkpoint SHA-256 mismatch in {path}.")
            checkpoint = declared
            expected = common | {"stage": int(stage), "depth": int(depth), "checkpoint_sha256": checkpoint}
            if (any(type(shard_meta.get(key)) is not int for key in ("stage", "depth"))
                    or shard != {"_meta": expected, depth: result["scores"][stage][depth]}):
                raise ValueError(f"Results or protocol differ from {path}.")
            digests[stage][depth] = base.file_sha256(path)
        checkpoints[stage] = checkpoint
    return {"checkpoint_sha256": checkpoints, "evaluation_sha256": digests}


def score_views(result):
    scores, tasks = result["scores"], result["meta"]["order"]
    panel = {stage: {depth: {task: point.get("panel", point) for task, point in row.items()}
                     for depth, row in depths.items()} for stage, depths in scores.items()}
    views = {}
    for depth in DEPTH_KEYS:
        for key, cube, metrics in ((depth, scores, result["summary"][depth]),
                                   (f"{depth}_panel", panel, summarize_depth(panel, tasks, int(depth)))):
            views[key] = {"metrics": metrics, "matrix": {
                stage: {task: cube[stage][depth][task]["score"] for task in TASKS} for stage in STAGES
            }}
    return views


def read_run(root, order, method, receipt, frozen, samples, recipe):
    relative = run_directory(order, method)
    directory = root / relative
    config_relative = relative / "config.json"
    config_path = root / config_relative
    config_sha = receipt["configs"][config_relative.as_posix()]
    config = base.read_json(config_path, config_sha)
    paths = {key: config[key] for key in base.PATH_OVERRIDES}
    run_dir = Path(paths["run_dir"])
    updates = paths | READOUTS | recipe.overrides
    if (config != recipe.config | updates or not all(Path(value).is_absolute() for value in paths.values())
            or run_dir.parts[-3:] != relative.parts or Path(paths["frozen_reference"]) != run_dir.parents[2] / FROZEN):
        raise ValueError(f"Configuration differs from the locked {method} recipe in {config_path}.")

    training_path = directory / "training.json"
    training = base.read_json(training_path)
    meta, tasks = training["meta"], list(base.TASK_ORDERS["trace"][order])
    old_meta = {key: value for key, value in recipe.training["meta"].items() if key != "replay_of"}
    expected_meta = old_meta | {"config": old_meta["config"] | updates, "evaluation": receipt["evaluation"],
                                "source_sha256": receipt["source_sha256"], "torch": receipt["evaluator"]["torch_version"]}
    if (training.keys() != {"done", "meta", "steps", "scores"} or type(training["done"]) is not int
            or training["done"] != len(STAGES) or training["steps"].keys() != set(STAGES)
            or any(training["steps"][stage]["task"] != task for stage, task in zip(STAGES, tasks, strict=True))):
        raise ValueError(f"Expected eight completed stages in official {order} task order in {training_path}.")
    if (directory / "replay.json").exists() or training["scores"] != frozen["scores"]:
        raise ValueError(f"Expected fresh training with the common frozen reference in {training_path}.")
    started_path = directory / "started.json"
    validate_training_meta(base.read_json(started_path), expected_meta, started_path)
    validate_training_meta(meta, expected_meta, training_path)
    counts = verify_training(training["steps"], recipe.training["steps"], method, training_path)

    result_path = directory / "results.json"
    result = base.read_json(result_path)
    scores = result["scores"]
    if (result.keys() != {"meta", "scores", "steps", "summary"}
            or result["meta"] != meta | {"evaluator": receipt["evaluator"]}
            or result["steps"] != training["steps"] or scores["0"] != frozen["scores"]["0"]):
        raise ValueError(f"Results differ from the training record or frozen reference in {result_path}.")
    validate_grid(scores, samples, result_path, ("0", *STAGES))
    if result["summary"] != summarize_run(scores, tasks, DEPTHS, TRAIN_DEPTH):
        raise ValueError(f"Stored summary differs from the score grid in {result_path}.")
    artifacts = {f"{path.stem}_sha256": base.file_sha256(path)
                 for path in (started_path, training_path, result_path)}
    return {
        "config": config, "training_git": meta["git"], "training_source_sha256": meta["source_sha256"],
        "training_counts": counts, "views": score_views(result),
        "artifacts": artifacts | {"config_sha256": config_sha} | verify_shards(directory, result),
        "pass_at_1": {stage: {depth: four_depth.pass_at_1(scores[stage][depth], f"{result_path}, stage {stage}, depth {depth}")
                              for depth in DEPTH_KEYS} for stage in STAGES},
    }


def pass_delta(left, right):
    a, b = left["micro"], right["micro"]
    return {"macro": left["macro"] - right["macro"], "micro": {
        "correct": a["correct"] - b["correct"], "count": a["count"], "pass_at_1": a["pass_at_1"] - b["pass_at_1"],
    }}


def add_accuracy_deltas(section, pass_scores):
    for depth in DEPTH_KEYS:
        fisher, inflora = (pass_scores[method][STAGES[-1]][depth] for method in METHODS)
        section["comparisons"][COMPARISON][depth]["pass_at_1"] = pass_delta(fisher, inflora)
    for method, depths in section["depth_increments"].items():
        final = pass_scores[method][STAGES[-1]]
        for later, earlier in DEPTH_PAIRS:
            depths[f"{later}_minus_{earlier}"]["pass_at_1"] = pass_delta(final[str(later)], final[str(earlier)])
    return section


def order_metrics(runs):
    views = {method: run["views"] for method, run in runs.items()}
    section = {
        "metrics": {method: {view: data["metrics"] for view, data in entries.items()}
                    for method, entries in views.items()},
        "depth_increments": {
            method: {f"{later}_minus_{earlier}{suffix}":
                     base.compare_views(entries[f"{later}{suffix}"], entries[f"{earlier}{suffix}"])
                     for later, earlier in DEPTH_PAIRS for suffix in ("", "_panel")}
            for method, entries in views.items()
        },
        "comparisons": {COMPARISON: {view: base.compare_views(views["fisher234"][view], views["inflora"][view])
                                     for view in views["fisher234"]}},
    }
    return add_accuracy_deltas(section, {method: run["pass_at_1"] for method, run in runs.items()})


def pooled_accuracy(records):
    by_task = {}
    for task in four_depth.ACCURACY_TASKS:
        rows = [record["by_task"][task] for record in records]
        count = sum(row["count"] for row in rows)
        correct = sum(row["correct"] for row in rows)
        by_task[task] = {"correct": correct, "count": count, "pass_at_1": correct / count}
    count = sum(row["count"] for row in by_task.values())
    correct = sum(row["correct"] for row in by_task.values())
    return {"by_task": by_task, "macro": mean(row["pass_at_1"] for row in by_task.values()),
            "micro": {"correct": correct, "count": count, "pass_at_1": correct / count}}


def across_orders(orders):
    combined = base.across_orders(orders)
    combined["pass_at_1"] = {
        method: {stage: {depth: pooled_accuracy([orders[order]["runs"][method]["pass_at_1"][stage][depth]
                                                 for order in ORDERS])
                         for depth in DEPTH_KEYS} for stage in STAGES}
        for method in METHODS
    }
    return add_accuracy_deltas(combined, combined["pass_at_1"])


def summarize(root):
    index = base.read_json(base.ARCHIVE / "artifacts.json", base.ARCHIVE_SHA256)
    template = base.read_json(prior.TEMPLATE / "artifacts.json", prior.TEMPLATE_SHA256)
    archived_frozen = base.archive_json(index, FROZEN_SOURCE)
    recipes = read_recipes(index, template, archived_frozen["meta"])
    receipt = read_preparation(root, index, archived_frozen["meta"], recipes)
    samples = base.recorded_samples(archived_frozen["scores"]["0"])
    proof = read_preflight(root, receipt)
    frozen, frozen_shards = read_frozen(root, receipt, samples)

    orders, locations, fresh = {}, set(), []
    old = {item["sha256"] for recipe in recipes.values() for item in recipe.old_checkpoints.values()}
    old.update(item["sha256"] for stages in index["fresh_checkpoints"].values() for item in stages.values())
    for order in ORDERS:
        runs = {method: read_run(root, order, method, receipt, frozen, samples, recipes[order, method])
                for method in METHODS}
        orders[order] = {"task_order": list(base.TASK_ORDERS["trace"][order]), "runs": runs} | order_metrics(runs)
        for run in runs.values():
            fresh.extend(run["artifacts"]["checkpoint_sha256"].values())
            locations.add(tuple(run["config"][key] for key in ("manifest", "cache_dir", "frozen_reference")))
        for stage in STAGES:
            fisher, inflora = (run["training_counts"][stage] for run in runs.values())
            if any(fisher[key] != inflora[key] for key in BUDGET_FIELDS):
                raise ValueError(f"The methods used different training budgets at {order}, stage {stage}.")
    if len(locations) != 1:
        raise ValueError("Expected a common manifest, cache, and frozen reference for all four runs.")
    if len(fresh) != len(set(fresh)) or set(fresh) & old:
        raise ValueError("Expected distinct fresh checkpoint digests for all four runs and every stage.")

    frozen_points = frozen["scores"]["0"]
    accuracy_examples = sum(samples["full"][task]["count"] for task in four_depth.ACCURACY_TASKS)
    if accuracy_examples != 4902:
        raise ValueError("Expected 4,902 test examples on the official TRACE accuracy tasks.")
    run_count = len(recipes)
    shards = run_count * len(STAGES) * len(DEPTHS)
    return {
        "version": 1, "seed": index["seed"],
        "protocol": frozen["meta"] | {
            "samples": samples, "training_depth": TRAIN_DEPTH, "inference_depths": list(DEPTHS),
            "fisher_depths": FISHER_DEPTHS,
            "full_examples_per_depth": sum(point["count"] for point in samples["full"].values()),
            "panel_examples_per_depth": sum(point["count"] for point in samples["panel"].values()),
            "capacity": {
                "fisher234": {"total_rank": 8, "components_per_band": 2, "band_count": TRAIN_DEPTH,
                              "trainable_parameters_per_stage": base.TRAINABLE_PARAMETERS},
                "inflora": {"total_rank": 8, "trainable_parameters_per_stage": prior.INFLORA_PARAMETERS},
            },
            "coverage": {"runs": run_count, "fresh_runs": run_count, "replay_runs": 0,
                         "stages_per_run": len(STAGES), "depth_shards": shards, "score_cells": shards * len(TASKS)},
        },
        "provenance": {
            "preparation": receipt, "preparation_sha256": base.file_sha256(root / "preparation.json"),
            "frozen_reference_sha256": base.file_sha256(root / FROZEN), "frozen_shard_sha256": frozen_shards,
            "archived_frozen_reference_sha256": index["files"][FROZEN_SOURCE], "preflight": proof,
        },
        "orders": orders, "across_orders": across_orders(orders),
        "frozen": {depth: {"average": mean(point["score"] for point in points.values()),
                           "by_task": {task: point["score"] for task, point in points.items()}}
                   for depth, points in frozen_points.items()},
        "pass_at_1": {"accuracy_tasks": list(four_depth.ACCURACY_TASKS), "examples_per_depth": accuracy_examples,
                      "temperature": 0, "attempts_per_example": 1,
                      "frozen": {depth: four_depth.pass_at_1(points, f"frozen reference, depth {depth}")
                                 for depth, points in frozen_points.items()}},
    }


def accuracy_cells(accuracy, *, signed=False):
    micro = accuracy["micro"]
    return [base.percent(accuracy["macro"], signed=signed), base.percent(micro["pass_at_1"], signed=signed),
            f"{micro['correct']:+,}" if signed else f"{micro['correct']:,} / {micro['count']:,}"]


def render_summary(summary):
    protocol = summary["protocol"]
    version = protocol["evaluator"]["packages"]["vllm"]["version"]
    lines = [
        "# TRACE inference depths 1–8 after four-loop training", "",
        f"Both methods train fresh on each official TRACE order with frozen Ouro-1.4B and seed {summary['seed']}. "
        "Training uses four Ouro loops and nominal rank 8 per task and projection. Hard spectral Fisher calibrates "
        "at depths 2, 3, and 4. At loops 5–8, Ouro continues from the states produced by the four trained loops "
        "using frozen shared weights. Static InfLoRA uses its updated shared weights in every loop.", "",
        f"vLLM {version} scores every stage and depth on the same {protocol['full_examples_per_depth']:,} test examples. "
        f"The JSON includes the matched {protocol['panel_examples_per_depth']:,}-example panel. Archive checkpoints "
        "were used for backend preflight checks. All reported training stages use newly generated checkpoints.", "",
        "Final averages the eight task scores at stage 8. Immediate averages each task’s score just after its "
        "own training stage. Backward transfer (BWT) averages final minus immediate scores for the first seven "
        "tasks. Scores are percentages and differences are percentage points.", "",
        "Pass@1 uses one greedy answer per example on the five TRACE accuracy tasks. Macro weights tasks equally. "
        f"Micro weights all {summary['pass_at_1']['examples_per_depth']:,} examples equally. The across-order "
        "correct counts pool predictions for both orders. Pass@1 and its changes in the tables use stage 8. "
        "The JSON retains accuracy and correct counts for all stages and depths.", "",
    ]
    absolute = ["Pass@1 macro", "Pass@1 micro", "Correct / total"]
    delta = ["Δ Final", "Δ Immediate", "Δ BWT", "Δ Pass@1 macro", "Δ Pass@1 micro", "Δ correct"]
    sections = [("Mean across both orders", summary["across_orders"], summary["across_orders"]["pass_at_1"])]
    for order, section in summary["orders"].items():
        sections.append((f"Official order {order[-1]}", section,
                         {method: run["pass_at_1"] for method, run in section["runs"].items()}))
    for heading, section, accuracy in sections:
        rows = [[depth, label, *base.metric_cells(section["metrics"][method][depth]),
                 *accuracy_cells(accuracy[method][STAGES[-1]][depth])]
                for depth in DEPTH_KEYS for method, label in METHODS.items()]
        comparisons = section["comparisons"][COMPARISON]
        differences = [[depth, *base.metric_cells(comparisons[depth], signed=True),
                        *accuracy_cells(comparisons[depth]["pass_at_1"], signed=True)] for depth in DEPTH_KEYS]
        increments = []
        for later, earlier in DEPTH_PAIRS:
            for method, label in METHODS.items():
                change = section["depth_increments"][method][f"{later}_minus_{earlier}"]
                increments.append([f"{later} − {earlier}", label, *base.metric_cells(change, signed=True),
                                   *accuracy_cells(change["pass_at_1"], signed=True),
                                   base.percent(change["final_gain_over_frozen"], signed=True)])
        lines.extend([
            f"## {heading}", "", *_table(["Depth", "Method", *base.METRICS.values(), *absolute], rows), "",
            "### Hard spectral Fisher minus static InfLoRA", "", *_table(["Depth", *delta], differences), "",
            "### Added inference loops on the same checkpoints", "",
            *_table(["Depth change", "Method", *delta, "Δ final gain over frozen"], increments), "",
        ])
    lines.extend(["## Frozen model", "", *_table(["Depth", "Official score", *absolute], [
        [depth, base.percent(summary["frozen"][depth]["average"]), *accuracy_cells(summary["pass_at_1"]["frozen"][depth])]
        for depth in DEPTH_KEYS
    ]), ""])
    return "\n".join(lines)


def render_matrices(order, section):
    lines = [f"# TRACE full-test score matrices for official order {order[-1]}", "",
             "Scores are percentages. Columns follow official order 1. Each stage’s training task is bold.", ""]
    for depth in DEPTH_KEYS:
        lines.extend([f"## Inference depth {depth}", ""])
        for method, label in METHODS.items():
            matrix = section["runs"][method]["views"][depth]["matrix"]
            rows = []
            for stage, trained in zip(STAGES, section["task_order"], strict=True):
                cells = [base.percent(matrix[stage][task]) for task in TASKS]
                position = TASKS.index(trained)
                cells[position] = f"**{cells[position]}**"
                rows.append([f"{stage} · {trained}", *cells])
            lines.extend([f"### {label}", "", *_table(["Stage and training task", *TASKS], rows), ""])
    return "\n".join(lines)


def write_report(output, summary):
    documents = {"summary.json": four_depth.json_text(summary), "summary.md": render_summary(summary)}
    documents.update({f"{order}-matrices.md": render_matrices(order, section)
                      for order, section in summary["orders"].items()})
    output.mkdir(parents=True, exist_ok=True)
    for name, content in documents.items():
        path = output / name
        data = content.encode("utf-8")
        with NamedTemporaryFile(dir=output, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        try:
            link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing report differs at {path}.")
        finally:
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Formal run directory or relocated copy of its JSON artifacts.")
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

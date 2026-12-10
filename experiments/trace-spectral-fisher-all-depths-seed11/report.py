"""Verify and report four-depth TRACE hard spectral Fisher and static InfLoRA."""

import argparse
from hashlib import sha256
from importlib import import_module
from math import isfinite
from os import link
from pathlib import Path
import re
from statistics import mean
from tempfile import NamedTemporaryFile

from looplora.metrics import summarize_depth, summarize_run
from looplora.report import _table


BUNDLE = Path(__file__).resolve().parent
TEMPLATE = BUNDLE.parent / "trace-spectral-fisher-depths-seed11"
TEMPLATE_SHA256 = "54b15efcce0c10f2edd73237008280dda94c3b383eb8d890a67a024b4744a3ee"
PRIOR_SUMMARY = "report/four-depth-summary.json"
PRIOR_SUMMARY_SHA256 = "4165478ee83387257d0a0b0b5e0755c13fe059ff2433222ac49536d47ebe73b7"
four_depth = import_module(f"experiments.{TEMPLATE.name}.four_depth_report")
base = four_depth.base
ORDERS, STAGES, TASKS = base.ORDERS, base.STAGES, base.TASKS
DEPTHS, DEPTH_KEYS, DEPTH_PAIRS = four_depth.DEPTHS, four_depth.DEPTH_KEYS, four_depth.DEPTH_PAIRS
METHODS = {"fisher1234": "Hard spectral Fisher (1, 2, 3, 4)", "inflora": "Static InfLoRA (replay)"}
COMPARISON = "fisher1234_minus_inflora"
CANARY_STAGES = {"1", "2", "3"}
MODEL_REVISION = ["ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"]
FROZEN_REFERENCE = "frozen-reference.json"
PREFLIGHT_HELPERS = base.PREFLIGHT_HELPERS | {f"{study}/preflight.py" for study in (TEMPLATE.name, base.ARCHIVE.name)}
ARTIFACT_NAMES = ("config", "replay", "training", "results")
INFLORA_PARAMETERS = 786_432


def run_directory(order, method):
    mode = "train" if method == "fisher1234" else "replay"
    return f"{mode}/{order}/{method}"


def replay_sources(index, order):
    return {f"{name}_sha256": index["files"][f"reference/replay/{order}/inflora/{name}.json"]
            for name in ARTIFACT_NAMES}


def read_preparation(root, index, template, archived_meta):
    path = root / "preparation.json"
    receipt = base.read_json(path)
    files = {f"{run_directory(order, 'inflora')}/{name}.json"
             for order in ORDERS for name in ("replay", "training")}
    configs = {f"{run_directory(order, method)}/config.json" for order in ORDERS for method in METHODS}
    templates = {order: template["files"][f"reference/train/{order}/fisher234/config.json"] for order in ORDERS}
    expected = {
        "version": 1, "archive_sha256": base.ARCHIVE_SHA256, "template_archive_sha256": TEMPLATE_SHA256,
        "manifest_sha256": index["manifest_sha256"], "templates": templates,
        "replay_sources": {order: replay_sources(index, order) for order in ORDERS},
        "evaluator": archived_meta["evaluator"] | {"source_sha256": receipt["source_sha256"]},
    }
    helpers = receipt["preflight_helpers_sha256"]
    source_digests = {"runner.py": receipt["runner_sha256"], "preflight.py": receipt["preflight_sha256"]}
    if (any(receipt.get(key) != value for key, value in expected.items())
            or receipt["files"].keys() != files or receipt["configs"].keys() != configs
            or helpers.keys() != PREFLIGHT_HELPERS
            or not all(map(base.is_digest, (receipt["source_sha256"], *source_digests.values(),
                                           *helpers.values(), *receipt["files"].values(), *receipt["configs"].values())))):
        raise ValueError(f"Unexpected four-depth preparation receipt in {path}.")
    checked_files = {BUNDLE / name: digest for name, digest in source_digests.items()}
    checked_files.update({BUNDLE.parent / name: digest for name, digest in helpers.items()})
    for file, digest in checked_files.items():
        if base.file_sha256(file) != digest:
            raise ValueError(f"Preparation source SHA-256 mismatch in {file}.")
    return receipt


def validate_grid(scores, samples, location, stages):
    if scores.keys() != set(stages):
        raise ValueError(f"Unexpected stage inventory in {location}.")
    for stage, depths in scores.items():
        if depths.keys() != set(DEPTH_KEYS):
            raise ValueError(f"Expected depths 1, 2, 3, and 4 at stage {stage} in {location}.")
        for depth, points in depths.items():
            four_depth.validate_points(points, samples, f"{location}, stage {stage}, depth {depth}")


def read_frozen(root, meta, samples):
    path = root / FROZEN_REFERENCE
    frozen = base.read_json(path)
    if frozen.keys() != {"meta", "scores"} or frozen["meta"] != meta:
        raise ValueError(f"Unexpected common frozen evaluation protocol in {path}.")
    validate_grid(frozen["scores"], samples, path, ("0",))
    names = {f"frozen-depth-{depth}.json" for depth in DEPTH_KEYS}
    if {shard.name for shard in root.glob("frozen-depth-*.json")} != names:
        raise ValueError(f"Unexpected frozen shard inventory in {root}.")
    digests = {}
    for depth in DEPTH_KEYS:
        shard = root / f"frozen-depth-{depth}.json"
        if base.read_json(shard) != {"meta": meta, "scores": {"0": {depth: frozen["scores"]["0"][depth]}}}:
            raise ValueError(f"Merged frozen reference differs from {shard}.")
        digests[depth] = base.file_sha256(shard)
    return frozen, base.file_sha256(path), digests


def read_inflora_source(index, order, meta):
    relative = f"reference/replay/{order}/inflora"
    source = {name: base.archive_json(index, f"{relative}/{name}.json") for name in ARTIFACT_NAMES}
    training = source["training"]
    origin = BUNDLE.parent / f"trace-{order}-seed11"
    entry = index["archive_indices"][order]
    original = base.read_json(origin / "artifacts.json", entry["index_sha256"])
    method = original["methods"]["inflora"]
    template = base.read_json(origin / "configs/inflora.json", method["config_sha256"])
    result = base.read_json(origin / "reference/inflora/results.json", method["results_sha256"])
    archived_meta = result["meta"]
    checkpoint_dir = Path(entry["checkpoint_root"]) / method["archive_dir"]
    replay = {"directory": str(checkpoint_dir), "config": archived_meta["config"], "stages": method["stages"]}
    evaluator = meta["evaluator"]
    protocol = {"order": order, "model": "ouro", "method": "inflora", "seed": 11, "rank": 8, "train_depth": 4}
    if (source["replay"] != replay or method["method"] != "inflora"
            or any(template[key] != value or source["config"][key] != value for key, value in protocol.items())
            or template["run_dir"] != replay["directory"] or method["stages"].keys() != set(STAGES)
            or any(item["file"] != f"stage-{stage}.pt" or not base.is_digest(item["sha256"])
                   for stage, item in method["stages"].items())
            or original.get("order", "order1") != order or original["data_manifest_sha256"] != index["manifest_sha256"]
            or [original["model"][key] for key in ("repo", "revision")] != MODEL_REVISION
            or original["model"]["weights"]["model.safetensors"] != evaluator["hf_snapshot_weights_sha256"]
            or training["meta"]["order"] != list(base.TASK_ORDERS["trace"][order])
            or training["meta"]["evaluation"] != archived_meta["evaluation"] or training["meta"]["evaluation"] != meta["evaluation"]
            or training["meta"]["replay_of"] != method["results_sha256"]
            or training["meta"]["git"] != archived_meta["git"] or archived_meta["git"] != method["source_commit"]
            or training["meta"]["source_sha256"] != archived_meta["source_sha256"]
            or training["done"] != len(STAGES) or training["scores"] or training["steps"] != result["steps"]
            or source["results"]["meta"] != training["meta"] | {"evaluator": evaluator}
            or source["results"]["steps"] != training["steps"]):
        raise ValueError(f"The archived vLLM control differs from the original static InfLoRA source for {order}.")
    return source | {"original": {"index_sha256": entry["index_sha256"],
                                  "config_sha256": method["config_sha256"], "results_sha256": method["results_sha256"]}}


def verify_fresh_training(training, original, path):
    counts = base.training_counts(training["steps"])
    original_counts = base.training_counts(original["steps"])
    for stage, current in counts.items():
        expected = original_counts[stage]
        calibration = expected["calibration"]
        tokens = calibration["tokens"]
        if (type(tokens) is not int or tokens <= 0
                or calibration["tokens_by_depth"] != dict.fromkeys(map(str, base.ARCHIVED_DEPTHS), tokens)
                or current["calibration"] != calibration | {"tokens_by_depth": dict.fromkeys(DEPTH_KEYS, tokens)}):
            raise ValueError(f"Unexpected four-depth Fisher calibration targets at stage {stage} in {path}.")
        if current | {"calibration": calibration} != expected or current["trainable_parameters"] != base.TRAINABLE_PARAMETERS:
            raise ValueError(f"Training budget, spectral schedule, or adapter size differs at stage {stage} in {path}.")
    return counts


def inflora_training_counts(steps, path):
    counts = {}
    for stage, step in steps.items():
        inflora = step["inflora"]
        if (step["trainable_parameters"] != INFLORA_PARAMETERS or inflora["min_rank"] != 8
                or inflora["max_rank"] != 8 or inflora["zero_rank_projections"] != 0):
            raise ValueError(f"Unexpected original InfLoRA rank or adapter size at stage {stage} in {path}.")
        counts[stage] = {key: step[key] for key in base.COUNT_FIELDS} | {
            "epoch_target_tokens": [epoch["target_tokens"] for epoch in step["epochs"]], "inflora": inflora,
        }
    return counts


def verify_shards(directory, result, replay_stages):
    names = {f"evaluation-{stage}-depth-{depth}.json" for stage in STAGES for depth in DEPTH_KEYS}
    if {path.name for path in directory.glob("evaluation-*.json")} != names:
        raise ValueError(f"Unexpected evaluation shard inventory in {directory}.")
    common = {key: result["meta"][key] for key in ("config", "evaluation", "evaluator")}
    checkpoints, shards = {}, {}
    for stage in STAGES:
        weights = directory / f"stage-{stage}.pt"
        checkpoint = replay_stages[stage]["sha256"] if replay_stages is not None else None
        if weights.is_file():
            digest = base.file_sha256(weights)
            if checkpoint is not None and digest != checkpoint:
                raise ValueError(f"Checkpoint SHA-256 mismatch in {weights}.")
            checkpoint = digest
        shards[stage] = {}
        for depth in DEPTH_KEYS:
            path = directory / f"evaluation-{stage}-depth-{depth}.json"
            shard = base.read_json(path)
            digest = shard["_meta"]["checkpoint_sha256"]
            if not base.is_digest(digest) or (checkpoint is not None and digest != checkpoint):
                raise ValueError(f"Checkpoint SHA-256 mismatch in {path}.")
            checkpoint = digest
            expected = common | {"stage": int(stage), "depth": int(depth), "checkpoint_sha256": checkpoint}
            if shard != {"_meta": expected, depth: result["scores"][stage][depth]}:
                raise ValueError(f"Results or protocol differ from {path}.")
            shards[stage][depth] = base.file_sha256(path)
        checkpoints[stage] = checkpoint
    return {"checkpoint_sha256": checkpoints, "evaluation_sha256": shards}


def score_views(result):
    scores, tasks = result["scores"], result["meta"]["order"]
    panels = {stage: {depth: {task: point.get("panel", point) for task, point in row.items()}
                      for depth, row in depths.items()} for stage, depths in scores.items()}
    views = {}
    for depth in DEPTH_KEYS:
        for cube, view, metrics in ((scores, depth, result["summary"][depth]),
                                    (panels, f"{depth}_panel", summarize_depth(panels, tasks, int(depth)))):
            views[view] = {"metrics": metrics, "matrix": {
                stage: {task: cube[stage][depth][task]["score"] for task in TASKS} for stage in STAGES
            }}
    return views


def read_run(root, order, method, receipt, frozen, samples, template, original, source=None):
    relative = run_directory(order, method)
    directory = root / relative
    fresh = method == "fisher1234"
    config_path = directory / "config.json"
    config = base.read_json(config_path, receipt["configs"][f"{relative}/config.json"])
    paths = {key: config[key] for key in base.PATH_OVERRIDES}
    run_dir = Path(paths["run_dir"])
    overrides = paths | four_depth.READOUTS
    if fresh:
        overrides["spectral_fisher_depths"] = list(DEPTHS)
    if (config != template | overrides or not all(Path(value).is_absolute() for value in paths.values())
            or run_dir.parts[-3:] != Path(relative).parts
            or Path(paths["frozen_reference"]) != run_dir.parents[2] / FROZEN_REFERENCE):
        raise ValueError(f"Configuration differs from the locked {method} recipe in {config_path}.")

    training_path = directory / "training.json"
    training = base.read_json(training_path, receipt["files"].get(f"{relative}/training.json"))
    meta, archived_meta = training["meta"], original["meta"]
    settings = archived_meta["config"] | overrides
    expected = archived_meta | {"config": settings, "evaluation": frozen["meta"]["evaluation"]}
    tasks = list(base.TASK_ORDERS["trace"][order])
    if (training.keys() != {"done", "meta", "steps", "scores"} or training["done"] != len(STAGES)
            or training["steps"].keys() != set(STAGES)
            or any(training["steps"][stage]["task"] != task for stage, task in zip(STAGES, tasks, strict=True))):
        raise ValueError(f"Expected eight completed stages in official {order} task order in {training_path}.")

    replay_path = directory / "replay.json"
    artifacts = {f"{name}_sha256": base.file_sha256(directory / f"{name}.json")
                 for name in ("config", "training", "results")}
    replay_stages = None
    if fresh:
        expected.update(source_sha256=receipt["source_sha256"], torch=receipt["evaluator"]["torch_version"],
                        git=meta["git"], cuda_visible_devices=meta["cuda_visible_devices"])
        if (meta != expected or not re.fullmatch(r"[a-f0-9]{40}", meta["git"])
                or training["scores"] != frozen["scores"] or replay_path.exists()):
            raise ValueError(f"Expected fresh Fisher training with the common frozen reference in {training_path}.")
        counts = verify_fresh_training(training, original, training_path)
    else:
        replay_sha = receipt["files"][f"{relative}/replay.json"]
        replay = base.read_json(replay_path, replay_sha)
        expected_replay = source["replay"] | {"directory": replay["directory"], "evaluation": archived_meta["evaluation"]}
        if replay != expected_replay or not Path(replay["directory"]).is_absolute():
            raise ValueError(f"Replay configuration or checkpoint digests differ from the original InfLoRA in {replay_path}.")
        expected["replay_of"] = receipt["replay_sources"][order]["results_sha256"]
        if meta != expected or training["scores"] or training["steps"] != original["steps"]:
            raise ValueError(f"Replay training record differs from the original InfLoRA in {training_path}.")
        counts = inflora_training_counts(training["steps"], training_path)
        artifacts |= {"replay_sha256": replay_sha, "original": source["original"]}
        replay_stages = replay["stages"]

    result_path = directory / "results.json"
    result = base.read_json(result_path)
    scores = result["scores"]
    if (result.keys() != {"meta", "scores", "steps", "summary"}
            or result["meta"] != meta | {"evaluator": frozen["meta"]["evaluator"]}
            or result["steps"] != training["steps"] or scores["0"] != frozen["scores"]["0"]):
        raise ValueError(f"Results differ from the training record or common frozen reference in {result_path}.")
    validate_grid(scores, samples, result_path, ("0", *STAGES))
    if result["summary"] != summarize_run(scores, tasks, DEPTHS, template["train_depth"]):
        raise ValueError(f"Stored summary differs from the score grid in {result_path}.")
    return {
        "config": config, "training_git": meta["git"], "training_source_sha256": meta["source_sha256"],
        "training_counts": counts, "views": score_views(result),
        "artifacts": artifacts | verify_shards(directory, result, replay_stages),
        "pass_at_1": {stage: {depth: four_depth.pass_at_1(scores[stage][depth], f"{result_path}, stage {stage}, depth {depth}")
                              for depth in DEPTH_KEYS} for stage in STAGES},
    }


def within(value, low, high=float("inf")):
    return type(value) in (int, float) and isfinite(value) and low <= value <= high


def verify_preflight(root, receipt, frozen_reference_sha, runs):
    baseline, control = (run_directory(ORDERS[0], method) for method in METHODS)
    common = {"status": "passed", "rank": 8, "source_sha256": receipt["source_sha256"],
              "manifest_sha256": receipt["manifest_sha256"]}
    hard_id = common | {"formal_config_sha256": receipt["configs"][f"{baseline}/config.json"],
                        "frozen_reference_sha256": frozen_reference_sha}
    static_id = common | {"formal_config_sha256": receipt["configs"][f"{control}/config.json"],
                          "replay_sha256": receipt["files"][f"{control}/replay.json"], "static_update_rank": 8}
    directory = root / "preflight"
    path = directory / "training-proof.json"
    training = base.read_json(path)
    training_sha = base.file_sha256(path)
    hashes = training["stage_checkpoint_sha256"]
    calibration = training["calibration_tokens_by_stage"]
    nonzero = training["min_nonzero_components_by_loop"]
    if (any(training.get(key) != value for key, value in hard_id.items())
            or training["max_encoded_training_length"] != 2048 or training["nominal_components_by_loop"] != [2] * 4
            or len(nonzero) != 4 or any(type(count) is not int or not 0 <= count <= 2 for count in nonzero)
            or hashes.keys() != CANARY_STAGES or not all(map(base.is_digest, hashes.values()))
            or len(set(hashes.values())) != len(CANARY_STAGES) or calibration.keys() != CANARY_STAGES
            or any(counts.keys() != set(DEPTH_KEYS) or len(set(counts.values())) != 1
                   or any(type(number) is not int or number <= 0 for number in counts.values())
                   for counts in calibration.values())):
        raise ValueError(f"Unexpected hard spectral training proof in {path}.")

    proofs = {"training": training, "depths": {method: {} for method in METHODS}}
    digests = {"training-proof.json": training_sha}
    for depth in DEPTHS:
        hard_bands = tuple(band for band in (depth, depth + 1) if band <= DEPTHS[-1])
        for method in METHODS:
            hard = method == "fisher1234"
            name = f"depth-{depth}.json" if hard else f"inflora-depth-{depth}.json"
            path = directory / name
            proof = base.read_json(path)
            identity = (hard_id if hard else static_id) | {
                "depth": depth, "rank_capacity_per_projection": 16 if hard else 0,
                "transformers_reference_sdpa_kernel": "MATH", "prompt_count": 4,
            }
            errors = {"first", "last", "reloaded"}
            if hard:
                identity |= {"training_proof_sha256": training_sha, "stage_checkpoint_sha256": hashes}
                errors.update(f"without_band_{band}" for band in hard_bands)
            else:
                static_checkpoints = runs[method]["artifacts"]["checkpoint_sha256"]
                identity["stage_checkpoint_sha256"] = {stage: static_checkpoints[stage] for stage in (STAGES[0], STAGES[-1])}
            if (any(proof.get(key) != value for key, value in identity.items())
                    or proof["hf_max_logprob_errors"].keys() != errors
                    or any(not within(value, 0., .5) for value in proof["hf_max_logprob_errors"].values())
                    or not within(proof["different_stage_max_logprob_change"], .005)
                    or not within(proof["reload_max_logprob_error"], 0., .05)
                    or type(proof["target_count"]) is not int or proof["target_count"] <= 0):
                raise ValueError(f"Unexpected checkpoint restore or backend parity proof in {path}.")
            if hard:
                for field in ("band_ablation_max_logprob_changes", "hf_band_ablation_max_logprob_changes"):
                    changes = proof[field]
                    if (changes.keys() != set(map(str, hard_bands))
                            or not within(changes[str(depth)], .005)
                            or (len(hard_bands) > 1 and not within(changes[str(depth + 1)], 0., 1e-5))):
                        raise ValueError(f"Unexpected active or omitted spectral-band ablation in {path}.")
            proofs["depths"][method][str(depth)] = proof
            digests[name] = base.file_sha256(path)
    return {"proofs": proofs, "sha256": digests}


def order_metrics(runs):
    views = {method: run["views"] for method, run in runs.items()}
    return {
        "metrics": {method: {view: data["metrics"] for view, data in entries.items()} for method, entries in views.items()},
        "depth_increments": {
            method: {f"{later}_minus_{earlier}": base.compare_views(entries[str(later)], entries[str(earlier)])
                     for later, earlier in DEPTH_PAIRS}
            for method, entries in views.items()
        },
        "comparisons": {COMPARISON: {view: base.compare_views(views["fisher1234"][view], views["inflora"][view])
                                     for view in views["fisher1234"]}},
    }


def prior_fisher_reference(index, samples, meta, orders):
    summary = base.read_json(TEMPLATE / PRIOR_SUMMARY, PRIOR_SUMMARY_SHA256)
    rebuilt = four_depth.summarize(TEMPLATE / "reference")
    if (index["files"][PRIOR_SUMMARY] != PRIOR_SUMMARY_SHA256 or summary != rebuilt
            or sha256(four_depth.json_text(rebuilt).encode("utf-8")).hexdigest() != PRIOR_SUMMARY_SHA256
            or summary["protocol"]["samples"] != samples or summary["protocol"]["evaluation"] != meta["evaluation"]
            or summary["protocol"]["evaluator"] | {"source_sha256": meta["evaluator"]["source_sha256"]} != meta["evaluator"]):
        raise ValueError("The archived four-depth Fisher (2, 3, 4) results use incompatible samples or protocol.")
    comparisons = {}
    for order, section in orders.items():
        earlier, current = summary["orders"][order]["runs"]["fisher234"]["views"], section["runs"]["fisher1234"]["views"]
        comparisons[order] = {}
        for depth in DEPTH_KEYS:
            archived, fresh = earlier[depth]["metrics"], current[depth]["metrics"]
            comparisons[order][depth] = {metric: fresh[metric] - archived[metric] for metric in base.METRICS}
    return {"archive_sha256": TEMPLATE_SHA256, "summary_sha256": PRIOR_SUMMARY_SHA256,
            "fisher1234_minus_archived_fisher234": comparisons}


def summarize(root):
    index = base.read_json(base.ARCHIVE / "artifacts.json", base.ARCHIVE_SHA256)
    template_index = base.read_json(TEMPLATE / "artifacts.json", TEMPLATE_SHA256)
    if (index["version"] != 1 or index["seed"] != 11 or index["orders"] != list(ORDERS)
            or index["depths"] != list(base.ARCHIVED_DEPTHS) or index["model_revision"] != MODEL_REVISION
            or index["evaluator"] != {"backend": "vllm", "version": "0.18.0"}
            or template_index["hard_fisher_archive_sha256"] != base.ARCHIVE_SHA256
            or template_index["manifest_sha256"] != index["manifest_sha256"]):
        raise ValueError("Unexpected archived TRACE seed, model, manifest, or evaluator.")

    archived_frozen_path = f"reference/{FROZEN_REFERENCE}"
    archived_frozen = base.archive_json(index, archived_frozen_path)
    receipt = read_preparation(root, index, template_index, archived_frozen["meta"])
    samples = base.recorded_samples(archived_frozen["scores"]["0"])
    meta = {"evaluation": archived_frozen["meta"]["evaluation"] | four_depth.READOUTS, "evaluator": receipt["evaluator"]}
    frozen, frozen_sha, frozen_shards = read_frozen(root, meta, samples)

    orders, locations, fresh_hashes, previous_hashes = {}, set(), [], set()
    for order in ORDERS:
        template_path = f"reference/train/{order}/fisher234/config.json"
        template = base.read_json(TEMPLATE / template_path, template_index["files"][template_path])
        _, old_fisher, old_stages = base.read_source_run(index, order, archived_frozen)
        control = read_inflora_source(index, order, archived_frozen["meta"])
        runs = {
            "fisher1234": read_run(root, order, "fisher1234", receipt, frozen, samples, template, old_fisher),
            "inflora": read_run(root, order, "inflora", receipt, frozen, samples, control["config"], control["training"], control),
        }
        orders[order] = {"task_order": list(base.TASK_ORDERS["trace"][order]), "runs": runs} | order_metrics(runs)
        fresh_hashes.extend(runs["fisher1234"]["artifacts"]["checkpoint_sha256"].values())
        previous_hashes.update(item["sha256"] for item in old_stages.values())
        previous_hashes.update(item["sha256"] for item in template_index["checkpoints"][order]["fisher234"].values())
        previous_hashes.update(runs["inflora"]["artifacts"]["checkpoint_sha256"].values())
        locations.update(tuple(run["config"][key] for key in ("manifest", "cache_dir", "frozen_reference"))
                         for run in runs.values())
    if len(locations) != 1:
        raise ValueError("Expected a common manifest, model cache, and frozen reference for all four runs.")
    if len(set(fresh_hashes)) != len(fresh_hashes) or set(fresh_hashes) & previous_hashes:
        raise ValueError("Expected distinct fresh checkpoints for every stage in both orders.")

    preflight = verify_preflight(root, receipt, frozen_sha, orders[ORDERS[0]]["runs"])
    frozen_points = frozen["scores"]["0"]
    pass_at_1 = {depth: four_depth.pass_at_1(points, f"frozen reference, depth {depth}")
                 for depth, points in frozen_points.items()}
    accuracy_examples = sum(samples["full"][task]["count"] for task in four_depth.ACCURACY_TASKS)
    if accuracy_examples != 4902:
        raise ValueError("Expected 4,902 test examples on the official TRACE accuracy tasks.")
    run_count = len(ORDERS) * len(METHODS)
    shards = run_count * len(STAGES) * len(DEPTHS)
    return {
        "version": 1, "seed": index["seed"],
        "protocol": meta | {
            "samples": samples, "full_examples_per_depth": sum(point["count"] for point in samples["full"].values()),
            "panel_examples_per_depth": sum(point["count"] for point in samples["panel"].values()),
            "fisher_depths": list(DEPTHS),
            "capacity": {
                "fisher1234": {"total_rank": 8, "components_per_band": 2, "band_count": 4,
                               "trainable_parameters_per_stage": base.TRAINABLE_PARAMETERS},
                "inflora": {"total_rank": 8, "trainable_parameters_per_stage": INFLORA_PARAMETERS},
            },
            "coverage": {"runs": run_count, "fresh_runs": len(ORDERS), "replay_runs": len(ORDERS),
                         "stages_per_run": len(STAGES), "depth_shards": shards, "score_cells": shards * len(TASKS)},
        },
        "provenance": {
            "preparation": receipt, "preparation_sha256": base.file_sha256(root / "preparation.json"),
            "frozen_reference_sha256": frozen_sha, "frozen_shard_sha256": frozen_shards,
            "archived_frozen_reference_sha256": index["files"][archived_frozen_path], "preflight": preflight,
        },
        "orders": orders, "across_orders": base.across_orders(orders),
        "frozen": {depth: {"average": mean(point["score"] for point in points.values()),
                           "by_task": {task: point["score"] for task, point in points.items()}}
                   for depth, points in frozen_points.items()},
        "pass_at_1": {"accuracy_tasks": list(four_depth.ACCURACY_TASKS), "attempts_per_example": 1, "temperature": 0,
                      "examples_per_depth": accuracy_examples, "frozen": pass_at_1},
        "prior_fisher_reference": prior_fisher_reference(template_index, samples, meta, orders),
    }


def render_summary(summary):
    protocol = summary["protocol"]
    version = protocol["evaluator"]["packages"]["vllm"]["version"]
    lines = [
        "# TRACE hard spectral Fisher and static InfLoRA at inference depths 1–4", "",
        f"Both official TRACE task orders use frozen Ouro-1.4B, seed {summary['seed']}, and vLLM {version}. "
        "Hard spectral Fisher trains from the frozen model and jointly calibrates Fisher at depths 1 through 4. "
        "Static InfLoRA replays the original archived checkpoints. Each uses rank 8 per task and projection. "
        "The Spectral Fisher and InfLoRA stages use 1,573,248 and 786,432 trainable parameters, respectively.", "",
        f"Every checkpoint and the frozen model use the same {protocol['full_examples_per_depth']:,} test examples "
        f"at each depth. The JSON retains the {protocol['panel_examples_per_depth']:,}-example nested panel.", "",
        "Final averages the eight task scores at stage 8. Immediate averages each task’s score just after its own "
        "training stage. Backward transfer (BWT) averages final minus immediate scores for the first seven tasks. "
        "Scores use percentages. Differences use percentage points.", "",
        "## Official TRACE scores", "",
    ]
    sections = [("Mean across both orders", summary["across_orders"])]
    sections.extend((f"Official order {order[-1]}", summary["orders"][order]) for order in ORDERS)
    delta_labels = ["Δ Final", "Δ Immediate", "Δ BWT"]
    for heading, section in sections:
        values = [[depth, label, *base.metric_cells(section["metrics"][method][depth])]
                  for depth in DEPTH_KEYS for method, label in METHODS.items()]
        comparison = section["comparisons"][COMPARISON]
        deltas = [[depth, *base.metric_cells(comparison[depth], signed=True)] for depth in DEPTH_KEYS]
        increments = []
        for later, earlier in DEPTH_PAIRS:
            for method, label in METHODS.items():
                delta = section["depth_increments"][method][f"{later}_minus_{earlier}"]
                increments.append([f"{later} − {earlier}", label, *base.metric_cells(delta, signed=True),
                                   base.percent(delta["final_gain_over_frozen"], signed=True)])
        lines.extend([
            f"### {heading}", "",
            *_table(["Inference depth", "Method", *base.METRICS.values()], values), "",
            "#### Hard spectral Fisher minus static InfLoRA", "",
            *_table(["Inference depth", *delta_labels], deltas), "",
            "#### Inference depth increments on the same test samples", "",
            *_table(["Depth change", "Method", *delta_labels, "Δ final gain over frozen"], increments), "",
        ])

    accuracy = summary["pass_at_1"]
    headers = ["Inference depth", *four_depth.ACCURACY_TASKS, "Macro", "Micro", "Correct / total"]
    lines.extend([
        "## Pass@1 on the five TRACE accuracy tasks", "",
        f"The evaluator greedily generates one answer for each of the {accuracy['examples_per_depth']:,} examples. "
        "ScienceQA compares the first answer character. The other four accuracy tasks compare the scored answer string. "
        "Macro weights tasks equally and micro weights examples equally. The official eight-task score also includes "
        "ROUGE-L for MeetingBank, edit similarity for Py150, and SARI for 20Minuten.", "",
        "The JSON includes correct counts, denominators, and sample ID digests for every stage and depth.", "",
        "### Frozen model", "",
    ])

    def accuracy_row(depth, scores):
        micro = scores["micro"]
        return [depth, *four_depth.accuracy_cells(scores), f"{micro['correct']:,} / {micro['count']:,}"]

    lines.extend([*_table([*headers, "Official eight-task score"], [
        [*accuracy_row(depth, accuracy["frozen"][depth]), base.percent(summary["frozen"][depth]["average"])]
        for depth in DEPTH_KEYS
    ]), "", "### After stage 8", ""])
    final_rows = [[order[-1], label, *accuracy_row(depth, summary["orders"][order]["runs"][method]["pass_at_1"][STAGES[-1]][depth])]
                  for order in ORDERS for method, label in METHODS.items() for depth in DEPTH_KEYS]
    lines.extend([*_table(["Official order", "Method", *headers], final_rows), ""])

    reference = summary["prior_fisher_reference"]["fisher1234_minus_archived_fisher234"]
    reference_rows = [[order[-1], depth, *base.metric_cells(reference[order][depth], signed=True)]
                      for order in ORDERS for depth in DEPTH_KEYS]
    lines.extend([
        "## Difference from the archived Fisher (2, 3, 4) run", "",
        "These descriptive differences compare the new Fisher run against the completed three-calibration-depth "
        "run at matched inference depths and on the same test examples.", "",
        *_table(["Official order", "Inference depth", *delta_labels], reference_rows), "",
    ])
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
                raise ValueError(f"Existing report differs at {path}.") from None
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

"""Audit and report the seven depth-four continual learning runs per benchmark."""

import argparse
from dataclasses import asdict
from decimal import Decimal, ROUND_HALF_UP
from importlib import import_module
import json
from pathlib import Path
from statistics import mean

from looplora.crg_scoring import CRG_TASKS, score_crg_example
from looplora.data import ORDERS
from looplora.deferred import _read_json, _sample_identity, _validate_point
from looplora.metrics import summarize_depth, summarize_run
from looplora.report import _table
from looplora.reproduce import require_digest, saved_settings
from looplora.run import Config, dataset_hash, load_rows, measured_score, signature_for_evaluation, verify_split_hash, write_json
from looplora.scoring import task_metric


EXPERIMENTS = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/data0/ziyi/looplora")
TRACE_ORDER = "order1"
CRG_ORDER = "algorithmic"
DEPTH = 4
DEPTH_KEY = str(DEPTH)
SEED = 11
LABELS = {
    "lora": "LoRA", "o-lora": "O-LoRA", "sd-lora": "SD-LoRA", "inflora": "InfLoRA",
    "hide-prompt": "HiDe-Prompt", "coda-prompt": "CODA-Prompt", "ours": "Ours",
}
TRACE_REPLAYS = ("lora", "o-lora", "sd-lora", "inflora")
CRG_REUSES = {"o-lora": "o_lora", "sd-lora": "sd_lora", "inflora": "inflora", "ours": "looplora"}
IMPLEMENTATIONS = {"lora": "lora", "o-lora": "o_lora", "sd-lora": "sd_lora", "inflora": "inflora",
                   "ours": "looplora_spectral"}
PROMPT_METHODS = ("hide-prompt", "coda-prompt")
EXPOSURE_FIELDS = ("train_examples", "example_exposures", "updates", "tokens")
ARCHIVES = {
    "trace-order1-seed11": "ea25bef54fc4aca3efb12163b61f736560f7e1c1eb645fa8d9ed23558b1cb513",
    "trace-spectral-vllm-seed11": "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282",
    "trace-spectral-rank32-seed11": "95db0cc1405959379d5ef847d4a39c73df2a313fcfcfd79a5dc9f88704624cb6",
    "crg-algorithmic-seed11": "14d3a9615625d7d327a731f34bfa751b3c1fb5333bdd1202f52a868793afb53e",
}


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def validate_row(row, identities, location):
    if not isinstance(row, dict) or row.keys() != identities.keys():
        raise ValueError(f"Unexpected task coverage in {location}.")
    for task, point in row.items():
        _validate_point(point, identities[task], f"{location}, {task}")
        if type(point["count"]) is not int:
            raise ValueError(f"Invalid sample count in {location}, {task}.")
        if not 0 <= point["score"] <= 1:
            raise ValueError(f"Score outside [0, 1] in {location}, {task}.")
        if task in CRG_TASKS and (type(point.get("correct")) is not int or type(point.get("format_valid")) is not int
                                 or not 0 <= point["correct"] <= point["format_valid"] <= point["count"]
                                 or point["score"] != point["correct"] / point["count"]):
            raise ValueError(f"Invalid CRG correctness or format counts in {location}, {task}.")


def validate_grid(matrix, identities, location):
    stages = {str(stage) for stage in range(1, len(identities) + 1)}
    if not isinstance(matrix, dict) or matrix.keys() != stages:
        raise ValueError(f"Unexpected stage coverage in {location}.")
    for stage, row in matrix.items():
        validate_row(row, identities, f"{location}, stage {stage}")


def audit_predictions(path, task, examples, point):
    require_digest(path, point.get("predictions_sha256"))
    records = json.loads(path.read_bytes())
    if not isinstance(records, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str)
        or not isinstance(row.get("prediction"), str) or row.get("finish_reason") not in ("stop", "length")
        for row in records
    ):
        raise ValueError(f"Invalid prediction records in {path}.")
    if _sample_identity(records) != _sample_identity(examples):
        raise ValueError(f"Prediction sample IDs differ from the test split in {path}.")
    predictions = [row["prediction"] for row in records]
    outcomes = None
    if task in CRG_TASKS:
        outcomes = [score_crg_example(task, prediction, example)
                    for prediction, example in zip(predictions, examples, strict=True)]
        for row, (valid, correct) in zip(records, outcomes, strict=True):
            if ("format_valid" in row or "correct" in row) and (
                row.get("format_valid") is not valid or row.get("correct") is not correct
            ):
                raise ValueError(f"Rescored prediction flags differ in {path} for {row['id']}.")
    rescored = measured_score(task, examples, predictions, outcomes=outcomes)
    if any(point.get(field) != value for field, value in rescored.items()):
        raise ValueError(f"Rescored predictions differ from the saved score in {path}.")
    return point["predictions_sha256"]


def verify_evaluator(observed, reference, location):
    if (not isinstance(observed, dict) or not is_digest(observed.get("source_sha256"))
            or {key: value for key, value in observed.items() if key != "source_sha256"}
            != {key: value for key, value in reference.items() if key != "source_sha256"}):
        raise ValueError(f"Incompatible vLLM evaluator identity in {location}.")


def common_protocol(protocol, *, prompt=False):
    # Historical TRACE also evaluated a paired depth-two panel.
    omitted = {"depths", "panel_cap"}
    if prompt:
        # Prompt requests are batched by length before submission to bound input embedding memory.
        omitted.add("eval_batch")
    return {key: value for key, value in protocol.items() if key not in omitted}


def metrics(matrix, frozen, order):
    scores = {stage: {DEPTH_KEY: row} for stage, row in ({"0": frozen} | matrix).items()}
    result = summarize_depth(scores, order, DEPTH)
    return result | {"bwt_trace": result["bwt"] * (len(order) - 1) / len(order)}


def pinned_archive(name):
    path = require_digest(EXPERIMENTS / name / "artifacts.json", ARCHIVES[name])
    return _read_json(path)


def archived_file(live_root, bundle, files, relative):
    digest = files[f"reference/{relative}"]
    require_digest(EXPERIMENTS / bundle / "reference" / relative, digest)
    return require_digest(live_root / relative, digest)


def journal_name(stage):
    return f"evaluation-{stage}-depth-{DEPTH}.json"


def prediction_path(directory, stage, task, *, prompt=False):
    stage_directory = f"stage-{stage}" if prompt else f"stage-{stage}-depth-{DEPTH}"
    return directory / "predictions" / stage_directory / f"{task}.json"


def checkpoint(file, digest):
    require_digest(file, digest)
    return {"path": str(file), "bytes": file.stat().st_size, "sha256": digest}


def files_for_run(directory, stages, *, extra=()):
    names = ("config.json", "training.json", "results.json", *extra, *(journal_name(stage) for stage in stages))
    return {name: dataset_hash(directory / name) for name in names}


def read_benchmark(name, manifest, expected_digest, frozen, frozen_path):
    order_name, expected_order, train_cap, epochs, auxiliary = (
        (TRACE_ORDER, ORDERS["trace"][TRACE_ORDER], 1000, 5, .2) if name == "trace"
        else (CRG_ORDER, CRG_TASKS, 1600, 3, 0.)
    )
    data = _read_json(require_digest(manifest, expected_digest))
    expected_order = list(expected_order)
    if data.get("suite") != name or data["orders"][order_name] != expected_order:
        raise ValueError(f"Unexpected {name} task order in {manifest}.")
    if (frozen["meta"]["evaluation"].get("manifest_sha256") != expected_digest
            or frozen["meta"]["evaluator"].get("backend") != "vllm"
            or frozen["meta"]["evaluator"]["packages"]["vllm"]["version"] != "0.18.0"
            or frozen["scores"].keys() != {"0"}):
        raise ValueError(f"Incompatible frozen reference in {frozen_path}.")

    identities, examples, samples = {}, {}, {}
    for task in expected_order:
        splits = data["tasks"][task]["splits"]
        for split in ("train", "test"):
            if not is_digest(splits[split].get("sha256")):
                raise ValueError(f"Missing split digest in {manifest} for {task}, {split}.")
            verify_split_hash(manifest, data, task, split)
        rows = load_rows(manifest, task, "test")
        count, identity = _sample_identity(rows)
        if (count != splits["test"]["count"] or len({row["id"] for row in rows}) != count
                or (name == "crg" and (count != 400 or splits["test"]["ids_sha256"] != identity))):
            raise ValueError(f"Unexpected test split size or sample IDs in {manifest} for {task}.")
        examples[task] = rows
        identities[task] = (count, identity)
        samples[task] = {"count": count, "ids_sha256": identity, "test_sha256": splits["test"]["sha256"],
                         "train_count": splits["train"]["count"], "train_sha256": splits["train"]["sha256"],
                         "metric": task_metric(task) if name == "trace" else "pass@1"}
    if name == "trace" and sum(count for count, _ in identities.values()) != 7794:
        raise ValueError(f"Expected 7,794 test examples in {manifest}.")
    validate_row(frozen["scores"]["0"][DEPTH_KEY], identities, frozen_path)
    return {"name": name, "order_name": order_name, "order": expected_order, "train_cap": train_cap,
            "epochs": epochs, "auxiliary_depth_weight": auxiliary, "identities": identities, "examples": examples,
            "samples": samples, "manifest": manifest, "manifest_sha256": expected_digest, "frozen": frozen,
            "frozen_path": frozen_path, "frozen_sha256": dataset_hash(frozen_path)}


def verify_config(config, benchmark, path, *, prompt=False):
    config.validate()
    expected = {"order": benchmark["order_name"], "model": "ouro", "seed": SEED,
                "train_depth": DEPTH, "eval_split": "test", "eval_backend": "vllm", "eval_cap": 0,
                "stage_limit": 0, "full_task_grid": True, "effective_batch": 16,
                "train_cap": benchmark["train_cap"], "epochs": benchmark["epochs"],
                "auxiliary_depth_weight": benchmark["auxiliary_depth_weight"]}
    if any(getattr(config, key) != value for key, value in expected.items()) or DEPTH not in config.depths:
        raise ValueError(f"Incompatible full-stream training or evaluation configuration in {path}.")
    require_digest(Path(config.manifest), benchmark["manifest_sha256"])
    signature = signature_for_evaluation(config, benchmark["manifest_sha256"])
    frozen_protocol = benchmark["frozen"]["meta"]["evaluation"]
    if common_protocol(signature, prompt=prompt) != common_protocol(frozen_protocol, prompt=prompt):
        raise ValueError(f"Incompatible depth-four test protocol in {path}.")
    return signature


def encoded_train_counts(path):
    counts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{") or '"encoded"' not in line:
            continue
        event = json.loads(line)
        if event.get("event") != "encoded" or event.get("split") != "train":
            continue
        task, count = event["task"], event["encoded"]
        if count != event["rows"] or event["too_long_targets"] != 0 or counts.get(task, count) != count:
            raise ValueError(f"Unexpected encoded example counts for {task} in {path}.")
        counts[task] = count
    return counts


def training_budget(steps, benchmark, location, *, encoded=None):
    stages = {str(stage): task for stage, task in enumerate(benchmark["order"], 1)}
    if not isinstance(steps, dict) or steps.keys() != stages.keys():
        raise ValueError(f"Unexpected training stage coverage in {location}.")
    epochs = benchmark["epochs"]
    budget = {}
    for stage, task in stages.items():
        step = steps[stage]
        count = step.get("train_examples") if encoded is None else encoded.get(task)
        expected_count = benchmark["samples"][task]["train_count"]
        expected_updates = epochs * ((expected_count + 15) // 16)
        if (step.get("task") != task or type(count) is not int or count != expected_count
                or type(step.get("updates")) is not int or step["updates"] != expected_updates
                or any(type(step.get(field)) is not int or step[field] <= 0 for field in
                       ("tokens", "trainable_parameters", "adapter_state_tensor_bytes"))):
            raise ValueError(f"Unexpected training exposures for {task} at stage {stage} in {location}.")
        epoch_rows = step.get("epochs")
        if epoch_rows is not None and (
            [row["epoch"] for row in epoch_rows] != list(range(1, epochs + 1))
            or any(type(row["target_tokens"]) is not int or row["target_tokens"] <= 0 for row in epoch_rows)
            or step["tokens"] != sum(row["target_tokens"] for row in epoch_rows)
        ):
            raise ValueError(f"Unexpected target-token accounting for {task} in {location}.")
        fields = ("updates", "tokens", "padded_tokens", "trainable_parameters", "adapter_state_tensor_bytes",
                  "peak_bytes", "seconds", "calibration", "inflora", "calibration_seconds",
                  "calibration_examples", "calibration_target_tokens")
        budget[stage] = {"task": task, "train_examples": count, "example_exposures": count * epochs,
                         **{field: step[field] for field in fields if field in step}}
        if epoch_rows is not None:
            budget[stage]["target_tokens_by_epoch"] = [row["target_tokens"] for row in epoch_rows]
    return budget


def assert_matched_budgets(methods):
    for field in EXPOSURE_FIELDS:
        if len({tuple(row[field] for row in run["training"].values()) for run in methods.values()}) != 1:
            raise ValueError(f"Per-stage {field} differ across methods.")


def make_run(benchmark, config, scores, steps, artifacts, directory, origin, *, encoded=None):
    validate_grid(scores, benchmark["identities"], directory)
    return {"matrix": scores,
            "metrics": metrics(scores, benchmark["frozen"]["scores"]["0"][DEPTH_KEY], benchmark["order"]),
            "training": training_budget(steps, benchmark, directory, encoded=encoded),
            "config": config, "origin": origin, "run_directory": str(directory), "artifacts": artifacts}


def read_trace_history():
    main_name, rank_name = "trace-spectral-vllm-seed11", "trace-spectral-rank32-seed11"
    main_index, rank_index = pinned_archive(main_name), pinned_archive(rank_name)
    pinned_archive("trace-order1-seed11")
    main_report = import_module(f"experiments.{main_name}.report")
    rank_report = import_module(f"experiments.{rank_name}.report")
    main_root = DATA_ROOT / (main_name + "-20261208")
    rank_root = DATA_ROOT / (rank_name + "-20261209-math-preflight")
    main_files, rank_files = main_index["files"], rank_index["files"]
    frozen_path = archived_file(main_root, main_name, main_files, "frozen-reference.json")
    frozen = _read_json(frozen_path)
    archived_file(main_root, main_name, main_files, "preparation.json")
    receipt = main_report.read_preparation(main_root)
    checkpoint_index, archived_runs = main_report.read_history(TRACE_ORDER, receipt)
    first_config = _read_json(main_root / "replay" / TRACE_ORDER / "lora" / "config.json")
    benchmark = read_benchmark("trace", Path(first_config["manifest"]), main_index["manifest_sha256"], frozen, frozen_path)
    runs = {}
    for method in TRACE_REPLAYS:
        relative = f"replay/{TRACE_ORDER}/{method}"
        directory = main_root / relative
        original, historical = archived_runs[method]
        result, proof = main_report.read_verified(
            main_root, "replay", TRACE_ORDER, method, original, historical, checkpoint_index, frozen, receipt,
        )
        if original.method != IMPLEMENTATIONS[method]:
            raise ValueError(f"Unexpected replay method in {directory}.")
        config = _read_json(directory / "config.json")
        verify_config(Config(**config), benchmark, directory / "config.json")
        scores = {stage: row[DEPTH_KEY] for stage, row in result["scores"].items() if stage != "0"}
        files = files_for_run(directory, scores, extra=("replay.json",))
        for filename in files:
            archived_file(main_root, main_name, main_files, f"{relative}/{filename}")
        replay = _read_json(directory / "replay.json")
        snapshots = Path(replay["directory"])
        checkpoints = {stage: checkpoint(snapshots / f"stage-{stage}.pt", digest)
                       for stage, digest in proof["checkpoint_sha256"].items()}
        train_log = snapshots / "train.log"
        artifacts = {"files_sha256": files, "checkpoints": checkpoints,
                     "train_log": {"path": str(train_log), "sha256": dataset_hash(train_log)},
                     "training_source_sha256": result["meta"]["source_sha256"], "training_git": result["meta"]["git"],
                     "evaluator": result["meta"]["evaluator"], "archive": f"{main_name}/README.md"}
        runs[method] = make_run(benchmark, config, scores, result["steps"], artifacts, directory,
                                "archived vLLM scores", encoded=encoded_train_counts(train_log))

    relative = f"train/{TRACE_ORDER}/rank32"
    directory = rank_root / relative
    archived_file(rank_root, rank_name, rank_files, "preparation.json")
    rank_frozen_path = archived_file(rank_root, rank_name, rank_files, "frozen-reference.json")
    rank_receipt, hard_index, _, router_archive, rank_frozen = rank_report.verify_receipt(rank_root)
    template, hard, _ = rank_report.routing.read_archived_run(hard_index, router_archive, TRACE_ORDER, "hard")
    verified, _ = rank_report.read_fresh(rank_root, TRACE_ORDER, rank_receipt, router_archive, rank_frozen, template, hard)
    verify_evaluator(rank_frozen["meta"]["evaluator"], frozen["meta"]["evaluator"], rank_frozen_path)
    rank_stage_zero, shared_stage_zero = (item["scores"]["0"][DEPTH_KEY] for item in (rank_frozen, frozen))
    same_stage_zero = all(rank_stage_zero[task][field] == shared_stage_zero[task][field]
                          for task in benchmark["order"] for field in ("score", "count", "ids_sha256"))
    if rank_frozen["meta"]["evaluation"] != frozen["meta"]["evaluation"] or not same_stage_zero:
        raise ValueError("The two historical TRACE runs have different depth-four frozen references.")
    config = verified["config"]
    model_config = Config(**config)
    verify_config(model_config, benchmark, directory / "config.json")
    if (model_config.method != IMPLEMENTATIONS["ours"] or model_config.rank != 32
            or tuple(model_config.spectral_fisher_depths) != (2, 4) or model_config.strength != .1):
        raise ValueError(f"Unexpected TRACE spectral method in {directory}.")
    result = _read_json(directory / "results.json")
    scores = {stage: row[DEPTH_KEY] for stage, row in result["scores"].items() if stage != "0"}
    files = files_for_run(directory, scores, extra=("started.json",))
    for filename in files:
        archived_file(rank_root, rank_name, rank_files, f"{relative}/{filename}")
    checkpoints = {}
    for stage, digest in verified["artifacts"]["checkpoint_sha256"].items():
        receipt_item = rank_index["checkpoints"][TRACE_ORDER][stage]
        path = directory / f"stage-{stage}.pt"
        if digest != receipt_item["sha256"] or str(path) != receipt_item["path"]:
            raise ValueError(f"Incompatible indexed rank-32 checkpoint in {directory}, stage {stage}.")
        checkpoints[stage] = checkpoint(path, digest)
    log_name = f"logs/{relative}/train.log"
    train_log = require_digest(EXPERIMENTS / rank_name / log_name, rank_files[log_name])
    artifacts = {"files_sha256": files, "checkpoints": checkpoints,
                 "train_log": {"path": str(train_log), "sha256": rank_files[log_name]},
                 "training_source_sha256": result["meta"]["source_sha256"], "training_git": result["meta"]["git"],
                 "evaluator": result["meta"]["evaluator"], "archive": f"{rank_name}/README.md"}
    runs["ours"] = make_run(benchmark, config, scores, result["steps"], artifacts, directory,
                            "archived vLLM scores", encoded=encoded_train_counts(train_log))
    benchmark["history"] = {
        "archived_prediction_policy": "Stored TRACE scores verified by shard, checkpoint and ordered test ID digest.",
        "raw_predictions_available": False, "frozen_score_agreement": same_stage_zero,
        "frozen_references": {str(frozen_path): dataset_hash(frozen_path), str(rank_frozen_path): dataset_hash(rank_frozen_path)},
        "runtime_provenance": {"replay_git": main_index["source_commit"], "spectral_git": rank_index["source_commit"],
                               "replay_source_sha256": main_index["source_sha256"],
                               "spectral_source_sha256": rank_index["source_sha256"],
                               "shared_scoring_py_sha256": "4ad8241b147b0ad1d7c96237a5baaa076d377b2385342e4afa4dc58745b6ba62",
                               "change": "Two additive spectral routing method entries in looplora/training.py."},
        "archive_indices": {name: ARCHIVES[name] for name in ("trace-order1-seed11", main_name, rank_name)},
    }
    assert_matched_budgets(runs)
    return benchmark, runs


def read_crg_history():
    archive_name = "crg-algorithmic-seed11"
    index = pinned_archive(archive_name)
    root = Path(index["data_disk_root"])
    files = index["archived_file_sha256"]
    external = index["data_disk_checkpoint_and_prediction_sha256"]
    manifest = root / "data" / "manifest.json"
    require_digest(EXPERIMENTS / archive_name / "data-manifest.json", index["manifest_sha256"])
    frozen_path = archived_file(root, archive_name, files, "frozen-reference.json")
    frozen = _read_json(frozen_path)
    benchmark = read_benchmark("crg", manifest, index["manifest_sha256"], frozen, frozen_path)
    # The original audit replays the deterministic validators on every saved answer.
    crg_report = import_module(f"experiments.{archive_name}.report")
    original = crg_report.summarize(root)

    def indexed_predictions(row):
        digests = {point["predictions_path"]: point["predictions_sha256"] for point in row.values()}
        if any(external[path] != digest for path, digest in digests.items()):
            raise ValueError("A rescored CRG prediction file has a different pinned archive digest.")
        return digests

    runs = {}
    for method, archived_method in CRG_REUSES.items():
        relative = f"train/{CRG_ORDER}/{archived_method}"
        directory = root / relative
        verified = original["methods"][archived_method]
        run_files = files_for_run(directory, verified["matrix"], extra=("started.json",))
        for filename in run_files:
            archived_file(root, archive_name, files, f"{relative}/{filename}")
        config = _read_json(directory / "config.json")
        model_config = Config(**config)
        verify_config(model_config, benchmark, directory / "config.json")
        if (model_config.method != IMPLEMENTATIONS[method] or model_config.rank != (32 if method == "ours" else 8)
                or (method == "ours" and (tuple(model_config.spectral_fisher_depths) != (2, 4)
                                          or model_config.strength != .1))):
            raise ValueError(f"Unexpected CRG method or rank in {directory}.")
        result = _read_json(directory / "results.json")
        if result["meta"]["source_sha256"] != index["training_source_sha256"]:
            raise ValueError(f"CRG training source differs from the pinned archive in {directory}.")
        checkpoints, predictions = {}, {}
        for stage, row in verified["matrix"].items():
            path = directory / f"stage-{stage}.pt"
            digest = external[path.relative_to(root).as_posix()]
            if digest != verified["artifacts"]["checkpoint_sha256"][stage]:
                raise ValueError(f"CRG checkpoint disagrees with its indexed evaluation digest in {path}.")
            checkpoints[stage] = checkpoint(path, digest)
            predictions.update(indexed_predictions(row))
        artifacts = {"files_sha256": run_files, "checkpoints": checkpoints, "predictions_sha256": predictions,
                     "prediction_root": str(root), "evaluator": frozen["meta"]["evaluator"],
                     "training_source_sha256": result["meta"]["source_sha256"], "training_git": result["meta"]["git"],
                     "archive": f"{archive_name}/README.md"}
        matrix = {stage: row[DEPTH_KEY] for stage, row in result["scores"].items() if stage != "0"}
        runs[method] = make_run(benchmark, config, matrix, result["steps"], artifacts, directory,
                                "archived predictions rescored")
    benchmark["history"] = {"archived_prediction_policy": "All saved CRG answers revalidated by the pinned scorers.",
                            "raw_predictions_available": True, "prediction_root": str(root),
                            "frozen_predictions_sha256": indexed_predictions(original["frozen"]["scores"]),
                            "archive_indices": {archive_name: ARCHIVES[archive_name]}}
    assert_matched_budgets(runs)
    return benchmark, runs


def check_training_complete(training, benchmark, path):
    meta = training.get("meta", {})
    if (training.get("done") != len(benchmark["order"]) or meta.get("order") != benchmark["order"]
            or not is_digest(meta.get("source_sha256"))):
        raise ValueError(f"Incomplete training or invalid training provenance in {path}.")
    return meta


def audit_row_predictions(directory, stage, scores, benchmark, *, prompt=False):
    validate_row(scores, benchmark["identities"], f"{directory}, stage {stage}")
    predictions = {}
    for task in benchmark["order"]:
        path = prediction_path(directory, stage, task, prompt=prompt)
        predictions[path.relative_to(directory).as_posix()] = audit_predictions(
            path, task, benchmark["examples"][task], scores[task],
        )
    return predictions


def verify_selection(root, name, benchmark, source):
    runner = import_module("experiments.trace-crg-seven-methods-seed11.runner")
    tasks = benchmark["order"][:2]
    path = root / name / "selection.json"
    record = _read_json(path)
    if (record["benchmark"] != name or record["metric"] != "dev_seen_macro"
            or record["source_sha256"] != source or set(record["selected"]) != set(PROMPT_METHODS)):
        raise ValueError(f"Unexpected prompt development selection protocol in {path}.")
    formal = {}
    for method in PROMPT_METHODS:
        candidates = []
        for rate in runner.RATES:
            config_path, pilot = runner.prompt_recipe(root, name, method, rate, development=True)
            if _read_json(config_path) != json.loads(json.dumps(asdict(pilot))):
                raise ValueError(f"Development configuration differs from its recipe at {config_path}.")
            config_sha = dataset_hash(config_path)
            journals, learned = {}, []
            for stage in range(1, len(tasks) + 1):
                journal = config_path.parent / "evaluation" / f"stage-{stage}.json"
                shard = _read_json(journal)
                checkpoint_path = config_path.parent / f"stage-{stage}.pt"
                if (shard["stage"] != stage or shard["depth"] != DEPTH
                        or shard["source_sha256"] != source or shard["config_sha256"] != config_sha
                        or shard["manifest_sha256"] != benchmark["manifest_sha256"]
                        or shard["checkpoint_sha256"] != dataset_hash(checkpoint_path)
                        or set(shard["scores"]) != set(tasks)):
                    raise ValueError(f"Incompatible development evaluation at {journal}.")
                journals[journal.relative_to(root).as_posix()] = dataset_hash(journal)
                learned.extend(shard["scores"][task]["score"] for task in tasks[:stage])
            candidates.append({"learning_rate": rate, "dev_seen_macro": mean(learned), "journals": journals})
        best = max(candidates, key=lambda row: (row["dev_seen_macro"], -row["learning_rate"]))
        if record["selected"][method] != best | {"candidates": candidates}:
            raise ValueError(f"Saved {method} selection does not match the development results in {path}.")
        config_path, config = runner.prompt_recipe(root, name, method, best["learning_rate"])
        if _read_json(config_path) != json.loads(json.dumps(asdict(config))):
            raise ValueError(f"Formal configuration differs from its selected recipe at {config_path}.")
        formal[config_path.relative_to(root).as_posix()] = dataset_hash(config_path)
    if record["settings"] != formal:
        raise ValueError(f"Formal setting digests do not match their selection in {path}.")
    return {"sha256": dataset_hash(path), **record}


def read_prompt(directory, method, benchmark):
    from looplora.prompt_runtime import load_prompt_config

    config_path = directory / "config.json"
    training_path = directory / "training.json"
    result_path = directory / "results.json"
    config, training = _read_json(config_path), _read_json(training_path)
    prompt_config = load_prompt_config(config_path)
    if prompt_config.method != method:
        raise ValueError(f"Unexpected prompt method in {config_path}.")
    model_config = prompt_config.training
    verify_config(model_config, benchmark, config_path, prompt=True)
    if model_config.initial_stage_checkpoint or not model_config.frozen_reference:
        raise ValueError(f"Expected a fresh depth-four prompt run in {config_path}.")
    meta = check_training_complete(training, benchmark, training_path)
    if meta.get("config") != config or meta.get("manifest_sha256") != benchmark["manifest_sha256"]:
        raise ValueError(f"Training configuration or data differs in {training_path}.")

    frozen_path = Path(model_config.frozen_reference)
    frozen_digest = dataset_hash(frozen_path)
    reference_digests = {benchmark["frozen_sha256"], *benchmark["history"].get("frozen_references", {}).values()}
    if frozen_digest not in reference_digests:
        raise ValueError(f"Expected the archived frozen reference in {frozen_path}.")
    frozen = _read_json(frozen_path)["scores"]["0"][DEPTH_KEY]
    query_path = directory.parent / "frozen-queries.pt"
    query_digest = dataset_hash(query_path)
    config_digest = dataset_hash(config_path)
    files = {"config.json": config_digest, "training.json": dataset_hash(training_path),
             "results.json": dataset_hash(result_path)}
    checkpoints, predictions, scores = {}, {}, {}
    evaluator = None
    prompt_runtime = {"input_mode": "soft_prompt_embeddings", "max_model_len": model_config.max_length + prompt_config.length}
    expected = {"depth": DEPTH, "manifest_sha256": benchmark["manifest_sha256"],
                "config_sha256": config_digest, "source_sha256": meta["source_sha256"]}
    for stage in range(1, len(benchmark["order"]) + 1):
        key = str(stage)
        path = directory / "evaluation" / f"stage-{stage}.json"
        shard = _read_json(path)
        digest = shard.get("checkpoint_sha256")
        if shard.get("query_cache_sha256") != query_digest:
            raise ValueError(f"The frozen query cache differs from the evaluation record in {path}.")
        if (type(shard.get("stage")) is not int or shard["stage"] != stage or not is_digest(digest)
                or any(shard.get(field) != value for field, value in expected.items())):
            raise ValueError(f"Unexpected prompt evaluation checkpoint, stage or source metadata in {path}.")
        stored_evaluator = shard.get("evaluator", {})
        if (stored_evaluator.get("source_sha256") != meta["source_sha256"]
                or any(stored_evaluator.get(field) != value for field, value in prompt_runtime.items())):
            raise ValueError(f"Incompatible prompt embedding runtime in {path}.")
        verify_evaluator({field: value for field, value in stored_evaluator.items() if field not in prompt_runtime},
                         benchmark["frozen"]["meta"]["evaluator"], path)
        if evaluator is None:
            evaluator = stored_evaluator
        if stored_evaluator != evaluator:
            raise ValueError(f"Inconsistent evaluator in {path}.")
        checkpoints[key] = checkpoint(directory / f"stage-{stage}.pt", digest)
        scores[key] = shard["scores"]
        predictions.update(audit_row_predictions(directory, stage, scores[key], benchmark, prompt=True))
        files[path.relative_to(directory).as_posix()] = dataset_hash(path)
    result = _read_json(result_path)
    scored = {stage: {DEPTH_KEY: row} for stage, row in ({"0": frozen} | scores).items()}
    if (result["scores"] != scored or result["meta"] != meta or result["steps"] != training["steps"]
            or result["summary"] != summarize_run(scored, benchmark["order"], [DEPTH], DEPTH)):
        raise ValueError(f"Prompt results disagree with completed training or tested checkpoints in {result_path}.")
    artifacts = {"files_sha256": files, "checkpoints": checkpoints, "predictions_sha256": predictions,
                 "prediction_root": str(directory), "evaluator": evaluator, "query_cache_sha256": query_digest,
                 "query_cache_path": str(query_path), "frozen_reference_sha256": frozen_digest,
                 "training_source_sha256": meta["source_sha256"], "training_git": meta.get("git")}
    return make_run(benchmark, config, scores, training["steps"], artifacts, directory, "new predictions rescored")


def read_crg_lora(directory, benchmark):
    config_path, training_path, result_path = (directory / file for file in ("config.json", "training.json", "results.json"))
    config = _read_json(config_path)
    model_config = Config(**config)
    protocol = verify_config(model_config, benchmark, config_path)
    if (model_config.method != "lora" or model_config.rank != 8 or not model_config.deferred_evaluation
            or tuple(model_config.depths) != (DEPTH,) or model_config.panel_cap or model_config.initial_stage_checkpoint
            or Path(model_config.run_dir).resolve() != directory.resolve()):
        raise ValueError(f"Expected the fresh depth-four CRG LoRA recipe in {config_path}.")
    settings = saved_settings(model_config)
    training = _read_json(training_path)
    meta = check_training_complete(training, benchmark, training_path)
    if meta.get("config") != settings or meta.get("evaluation") != protocol:
        raise ValueError(f"Training and evaluation configuration differ in {training_path}.")
    frozen_path = Path(model_config.frozen_reference)
    fresh_frozen = _read_json(frozen_path)
    evaluator = fresh_frozen["meta"]["evaluator"]
    verify_evaluator(evaluator, benchmark["frozen"]["meta"]["evaluator"], frozen_path)
    if (fresh_frozen["meta"]["evaluation"] != protocol or fresh_frozen["scores"].keys() != {"0"}
            or fresh_frozen["scores"]["0"].keys() != {DEPTH_KEY} or training["scores"] != fresh_frozen["scores"]):
        raise ValueError(f"Trained LoRA and its frozen reference disagree in {frozen_path}.")
    fresh_row = fresh_frozen["scores"]["0"][DEPTH_KEY]
    old_row = benchmark["frozen"]["scores"]["0"][DEPTH_KEY]
    fresh_predictions = audit_row_predictions(frozen_path.parent, 0, fresh_row, benchmark)
    frozen_comparison = {"path": str(frozen_path), "sha256": dataset_hash(frozen_path),
                         "fresh_predictions_sha256": fresh_predictions, "fresh_scores": fresh_row,
                         "score_deltas": {task: fresh_row[task]["score"] - old_row[task]["score"]
                                          for task in benchmark["order"]},
                         "identical_predictions": {task: fresh_row[task]["predictions_sha256"]
                                                   == old_row[task]["predictions_sha256"] for task in benchmark["order"]}}

    checkpoints, predictions, matrix = {}, {}, {}
    metadata = {"config": settings, "evaluation": protocol, "evaluator": evaluator, "depth": DEPTH}
    for stage in range(1, len(benchmark["order"]) + 1):
        key = str(stage)
        path = directory / journal_name(stage)
        shard = _read_json(path)
        digest = shard["_meta"].get("checkpoint_sha256")
        if (shard.keys() != {"_meta", DEPTH_KEY} or not is_digest(digest)
                or shard["_meta"] != metadata | {"stage": stage, "checkpoint_sha256": digest}):
            raise ValueError(f"Incompatible LoRA evaluation journal metadata in {path}.")
        checkpoints[key] = checkpoint(directory / f"stage-{stage}.pt", digest)
        matrix[key] = shard[DEPTH_KEY]
        predictions.update(audit_row_predictions(directory, stage, matrix[key], benchmark))

    result = _read_json(result_path)
    scored = fresh_frozen["scores"] | {stage: {DEPTH_KEY: scores} for stage, scores in matrix.items()}
    if (result["scores"] != scored or result["meta"] != meta | {"evaluator": evaluator}
            or result["steps"] != training["steps"]
            or result["summary"] != summarize_run(scored, benchmark["order"], [DEPTH], DEPTH)):
        raise ValueError(f"LoRA results disagree with completed training or tested checkpoints in {result_path}.")
    frozen_comparison["fresh_reference_metrics"] = {
        key: result["summary"][DEPTH_KEY][key] for key in ("acquisition", "forward_transfer")
    }
    artifacts = {"files_sha256": files_for_run(directory, matrix), "checkpoints": checkpoints,
                 "predictions_sha256": predictions, "prediction_root": str(directory), "evaluator": evaluator,
                 "training_source_sha256": meta["source_sha256"], "training_git": meta.get("git"),
                 "fresh_frozen_comparison": frozen_comparison}
    return make_run(benchmark, config, matrix, training["steps"], artifacts, directory, "new predictions rescored")


def benchmark_reference(benchmark):
    return {"order_name": benchmark["order_name"], "order": benchmark["order"],
            "manifest": str(benchmark["manifest"]), "manifest_sha256": benchmark["manifest_sha256"],
            "samples": benchmark["samples"], "train_epochs": benchmark["epochs"],
            "auxiliary_depth_weight": benchmark["auxiliary_depth_weight"],
            "frozen_reference": {"path": str(benchmark["frozen_path"]), "sha256": benchmark["frozen_sha256"],
                                 "evaluation": benchmark["frozen"]["meta"]["evaluation"],
                                 "evaluator": benchmark["frozen"]["meta"]["evaluator"],
                                 "scores": benchmark["frozen"]["scores"]["0"][DEPTH_KEY]}}


def read_history():
    history = {"trace": read_trace_history(), "crg": read_crg_history()}
    verify_evaluator(history["crg"][0]["frozen"]["meta"]["evaluator"],
                     history["trace"][0]["frozen"]["meta"]["evaluator"], "historical benchmarks")
    audit = {"version": 1, "seed": SEED, "depth": DEPTH, "benchmarks": {}}
    for name, (benchmark, runs) in history.items():
        audit["benchmarks"][name] = benchmark_reference(benchmark) | benchmark["history"] | {
            "methods": {method: {key: run[key] for key in ("origin", "run_directory", "config", "training", "artifacts")}
                        for method, run in runs.items()},
            "verified_score_cells": len(runs) * len(benchmark["order"]) ** 2,
        }
    return history, audit


def percent(value, *, signed=False):
    # Discard binary roundoff before resolving exact decimal ties in the display.
    rounded = Decimal(f"{100 * value:.12f}").quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return f"{rounded:+.2f}" if signed else f"{rounded:.2f}"


def render_matrices(name, benchmark, *, labels=LABELS):
    order, frozen, runs = benchmark["order"], benchmark["frozen_reference"]["scores"], benchmark["methods"]
    title = "TRACE official order 1" if name == "trace" else "CRG Algorithmic"
    score = "normalized TRACE task scores" if name == "trace" else "exact pass@1"
    reference = ", ".join(f"{task} {percent(frozen[task]['score'])}" for task in order)
    lines = [f"# {title} stage-by-task scores", "",
             f"Ouro-1.4B at inference depth 4, seed 11. Cells show {score} as percentages.", "",
             f"The shared frozen Ouro scores at stage 0 are {reference}.", ""]
    for method, label in labels.items():
        matrix = runs[method]["matrix"]
        rows = [[f"{stage} · {task}", *(percent(matrix[str(stage)][target]["score"]) for target in order)]
                for stage, task in enumerate(order, 1)]
        lines.extend([f"## {label}", "", *_table(["Stage · trained task", *order], rows), ""])
    return "\n".join(lines)


def render_summary(summary):
    lines = ["# Seven continual learning methods on Ouro-1.4B", "",
             "Every stage was evaluated on every held-out task with four recurrent passes and greedy vLLM 0.18.0. "
             "Each comparison uses the same task stream, frozen base, training examples, update count and supervised "
             "target-token count. The model seed is 11.", "",
             "Final and immediate scores are equal-weight task averages in percent. Immediate uses each task’s "
             "first post-training score. Acquisition is the mean change from immediately before to after training "
             "each task. BWT averages the final minus immediate score over the first T−1 tasks. FWT averages the gap "
             "between the score just before learning each task and its frozen score over tasks 2 through T. "
             "Changes are in percentage points.", ""]
    for name, benchmark in summary["benchmarks"].items():
        title = "TRACE official order 1" if name == "trace" else "CRG Algorithmic"
        score = "OP" if name == "trace" else "pass@1"
        tests = sum(sample["count"] for sample in benchmark["samples"].values())
        runs = benchmark["methods"]
        last = str(len(benchmark["order"]))
        rows = [[label, percent(runs[method]["metrics"]["average"]), percent(runs[method]["metrics"]["immediate"]),
                 *(percent(runs[method]["metrics"][key], signed=True) for key in ("acquisition", "bwt", "forward_transfer")),
                 runs[method]["origin"]] for method, label in LABELS.items()]
        lines.extend([f"## {title}", "",
                      f"{tests:,} test examples per stage. [Seven complete stage matrices]({name}-matrices.md)", "",
                      *_table(["Method", f"Final {score}", "Immediate", "Acquisition", "BWT", "FWT", "Score provenance"], rows), ""])
        best = max((method for method in LABELS if method != "ours"), key=lambda method: runs[method]["metrics"]["average"])
        ours, baseline = runs["ours"]["metrics"], runs[best]["metrics"]
        lines.extend([f"Ours minus the strongest baseline, {LABELS[best]}, is "
                      f"{percent(ours['average'] - baseline['average'], signed=True)} points at the final stage. "
                      f"The immediate gap is {percent(ours['immediate'] - baseline['immediate'], signed=True)} points "
                      f"and the difference in subsequent score change is "
                      f"{percent(ours['bwt_trace'] - baseline['bwt_trace'], signed=True)} points.", ""])
        resources = [[label, f"{max(row['trainable_parameters'] for row in runs[method]['training'].values()):,}",
                      f"{runs[method]['training'][last]['adapter_state_tensor_bytes'] / 2**20:.2f}"]
                     for method, label in LABELS.items()]
        lines.extend(_table(["Method", "Peak trainable parameters", "Final retained tensor state (MiB)"], resources))
        lines.append("")
    crg_comparison = summary["benchmarks"]["crg"]["methods"]["lora"]["artifacts"]["fresh_frozen_comparison"]
    deltas = tuple(crg_comparison["score_deltas"].values())
    changed = sum(delta != 0 for delta in deltas)
    identical = sum(crg_comparison.get("identical_predictions", {}).values())
    lines.extend([
        "## Evaluation provenance", "",
        "TRACE uses stored vLLM scores for the four LoRA baselines and rank-32 Ours. Their archived prediction "
        "artifacts consist of aggregate scores and ordered test ID digests. The two historical evaluator source "
        "digests differ by two added spectral routing registry entries. Both runs have identical frozen depth-four "
        "scores and evaluator package identities. [Baseline replay](../../trace-spectral-vllm-seed11/README.md) · "
        "[Rank 32](../../trace-spectral-rank32-seed11/README.md)", "",
        "CRG reuse includes per-example generated answers. All retained predictions were checked against their test "
        "IDs and rescored. The study uses the archived shared stage-zero CRG scores. The fresh CRG LoRA evaluator’s "
        f"stage-zero score differs on {changed} of ten tasks, with a macro change of "
        f"{percent(mean(deltas), signed=True)} points and a maximum absolute task change of "
        f"{percent(max(map(abs, deltas)))} points. Prediction files match on {identical} tasks. "
        "[CRG archive](../../crg-algorithmic-seed11/README.md)", "",
        "Prompt methods submit length-sorted embedding requests in bounded batches. Their 32 soft prefix positions "
        "extend the model input window to 2,080 positions while preserving the 2,048-token text budget and each "
        "task’s generation cap. [Prompt protocols](../README.md)", "",
        "[Machine-readable scores and provenance](summary.json) · [Historical reuse audit](reuse-audit.json)", "",
    ])
    return "\n".join(lines)


def build_report(root, output=None, *, audit_history=False):
    history, audit = read_history()
    destination = output or root / "report"
    if audit_history:
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / "reuse-audit.json", audit)
        return audit

    preparation_path = root / "preparation.json"
    preflight_path = root / "preflight" / "prompt-vllm.json"
    preparation = _read_json(preparation_path)
    preflight = _read_json(preflight_path)
    source = preparation["source_sha256"]
    if preflight["status"] != "passed" or preflight["source_sha256"] != source:
        raise ValueError("The prompt results require a passing verification of the prepared runtime.")
    code = EXPERIMENTS.parent / "looplora"
    summary = {"version": 1, "seed": SEED, "depth": DEPTH, "backend": "vllm", "backend_version": "0.18.0",
               "rescoring_source_sha256": {file: dataset_hash(code / file) for file in ("scoring.py", "crg_scoring.py")},
               "launch": {"source_sha256": source, "preparation_sha256": dataset_hash(preparation_path),
                          "preflight_sha256": dataset_hash(preflight_path), "preflight": preflight,
                          "environment_audit_sha256": dataset_hash(root / "environment-audit.json")},
               "benchmarks": {}}
    for name, (benchmark, runs) in history.items():
        selection = verify_selection(root, name, benchmark, source)
        for method in PROMPT_METHODS:
            runs[method] = read_prompt(root / name / method, method, benchmark)
            if runs[method]["artifacts"]["training_source_sha256"] != source:
                raise ValueError(f"The {name} {method} training used another source revision.")
        if name == "crg":
            runs["lora"] = read_crg_lora(root / name / "lora", benchmark)
        assert_matched_budgets(runs)
        trained_stages = len(LABELS) * len(benchmark["order"])
        checkpoint_digests = {item["sha256"] for run in runs.values() for item in run["artifacts"]["checkpoints"].values()}
        if len(checkpoint_digests) != trained_stages:
            raise ValueError(f"Expected a distinct checkpoint for every {name} method and trained stage.")
        coverage = {"matrices": len(LABELS), "trained_stages": trained_stages,
                    "score_cells": trained_stages * len(benchmark["order"])}
        summary["benchmarks"][name] = benchmark_reference(benchmark) | {
            "methods": {method: runs[method] for method in LABELS}, "coverage": coverage,
            "prompt_development_selection": selection,
        }
    markdown = render_summary(summary)
    matrices = {name: render_matrices(name, bench) for name, bench in summary["benchmarks"].items()}
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "reuse-audit.json", audit)
    write_json(destination / "summary.json", summary)
    (destination / "summary.md").write_text(markdown, encoding="utf-8")
    for name, matrix in matrices.items():
        (destination / f"{name}-matrices.md").write_text(matrix, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-history", action="store_true", help="Check the historical runs and save only the reuse audit.")
    args = parser.parse_args()
    result = build_report(args.root, args.output, audit_history=args.audit_history)
    if args.audit_history:
        cells = sum(benchmark["verified_score_cells"] for benchmark in result["benchmarks"].values())
        print(f"Verified {cells} historical depth-{DEPTH} score cells.")
    else:
        cells = sum(benchmark["coverage"]["score_cells"] for benchmark in result["benchmarks"].values())
        print(f"Verified 14 complete stage-by-task matrices and {cells} score cells.")


if __name__ == "__main__":
    main()

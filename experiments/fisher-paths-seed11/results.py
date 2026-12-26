"""Portable score checks for the six rank-8 rows per backbone and stream."""

from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from looplora.metrics import summarize_run
from looplora.run import dataset_hash
from . import audit, evaluation, runner
from .runner import BASE, MAIN, ARMS, DEPTH, read, protocol

INKLING = import_module("experiments.inkling-fisher-ablation-seed11.results")
GROUPS = tuple((m, b) for m in DEPTH for b in protocol.BENCHMARKS)
ARCHIVED = (MAIN, "without-fisher", "final-fisher")
LABELS = {
    "without-fisher": "无 Fisher",
    "final-local": "Final Local",
    "final-fisher": "Final Fisher",
    "multi-local": "Multi-depth Local",
    "prediction-only": "Prediction-only",
    MAIN: "Multi-depth Fisher",
}
PRE = evaluation.REPORT.parent / "preflight"
REPORT = evaluation.REPORT
EXPOSURES = (
    "task",
    "train_examples",
    "example_exposures",
    "updates",
    "tokens",
    "padded_tokens",
    "target_tokens_by_epoch",
    "trainable_parameters",
)


def file_hash(data):
    """Match the exact JSON bytes of looplora.run.write_json."""
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    return sha256((text + "\n").encode()).hexdigest()


def journal(cfg, data, stage, row, checkpoint, expected):
    head = {
        "config": runner.configuration_settings(cfg),
        "evaluation": data["evaluation"],
        "evaluator": data["evaluator"],
        "stage": stage,
        "depth": cfg.train_depth,
        "checkpoint_sha256": checkpoint,
    }
    if file_hash({"_meta": head, str(cfg.train_depth): row}) != expected:
        raise ValueError(f"Published score row {stage} does not match the stage journal.")


def archived_hash(folder):
    """Recompute the original wildcard hash over the receipt commit's module set.

    Subsequent standalone experiments added modules to looplora/. Production
    training still fingerprints the entire package at the time of each run.
    """
    manifest = read(PRE / "training-sources.json")
    result = sha256()
    for name, key in sorted(manifest["modules"].items()):
        path = folder / name
        if path.name != name or not path.is_file() or dataset_hash(path) != key:
            raise ValueError(f"Changed or missing training source {name}")
        result.update(name.encode() + b"\0" + bytes.fromhex(key))
    return result.hexdigest()


def development():
    dev = read(PRE / "receipt.json")
    scores = read(PRE / "rescore.json")
    keys = {"/".join(key) for key in runner.PRIORITY}
    if (
        dev["status"] != "passed"
        or set(dev["runs"]) != keys
        or set(scores["runs"]) != keys
        or scores["audit_sha256"] != dataset_hash(Path(audit.__file__))
    ):
        raise ValueError("Incomplete development evidence.")
    for filename in ("preparation.json", "development-preparation.json"):
        prep = read(PRE / filename)
        if (
            set(prep["configs"]) != {f"{k}/config.json" for k in keys}
            or prep["code"] != runner.source()
            or prep["source_sha256"] != archived_hash(BASE.REPO / "looplora")
        ):
            raise ValueError("Training source or recipe changed after development.")
    for m, b in GROUPS:
        anchors = set()
        for a in ARMS:
            name = f"{m}/{b}/{a}"
            record, evidence = dev["runs"][name], scores["runs"][name]
            if (
                record["results"] != evidence["results"]
                or len(record["counts"]) != 4
                or evidence["cells"] != 4
                or sum(record["counts"]) != evidence["predictions"]
                or not BASE.MAIN.is_digest(evidence["predictions_hash"])
            ):
                raise ValueError(f"Unverified development scores at {name}.")
            anchors.add(record["first_factors"])
        if len(anchors) != 1:
            raise ValueError("The three development trajectories did not start with identical LoRA tensors.")
    return dev


def copy_preflight():
    """Keep evidence from a new run separate from the published results."""
    from looplora.reproduce import write_if_unset

    PRE.mkdir(exist_ok=True, parents=True)
    for name, file in (
        ("preparation.json", runner.ROOT / "preparation.json"),
        ("development-preparation.json", runner.DEV / "preparation.json"),
        ("receipt.json", runner.DEV / "receipt.json"),
        ("rescore.json", runner.DEV / "rescore.json"),
        ("frozen-proof.json", runner.ROOT / "ouro/crg/frozen-proof.json"),
    ):
        write_if_unset(PRE / name, read(file))
        if dataset_hash(PRE / name) != dataset_hash(file):
            raise ValueError(f"Different preflight evidence in {name}.")
    development()


def existing(model, bench, arm):
    if arm not in ARCHIVED:
        raise ValueError(arm)
    if model == "inkling" and arm != MAIN:
        return INKLING.read(bench, arm)
    data, rec = protocol.archive(model, bench, arm)
    if (model, bench) == runner.RENEW:
        return {
            "order": data["order"],
            "samples": data["samples"],
            "run": rec,
            "frozen_scores": data["frozen_reference"]["scores"],
        }
    return data


def check_grid(data, model, bench, arm):
    original = existing(model, bench, MAIN)
    if (
        data["order"] != original["order"]
        or data["samples"] != original["samples"]
        or runner.frozen_changes(original["frozen_scores"], data["frozen_scores"])
    ):
        raise ValueError(f"Changed example panel, frozen outputs or task order for {model}/{bench}/{arm}.")
    samples = {task: (cell["count"], cell["ids_sha256"]) for task, cell in data["samples"].items()}
    record = data["run"]
    BASE.MAIN.validate_grid(record["matrix"], samples, arm)
    depth = DEPTH[model]
    grid = {"0": data["frozen_scores"]} | record["matrix"]
    cube = {k: {str(depth): row} for k, row in grid.items()}
    metrics = summarize_run(cube, data["order"], (depth,), depth)[str(depth)]
    if (
        any(v != record["metrics"][k] for k, v in metrics.items() if k in record["metrics"])
        or not {"average", "bwt", "immediate", "acquisition", "per_task", "forward_transfer"}
        <= record["metrics"].keys()
        or (arm in ARMS and record["metrics"] != metrics)
    ):
        raise ValueError("Published scores differ from their generating matrix.")
    return metrics


def check_exposure(data, model, bench, arm):
    rec = data["run"]
    cfg = protocol.config(rec)
    prior = existing(model, bench, MAIN)["run"]
    order = data["order"]
    if (
        cfg.seed != 11
        or cfg.rank != 8
        or cfg.auxiliary_depth_weight != 0
        or cfg.train_depth != DEPTH[model]
        or cfg.model != model
        or cfg.strength != (0 if arm == "without-fisher" else 0.1)
        or rec["training"].keys() != {str(i + 1) for i in range(len(order))}
    ):
        raise ValueError("Inconsistent rank, training depth or stage coverage.")
    for key, step in rec["training"].items():
        ref = prior["training"][key]
        reg = step["mean_weighted_regularizer"]
        if (
            not isfinite(reg)
            or (reg <= 0 if cfg.strength and int(key) > 1 else reg != 0)
            or any(step[k] != ref[k] for k in EXPOSURES)
        ):
            raise ValueError(f"Task exposure or regularizer mismatch at stage {key} of {arm}.")
        if arm in ARMS:
            runner.check_calibration(step["calibration"], cfg, arm, ref["calibration"]["tokens"])
        elif arm == "without-fisher":
            if "calibration" in step:
                raise ValueError("Unexpected calibration without Fisher.")
        elif step["calibration"]["tokens"] != ref["calibration"]["tokens"]:
            raise ValueError("Unequal calibration budgets.")


def history(steps):
    active = [s for k, s in steps.items() if int(k) > 1]
    total = sum(s["updates"] for s in active)
    reg = sum(s["mean_weighted_regularizer"] * s["updates"] for s in active) / total
    records = [s["calibration"] for s in steps.values() if "calibration" in s]
    trace = sum(c["trace_sum"] for c in records)
    retained = sum(c["captured_trace_sum"] for c in records)
    return {
        "regularizer": reg,
        "training_seconds": sum(s["seconds"] for s in steps.values()),
        "calibration_seconds": sum(c["seconds"] for c in records),
        "trace": mean(c["trace_sum"] for c in records) if records else None,
        "captured": retained / len(records) if records else None,
        "retained": retained / trace if records else None,
    }


def evidence(data, model, bench, arm):
    """Link repository-only results to the recorded code, dev gate, checkpoints and stage receipts."""
    if arm not in ARMS or (data["model"], data["benchmark"], data["arm"]) != (model, bench, arm):
        raise ValueError("Wrong ablation group.")
    record = data["run"]
    cfg = runner.recipe(runner.ROOT, model, bench, arm)
    proof = data["training_proof"]
    artifacts = record["artifacts"]
    files = artifacts["files"]
    prep = read(PRE / "preparation.json")
    folder = f"{model}/{bench}"
    expected_frozen = (
        read(PRE / "frozen-proof.json")["sha256"]
        if (model, bench) == runner.RENEW
        else prep["references"][folder]["frozen"]
    )
    if (
        proof["status"] != "complete"
        or proof["gpu"] not in BASE.PHYSICAL_GPUS
        or set(files) != set(evaluation.FILES)
        or not all(map(BASE.MAIN.is_digest, files.values()))
        or record["config"] != runner.as_json(runner.configuration_recipe(cfg))
        or record["estimator"] != runner.specification(cfg, arm)
        or data["rescore_sha256"] != dataset_hash(Path(audit.__file__))
        or file_hash(record["config"]) != files["config.json"]
        or file_hash(proof) != files["verified.json"]
        or file_hash(record["estimator"]) != files["estimator.json"]
        or proof["frozen_sha256"] != expected_frozen
        or proof["spec_sha256"] != files["estimator.json"]
        or proof["config_sha256"] != files["config.json"]
        or proof["config_sha256"] != prep["configs"][f"{folder}/{arm}/config.json"]
        or proof["preparation_sha256"] != dataset_hash(PRE / "preparation.json")
        or proof["development_sha256"] != dataset_hash(PRE / "receipt.json")
        or not BASE.MAIN.is_digest(proof["first_factors"])
    ):
        raise ValueError("Invalid link between estimator, preflight and training.")
    stages = range(1, len(data["order"]) + 1)
    depth = cfg.train_depth
    snapshots = artifacts["checkpoints"]
    outputs = {"training.json": files["training.json"]}
    predictions = {}
    for i in stages:
        state = snapshots[str(i)]
        file = f"stage-{i}.pt"
        if state["file"] != file or state["bytes"] <= 0 or not BASE.MAIN.is_digest(state["sha256"]):
            raise ValueError("Invalid checkpoint.")
        outputs[file] = state["sha256"]
        journal(
            cfg,
            data,
            i,
            record["matrix"][str(i)],
            state["sha256"],
            artifacts["journals"][f"evaluation-{i}-depth-{depth}.json"],
        )
        for task in data["order"]:
            path = f"predictions/stage-{i}-depth-{depth}/{task}.json"
            predictions[path] = record["matrix"][str(i)][task]["predictions_sha256"]
    if (
        len(snapshots) != len(stages)
        or proof["outputs"] != outputs
        or artifacts["rescored_predictions"] != predictions
        or not all(map(BASE.MAIN.is_digest, predictions.values()))
    ):
        raise ValueError("Incomplete checkpoints or predictions.")
    reuse = None
    if (model, bench) != runner.RENEW:
        name = evaluation.PROOFS[model, bench]
        reuse = dataset_hash(Path(runner.REUSE.__file__).parent / "report/efficiency" / f"{name}.json")
    journals = {}
    for (lo, hi), receipt in zip(evaluation.blocks(model, bench, arm), data["generation"], strict=True):
        if (
            receipt["gpu"] not in BASE.PHYSICAL_GPUS
            or receipt["verification"] != files["verified.json"]
            or receipt["first"] != lo
            or receipt["last"] != hi
            or receipt["depth"] != depth
            or receipt["code"] != dataset_hash(Path(evaluation.__file__))
            or receipt["reuse"] != reuse
            or set(receipt["journals"]) != {str(i) for i in range(lo, hi + 1)}
        ):
            raise ValueError("Incomplete generation chain.")
        journals.update({f"evaluation-{k}-depth-{depth}.json": v for k, v in receipt["journals"].items()})
    if journals != artifacts["journals"] or not all(map(BASE.MAIN.is_digest, journals.values())):
        raise ValueError("Unverified generation journals.")


def validated(model, bench, arm):
    if arm in ARCHIVED:
        data = existing(model, bench, arm)
    else:
        data = read(evaluation.report(model, bench, arm))
        evidence(data, model, bench, arm)
    check_grid(data, model, bench, arm)
    check_exposure(data, model, bench, arm)
    return data


if __name__ == "__main__":
    copy_preflight()

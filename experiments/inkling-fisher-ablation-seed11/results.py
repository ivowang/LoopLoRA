"""Re-score every test answer and validate the rank-8 Inkling ablation archive."""

import argparse
from importlib import import_module
import json
from math import isfinite
from pathlib import Path

from looplora.deferred import _read_json
from looplora.metrics import summarize_run
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash, load_rows
from . import evaluation, evidence, runner

BASE = runner.BASE
MAIN = runner.MAIN
ROOT = runner.ROOT
REPORT = evidence.bundle() / "report"
COMPARE = import_module(runner.NATIVE + ".comparison")
LABELS = {MAIN: "Multi-depth Fisher（2,3）", "without-fisher": "无 Fisher", "final-fisher": "Final Fisher（3）", "fisher2": "Fisher(2)"}
IDENTITY = ("benchmark", "depth", "order", "samples", "frozen_scores", "model",
            "model_revision", "seed", "auxiliary_depth_weight", "source_sha256")
EXPOSURE = ("task", "train_examples", "example_exposures", "updates", "tokens", "target_tokens_by_epoch",
            "trainable_parameters", "padded_tokens")


def metrics(matrix, frozen, order):
    cube = {k: {"3": v} for k, v in ({"0": frozen} | matrix).items()}
    scores = summarize_run(cube, order, (3,), 3)["3"]
    return scores | {"bwt_trace": scores["bwt"] * (len(order) - 1) / len(order)}


def verify(bench, arm, data):
    """Portable checks. All score cells are bound to original journals and checkpoints."""
    prior = evaluation.main_result(bench)
    cfg = runner.main_recipe(bench) if arm == MAIN else runner.recipe(ROOT, bench, arm)
    run = data["run"]
    where = f"inkling-{bench}/{arm}"
    if (any(data.get(k) != prior[k] for k in IDENTITY)
            or COMPARE.portable_recipe(run["config"]) != COMPARE.portable_recipe(runner.canonical(cfg))):
        raise ValueError(f"Unmatched rank-8 control at {where}.")
    identities = {k: (v["count"], v["ids_sha256"]) for k, v in data["samples"].items()}
    BASE.MAIN.validate_grid(run["matrix"], identities, where)
    if run["training"].keys() != run["matrix"].keys():
        raise ValueError("Missing training stages.")
    for key, step in run["training"].items():
        target = prior["run"]["training"][key]
        penalty = step["mean_weighted_regularizer"]
        if (any(step[k] != target[k] for k in EXPOSURE) or not isfinite(penalty)
                or (penalty <= 0. if cfg.strength and int(key) > 1 else penalty != 0.)):
            raise ValueError(f"Changed training budget or regularizer at {where} stage {key}.")
        runner.SHARED.STUDY.check_calibration(step, cfg, where, expected_tokens=target["calibration"]["tokens"])
    calculated = metrics(run["matrix"], data["frozen_scores"], data["order"])
    if run["metrics"] != calculated:
        raise ValueError(f"Recomputed scores differ at {where}.")
    COMPARE.check_artifacts(bench, 3, arm, run, data["frozen_scores"], where)
    if arm != MAIN:
        evidence.verify(bench, arm, data)
        storage = data["frozen_storage"]
        runtime = runner.PACK.relative_runtime
        proof = dataset_hash(runtime.CONTROL)
        runtime.verify_binding(storage, proof)
        files = run["artifacts"]["files"]
        outputs = {f"stage-{s}.pt": f["sha256"] for s, f in run["artifacts"]["checkpoints"].items()}
        outputs["training.json"] = files[f"{bench}/{arm}/training.json"]
        if (storage["outputs"] != outputs or storage["preflight_sha256"] != proof
                or storage["worker_sha256"] != dataset_hash(Path(runner.__file__))
                or storage["config_sha256"] != files[f"{bench}/{arm}/config.json"]
                or storage["status"] != "complete" or storage["source_sha256"] != data["source_sha256"]
                or storage["weights"]["state_sha256"] != runner.PACK.storage.STATE_SHA256
                or storage["weights"]["checked"] != 693 or storage["weights"]["expanded"] != 40
                or storage["gpu"] not in BASE.PHYSICAL_GPUS):
            raise ValueError("Incomplete link between training and predictions.")
    return calculated


def first_differences(old, new):
    if not old or [r["id"] for r in old] != [r["id"] for r in new]:
        raise ValueError("First-stage item order differs.")
    return {"count": len(old), "text": sum(a["prediction"] != b["prediction"] for a, b in zip(old, new)),
            "finish_reason": sum(a["finish_reason"] != b["finish_reason"] for a, b in zip(old, new))}


def audit(bench, arm):
    job = evaluation.trainer(bench, arm)
    cfg = runner.binding(job, bench, False)
    directory = job.config.parent
    prior = evaluation.main_result(bench)
    verify(bench, MAIN, prior)
    result = evaluation.finalize(bench, arm)
    training = _read_json(directory / "training.json")
    if (result["scores"]["0"]["3"] != prior["frozen_scores"] or result["steps"] != training["steps"]
            or result["meta"]["evaluator"] != COMPARE.evaluation_inputs(bench, 3)["evaluator"]):
        raise ValueError(f"Expected main reference, matching evaluator and training at {directory}.")
    BASE.CRG.verify_training(cfg, prior["source_sha256"])
    counts = BASE.MAIN.encoded_train_counts(directory / "train.log")
    budgets = BASE.MAIN.training_budget(result["steps"], prior | {"epochs": cfg.epochs}, directory, encoded=counts)
    files = [job.config, directory / "training.json", directory / "results.json", directory / "train.log"]
    samples = {task: load_rows(BASE.MANIFESTS[bench], task, "test") for task in prior["order"]}
    predictions, checkpoints, differences, matrix = {}, {}, {}, {}
    for stage in range(1, len(prior["order"]) + 1):
        key = str(stage)
        budgets[key]["mean_weighted_regularizer"] = result["steps"][key]["mean_weighted_regularizer"]
        checkpoint = directory / f"stage-{stage}.pt"
        checkpoints[key] = {"sha256": dataset_hash(checkpoint), "file": checkpoint.relative_to(ROOT).as_posix(),
                            "bytes": checkpoint.stat().st_size}
        files.append(directory / f"evaluation-{stage}-depth-3.json")
        matrix[key] = result["scores"][key]["3"]
        for task, examples in samples.items():
            rel = f"predictions/stage-{stage}-depth-3/{task}.json"
            file = directory / rel
            predictions[file.relative_to(ROOT).as_posix()] = BASE.MAIN.audit_predictions(
                file, task, examples, matrix[key][task])
            if stage == 1:
                original = runner.main_directory(bench, False) / rel
                require_digest(original, prior["run"]["matrix"][key][task]["predictions_sha256"])
                differences[task] = first_differences(json.loads(original.read_bytes()), json.loads(file.read_bytes()))
    record = {"origin": "fresh Inkling training and evaluation", "config": _read_json(job.config),
              "matrix": matrix, "training": budgets, "metrics": metrics(matrix, prior["frozen_scores"], prior["order"]),
              "artifacts": {"files": {p.relative_to(ROOT).as_posix(): dataset_hash(p) for p in files},
                            "checkpoints": checkpoints, "rescored_predictions": predictions}}
    data = {k: prior[k] for k in IDENTITY} | {
        "run": record, "frozen_storage": _read_json(directory / "frozen-storage.json"),
        "first_differences": differences, "anchor": evidence.anchor(record),
        "generation": [_read_json(j.outputs[0]) for j in evaluation.blocks(bench, arm).values()]}
    verify(bench, arm, data)
    out = REPORT / bench
    out.mkdir(parents=True, exist_ok=True)
    write_if_unset(out / f"{arm}.json", data)
    return data


def read(bench, arm):
    data = evaluation.main_result(bench) if arm == MAIN else _read_json(REPORT / bench / f"{arm}.json")
    verify(bench, arm, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "verify"))
    parser.add_argument("--bench", choices=BASE.TASKS)
    parser.add_argument("--arm", choices=runner.ARMS)
    args = parser.parse_args()
    for bench, arm in runner.PRIORITY:
        if args.bench and args.bench != bench or args.arm and args.arm != arm:
            continue
        data = (audit if args.mode == "audit" else read)(bench, arm)
        row = data["run"]["metrics"]
        print(bench, arm, {k: 100 * row[k] for k in ("average", "immediate", "bwt")}, flush=True)

"""Re-score each generated response against its exact evaluation example and checkpoint."""

from argparse import ArgumentParser
from pathlib import Path

from looplora import run
from looplora.deferred import _read_json as read
from looplora.metrics import summarize_run
from looplora.reproduce import write_if_unset
from looplora.run import dataset_hash
from . import runner


def rescore(cfg, path, task, examples, point):
    digest = runner.BASE.MAIN.audit_predictions(path, task, examples, point)
    if cfg.panel_cap and len(examples) > cfg.panel_cap:
        indices = run.panel_indices(examples, cfg.panel_cap, cfg.eval_seed)
        records = runner.protocol.read(path)
        sub = run.measured_score(task, [examples[i] for i in indices], [records[i]["prediction"] for i in indices])
        if point["panel"] != sub:
            raise ValueError(f"Panel disagrees at {path}.")
    elif "panel" in point:
        raise ValueError(f"Unrequested panel at {path}.")
    return digest


def check_journal(cfg, path, stage, digest, meta, row):
    key = {k: meta[k] for k in ("config", "evaluation", "evaluator")}
    key.update(stage=stage, depth=cfg.train_depth, checkpoint_sha256=digest)
    if read(path) != {"_meta": key, str(cfg.train_depth): row}:
        raise ValueError(f"Unbound scores or checkpoint at {path}.")


def verify_cells(cfg, bench, result, proof, *, dev):
    directory = Path(cfg.run_dir)
    depth = cfg.train_depth
    expected = list(runner.BASE.TASKS[bench][:cfg.stage_limit or None])
    meta, scores = result["meta"], result["scores"]
    train = read(directory / "training.json")
    reference = read(Path(cfg.frozen_reference))
    if (meta != train["meta"] | {"evaluator": reference["meta"]["evaluator"]}
            or meta["order"] != expected or meta["evaluation"] != reference["meta"]["evaluation"]
            or result["steps"] != train["steps"] or scores["0"] != train["scores"]["0"]
            or set(scores) != {str(i) for i in range(len(expected)+1)}
            or result["summary"] != summarize_run(scores, expected, cfg.depths, depth)):
        raise ValueError(f"Run summary, supervision or evaluation mismatch at {directory}.")
    samples = {t: run.evaluation_records(cfg, Path(cfg.manifest), t, depth) for t in expected}
    if not dev:
        original = runner.protocol.archive(cfg.model, bench, runner.MAIN)[0]
        for task, rows in samples.items():
            source = original["samples"][task]
            if (len(rows) != source["count"] or runner.protocol.digest([r["id"] for r in rows]) != source["ids_sha256"]
                    or dataset_hash(Path(cfg.manifest).parent / task / "test.jsonl") != source["test_sha256"]):
                raise ValueError(f"Unmatched main samples in {task}.")
    predictions, checkpoints, matrix, journals = {}, {}, {}, {}
    for stage in range(1, len(expected)+1):
        key = str(stage)
        snapshot = directory / f"stage-{stage}.pt"
        digest = proof["outputs"][snapshot.name]
        row = scores[key][str(depth)]
        if set(row) != set(expected) or set(scores[key]) != {str(depth)}:
            raise ValueError(f"Incomplete grid in {directory} stage {stage}.")
        journal = directory / f"evaluation-{stage}-depth-{depth}.json"
        check_journal(cfg, journal, stage, digest, meta, row)
        journals[journal.name] = dataset_hash(journal)
        checkpoints[key] = {"file": snapshot.name, "sha256": digest, "bytes": snapshot.stat().st_size}
        for task, examples in samples.items():
            path = directory / "predictions" / f"stage-{stage}-depth-{depth}" / f"{task}.json"
            predictions[str(path.relative_to(directory))] = rescore(cfg, path, task, examples, row[task])
        matrix[key] = row
    return {"checkpoints": checkpoints, "journals": journals, "rescored_predictions": predictions}, matrix


def audit(model, bench, arm, dev=False):
    cfg, proof = runner.verify_training(model, bench, arm, dev)
    folder = Path(cfg.run_dir)
    result = read(folder / "results.json")
    artifacts, matrix = verify_cells(cfg, bench, result, proof, dev=dev)
    files = ("config.json", "estimator.json", "training.json", "verified.json", "results.json", "train.log")
    artifacts["files"] = {key: dataset_hash(folder / key) for key in files}
    if dev:
        return {"cells": len(artifacts["rescored_predictions"]), "results": artifacts["files"]["results.json"],
                "predictions": sum(cell["count"] for row in matrix.values() for cell in row.values()),
                "predictions_hash": runner.protocol.digest(artifacts["rescored_predictions"])}
    original, _ = runner.protocol.archive(model, bench, runner.MAIN)
    counts = runner.BASE.MAIN.encoded_train_counts(folder / "train.log")
    budgets = runner.BASE.MAIN.training_budget(result["steps"], original | {"epochs": cfg.epochs}, folder, encoded=counts)
    for key, budget in budgets.items():
        budget["mean_weighted_regularizer"] = result["steps"][key]["mean_weighted_regularizer"]
    depth = str(cfg.train_depth)
    record = {"config": read(folder / "config.json"), "estimator": read(folder / "estimator.json"),
              "matrix": matrix, "training": budgets, "metrics": result["summary"][depth], "artifacts": artifacts}
    return {"run": record, "model": model, "benchmark": bench, "arm": arm, "order": original["order"],
            "samples": original["samples"], "training_proof": proof, "frozen_scores": result["scores"]["0"][depth],
            "evaluator": result["meta"]["evaluator"], "evaluation": result["meta"]["evaluation"]}


def development():
    runner.verify_development()
    data = {f"{m}/{b}/{a}": audit(m, b, a, dev=True) for m, b, a in runner.PRIORITY}
    if len(data) != 12 or any(item["cells"] != 4 for item in data.values()):
        raise ValueError("Incomplete preflight coverage.")
    write_if_unset(runner.DEV / "rescore.json", {"runs": data, "audit_sha256": dataset_hash(Path(__file__))})
    print("Development matrix audit passed", sum(v["predictions"] for v in data.values()))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.development:
        development()
    else:
        parser.error("Use --development or run the evaluation pipeline.")

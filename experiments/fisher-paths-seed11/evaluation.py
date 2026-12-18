"""Run native vLLM with matched request batching, then independently re-score complete rows."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

from looplora import deferred
from looplora.deferred import _read_json as read
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash
from . import runner, audit, manifest
from .runner import ROOT, BASE, REUSE

MODULE = f"{__package__}.evaluation"
REPORT = manifest.BUNDLE / "report"
FILES = ("config.json", "estimator.json", "training.json", "verified.json", "results.json", "train.log")
RANGES = {"trace": ((1, 4), (5, 8)), "crg": ((1, 4), (5, 7), (8, 10))}
PROOFS = {
    ("ouro", "trace"): "ouro-reuse",
    ("inkling", "trace"): "inkling-trace-reuse",
    ("inkling", "crg"): "inkling-reuse",
}


def report(model, bench, arm):
    return REPORT / f"{model}-{bench}" / f"{arm}.json"


def reference(model, bench, cfg):
    data, previous = runner.protocol.archive(model, bench, runner.MAIN)
    expected = runner.protocol.config(previous)
    for key in (
        "model",
        "seed",
        "rank",
        "eval_backend",
        "eval_cap",
        "eval_split",
        "eval_batch",
        "eval_seed",
        "panel_cap",
        "full_task_grid",
        "train_depth",
        "max_length",
        "max_new_tokens",
        "manifest",
        "vllm_max_num_seqs",
        "vllm_max_num_batched_tokens",
        "vllm_gpu_memory_utilization",
    ):
        if getattr(cfg, key) != getattr(expected, key):
            raise ValueError(f"Unmatched evaluation setting {key}.")
    return data


def check_protocol(model, bench, cfg):
    run = REUSE.ArchivedRun(cfg)
    data = reference(model, bench, cfg)
    original = read(runner.reference(model, bench, False) / "results.json")["meta"]
    BASE.MAIN.verify_evaluator(run.evaluator, original["evaluator"], run.root)
    if run.order != data["order"] or run.protocol != original["evaluation"]:
        raise ValueError("Different test protocol.")
    for name, item in data["samples"].items():
        if run.identities(name, cfg.train_depth)[0] != (item["count"], item["ids_sha256"]):
            raise ValueError(f"Unmatched task {name}.")
    return run


def validate_proof(proof, model, run, records_per_stage):
    if (
        sorted(map(int, proof["reference_journals_sha256"])) != proof["stages"]
        or proof["predictions_compared"] != len(proof["stages"]) * records_per_stage
        or not proof["exact_parity"]
        or proof["differences"]
        or proof["model"] != model
        or len(set(proof["stages"])) < 2
        or proof["depth"] != run.config.train_depth
        or proof["evaluation"] != run.protocol
        or proof["evaluator"] != run.evaluator
    ):
        raise ValueError("Unmatched vLLM reuse check.")


def reuse_proof(model, bench, run):
    if (model, bench) == runner.RENEW:
        return None  # Ouro CRG runs one fresh engine per stage.
    name = PROOFS[model, bench]
    path = Path(REUSE.__file__).parent / "report/efficiency" / f"{name}.json"
    proof = read(path)
    samples = runner.protocol.archive(model, bench, runner.MAIN)[0]["samples"]
    validate_proof(proof, model, run, sum(item["count"] for item in samples.values()))
    for stage, sha in proof["reference_journals_sha256"].items():
        require_digest(Path(proof["run"]) / f"evaluation-{stage}-depth-{proof['depth']}.json", sha)
    return dataset_hash(path)


def blocks(model, bench, arm):
    training = runner.task(ROOT, model, bench, arm, False, "train")
    folder = training.config.parent
    bounds = tuple((i, i) for i in range(1, 11)) if (model, bench) == runner.RENEW else RANGES[bench]
    result = {}
    for first, last in bounds:
        name = f"eval-{first}-{last}"
        cmd = (*runner.command(model, MODULE), "generate", model, bench, arm, "--first", str(first))
        result[first, last] = BASE.Job(
            f"{model} {bench} {arm} vLLM {first}-{last}",
            cmd,
            training.config,
            folder / f"{name}.log",
            1,
            (folder / f"{name}.json",),
            training.outputs,
        )
    return result


def score_job(model, bench, arm):
    blocks_for_run = list(blocks(model, bench, arm).values())
    cfg = blocks_for_run[0].config
    cmd = (*runner.command(model, MODULE), "score", model, bench, arm)
    return BASE.Job(
        f"{model} {bench} {arm} rescoring",
        cmd,
        cfg,
        cfg.with_name("rescore.log"),
        0,
        (cfg.with_name("results.json"), report(model, bench, arm)),
        tuple(item for block in blocks_for_run for item in block.outputs),
    )


def evidence(model, bench, run, first, last):
    depth = run.config.train_depth
    hashes = {}
    for i in range(first, last + 1):
        snap = run.checkpoint_hash(i)
        run.read_shard(i, depth, run.shard_metadata(i, depth, snap), complete=True)
        hashes[str(i)] = dataset_hash(run.journal(i, depth))
    return {
        "first": first,
        "last": last,
        "depth": depth,
        "journals": hashes,
        "verification": dataset_hash(run.root / "verified.json"),
        "reuse": reuse_proof(model, bench, run),
        "code": dataset_hash(Path(__file__)),
    }


def generate(model, bench, arm, first):
    ((first, last),) = (span for span in blocks(model, bench, arm) if span[0] == first)
    job = blocks(model, bench, arm)[first, last]
    gpu = runner.leased_gpu(job)
    cfg, _ = runner.verify_training(model, bench, arm, False)
    run = check_protocol(model, bench, cfg)
    if first == last:
        deferred.evaluate_depth(cfg, cfg.train_depth, first_stage=first, last_stage=last)
    else:
        reuse_proof(model, bench, run)
        REUSE.evaluate_range(cfg, first, last)
    write_if_unset(job.outputs[0], evidence(model, bench, run, first, last) | {"gpu": gpu})


def score(model, bench, arm):
    cfg = runner.binding(ROOT, model, bench, arm, False)
    run = check_protocol(model, bench, cfg)
    generated = []
    for (first, last), job in blocks(model, bench, arm).items():
        receipt = read(job.outputs[0])
        if receipt["gpu"] not in BASE.PHYSICAL_GPUS or receipt != evidence(model, bench, run, first, last) | {
            "gpu": receipt["gpu"]
        }:
            raise ValueError("Mismatched generation receipt.")
        generated.append(receipt)
    # The official finalizer checks checkpoints, stage zero and the full grid.
    deferred.finalize(cfg)
    data = audit.audit(model, bench, arm)
    path = report(model, bench, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(path, data | {"generation": generated, "rescore_sha256": dataset_hash(Path(audit.__file__))})


def check_files(cfg, order, artifacts, matrix):
    """Revalidate the complete on-disk file set even if the scheduler skipped a completed job."""
    folder, depth = Path(cfg.run_dir), cfg.train_depth
    stages = range(1, len(order) + 1)
    predictions = {
        f"predictions/stage-{i}-depth-{depth}/{t}.json": matrix[str(i)][t]["predictions_sha256"]
        for i in stages
        for t in order
    }
    if (
        set(artifacts["files"]) != set(FILES)
        or artifacts["rescored_predictions"] != predictions
        or set(artifacts["checkpoints"]) != {str(i) for i in stages}
        or set(artifacts["journals"]) != {f"evaluation-{i}-depth-{depth}.json" for i in stages}
    ):
        raise ValueError("Missing evidence or changed prediction hashes.")
    for name, sha in (predictions | artifacts["files"] | artifacts["journals"]).items():
        require_digest(folder / name, sha)
    for i in stages:
        rec = artifacts["checkpoints"][str(i)]
        path = require_digest(folder / f"stage-{i}.pt", rec["sha256"])
        if rec["file"] != path.name or path.stat().st_size != rec["bytes"]:
            raise ValueError(f"Incorrect checkpoint metadata for {path}.")


def recheck_budget(cfg, original, train, recorded):
    folder = Path(cfg.run_dir)
    encoded = BASE.MAIN.encoded_train_counts(folder / "train.log")
    budget = BASE.MAIN.training_budget(train["steps"], original | {"epochs": cfg.epochs}, folder, encoded=encoded)
    for stage, output in budget.items():
        output["mean_weighted_regularizer"] = train["steps"][stage]["mean_weighted_regularizer"]
    if budget != recorded:
        raise ValueError("Published stage budgets do not match the raw training measurements.")


def recheck(model, bench, arm):
    """Check an existing score record without running vLLM or relying on the reporting host's CUDA build."""
    data = read(report(model, bench, arm))
    cfg = runner.binding(ROOT, model, bench, arm, False)
    folder = Path(cfg.run_dir)
    record = data["run"]
    artifacts = record["artifacts"]
    original = reference(model, bench, cfg)
    check_files(cfg, original["order"], artifacts, record["matrix"])
    proof = read(folder / "verified.json")
    train = read(folder / "training.json")
    scores = read(folder / "results.json")
    recheck_budget(cfg, original, train, record["training"])
    depth = str(cfg.train_depth)
    require_digest(Path(cfg.frozen_reference), proof["frozen_sha256"])
    require_digest(runner.DEV / "receipt.json", proof["development_sha256"])
    require_digest(ROOT / "preparation.json", proof["preparation_sha256"])
    outputs = {x["file"]: x["sha256"] for x in artifacts["checkpoints"].values()}
    outputs["training.json"] = artifacts["files"]["training.json"]
    if (
        data["rescore_sha256"] != dataset_hash(Path(audit.__file__))
        or data["training_proof"] != proof
        or proof["status"] != "complete"
        or proof["outputs"] != outputs
        or proof["config_sha256"] != artifacts["files"]["config.json"]
        or proof["spec_sha256"] != artifacts["files"]["estimator.json"]
        or record["config"] != read(folder / "config.json")
        or record["estimator"] != read(folder / "estimator.json")
        or data["evaluator"] != scores["meta"]["evaluator"]
        or data["evaluation"] != scores["meta"]["evaluation"]
        or data["frozen_scores"] != scores["scores"]["0"][depth]
        or scores["steps"] != train["steps"]
        or record["metrics"] != scores["summary"][depth]
        or data["order"] != original["order"]
        or record["matrix"] != {k: row[depth] for k, row in scores["scores"].items() if k != "0"}
    ):
        raise ValueError("Scored evidence no longer matches training or generation.")
    recorded = SimpleNamespace(protocol=data["evaluation"], config=cfg, evaluator=data["evaluator"])
    proof_sha = reuse_proof(model, bench, recorded)
    for ((first, last), job), saved in zip(blocks(model, bench, arm).items(), data["generation"], strict=True):
        hashes = {
            str(i): artifacts["journals"][f"evaluation-{i}-depth-{depth}.json"] for i in range(first, last + 1)
        }
        expected = {
            "first": first,
            "last": last,
            "depth": cfg.train_depth,
            "journals": hashes,
            "reuse": proof_sha,
            "verification": artifacts["files"]["verified.json"],
            "code": dataset_hash(Path(__file__)),
        }
        if (
            saved["gpu"] not in BASE.PHYSICAL_GPUS
            or saved != expected | {"gpu": saved["gpu"]}
            or read(job.outputs[0]) != saved
        ):
            raise ValueError(f"Generation record no longer matches {job.name}.")
    return data


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "score"))
    parser.add_argument("model", choices=runner.DEPTH)
    parser.add_argument("bench", choices=BASE.TASKS)
    parser.add_argument("arm", choices=runner.ARMS)
    parser.add_argument("--first", type=int)
    args = parser.parse_args()
    if args.mode == "generate":
        generate(args.model, args.bench, args.arm, args.first)
    else:
        score(args.model, args.bench, args.arm)

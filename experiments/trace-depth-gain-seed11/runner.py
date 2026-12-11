"""Train and evaluate the four-round TRACE comparison with up to four GPUs."""

import argparse
from hashlib import sha256
from importlib import import_module
import math
from pathlib import Path
import sys
import time

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, configuration_recipe, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes, verified_manifest


BUNDLE = Path(__file__).resolve().parent
PREFLIGHT = BUNDLE / "preflight.py"
MANIFEST_SHA256 = "dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531"
OURO_SNAPSHOT = {
    "hf_snapshot_implementation_sha256": "9f1556bdab691d6d4779717054607ddddb79e4e7c1928c011f1b356fd09b78ef",
    "hf_snapshot_weights_sha256": "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af",
}
ORDERS = ("order1", "order2")
METHODS = ("depth_gain_lora", "inflora", "sd_lora", "shared_incremental_lora")
STAGES = tuple(range(1, 9))
DEPTH = 4
RECEIPT = "preparation.json"
FROZEN = "frozen-reference.json"
SAMPLES = 7794

archive_runner = import_module("experiments.trace-spectral-vllm-seed11.runner")
local = archive_runner.local


def config_paths(output):
    return {(order, method): output / "train" / order / method / "config.json"
            for order in ORDERS for method in METHODS}


def recipes(output, manifest, cache):
    common = dict(
        manifest=str(manifest), cache_dir=str(cache), frozen_reference=str(output / FROZEN),
        train_depth=DEPTH, depths=(DEPTH,), primary_depths=(DEPTH,), seed=11, rank=8,
        epochs=5, train_cap=1000, max_length=2048, micro_batch=16, effective_batch=16, microbatch_tokens=8192,
        calibration_cap=128, calibration_batch=4, auxiliary_depth_weight=0., strength=0.,
        activation_checkpointing=True, eval_backend="vllm", eval_batch=64, panel_cap=0,
        full_task_grid=True, deferred_evaluation=True,
    )
    rates = {
        "depth_gain_lora": dict(learning_rate=.0003, depth_gain_lr=.005),
        "shared_incremental_lora": dict(learning_rate=.0003),
        "inflora": dict(learning_rate=.0005),
        "sd_lora": dict(learning_rate=.001, sd_amplitude_lr=.008),
    }
    return {(order, method): Config(run_dir=str(path.parent), order=order, method=method,
                                    **common, **rates[method])
            for (order, method), path in config_paths(output).items()}


def preparation(output, manifest, cache):
    tasks, digest = verified_manifest(manifest, stage_limit=0, development=False)
    data = _read_json(manifest)
    if (digest != MANIFEST_SHA256
            or any(data["orders"][order] != list(TASK_ORDERS["trace"][order]) for order in ORDERS)
            or sum(data["tasks"][task]["splits"]["test"]["count"] for task in tasks) != SAMPLES):
        raise ValueError("Use the archived TRACE seed-11 manifest with both official task orders.")
    configs = recipes(output, manifest, cache)
    for config in configs.values():
        config.validate()
    example = configs["order1", "depth_gain_lora"]
    evaluator = _evaluator_identity(example)
    if any(evaluator[key] != expected for key, expected in OURO_SNAPSHOT.items()):
        raise ValueError("Use the Ouro-1.4B snapshot identified by the archived TRACE study.")
    if (evaluator["packages"]["vllm"] or {}).get("version") != "0.18.0":
        raise ValueError("Install the pinned vLLM 0.18.0 evaluator.")
    paths = config_paths(output)
    payloads = {paths[key]: configuration_recipe(config) for key, config in configs.items()}
    receipt = {
        "version": 1, "source_sha256": source_hash(), "manifest_sha256": digest,
        "manifest": str(manifest), "cache": str(cache),
        "evaluation": signature_for_evaluation(example, digest), "evaluator": evaluator,
        "study_runner_sha256": dataset_hash(Path(__file__).resolve()),
        "study_preflight_sha256": dataset_hash(PREFLIGHT),
        "runner_sha256": dataset_hash(Path(archive_runner.__file__)),
        "preflight_sha256": dataset_hash(archive_runner.PREFLIGHT),
        "configs": {path.relative_to(output).as_posix(): sha256(config_bytes(payload)).hexdigest()
                    for path, payload in payloads.items()},
        "files": {},
    }
    return receipt, payloads, configs


def prepare(output, manifest, cache):
    output.mkdir(parents=True, exist_ok=True)
    with archive_runner.supervisor(output):
        receipt, payloads, _ = preparation(output, manifest, cache)
        for path, payload in payloads.items():
            local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
            require_digest(path, receipt["configs"][path.relative_to(output).as_posix()])
        write_if_unset(local(output / RECEIPT), receipt)
    print(f"Prepared {len(payloads)} fresh TRACE training recipes in {output}.", flush=True)


def verified_preparation(output):
    receipt = _read_json(local(output / RECEIPT))
    expected, payloads, configs = preparation(output, Path(receipt["manifest"]), Path(receipt["cache"]))
    if expected != receipt:
        raise ValueError("The prepared study, input data or environment has changed.")
    for path in payloads:
        require_digest(local(path), receipt["configs"][path.relative_to(output).as_posix()])
    return receipt, configs


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / FROZEN
    deferred = (sys.executable, "-m", "looplora.deferred")
    proofs, formal = [], []
    for method in METHODS:
        proof = output / "preflight" / f"{method}.json"
        command = (sys.executable, str(PREFLIGHT), "--config", str(paths["order1", method]),
                   "--output", str(proof))
        proofs.append(archive_runner.Work(method, command, proof.with_suffix(".log"), outputs=(proof,)))
    frozen_command = deferred + ("frozen", "--config", str(paths["order1", "inflora"]),
                                 "--depth", str(DEPTH), "--output", str(reference))
    frozen = [archive_runner.Work("Frozen Ouro depth 4", frozen_command, reference.with_suffix(".log"),
                                  outputs=(reference,))]
    for (order, method), path in paths.items():
        train = (sys.executable, "-m", "looplora.run", "--config", str(path))
        checkpoints = tuple(path.with_name(f"stage-{stage}.pt") for stage in STAGES)
        formal.append(archive_runner.Work(f"{order} {method} training", train, path.with_name("train.log"),
                                         reference, outputs=(path.with_name("training.json"), *checkpoints)))
    for first in STAGES[::2]:
        for (order, method), path in paths.items():
            formal.append(archive_runner.evaluation_job(
                deferred, path.parent, f"{order} {method}", DEPTH, first, first + 1, reference, fresh=True))
    return proofs, frozen, formal


def verify_preflight(job, receipt, root):
    proof = _read_json(local(job.outputs[0]))
    config = config_paths(root)["order1", job.name]
    if (proof["status"] != "passed" or proof["method"] != job.name
            or proof["source_sha256"] != receipt["source_sha256"]
            or proof["config_sha256"] != receipt["configs"][config.relative_to(root).as_posix()]
            or proof["depth"] != DEPTH or proof["training_updates"] != 3
            or proof["long_batch_padded_tokens"] != 8192):
        raise ValueError(f"Preflight does not match the prepared {job.name} recipe.")
    errors = proof["backend_max_logprob_error"], proof["roundtrip_max_logprob_error"]
    if not all(math.isfinite(value) and 0 <= value <= limit for value, limit in zip(errors, (.5, .05))):
        raise ValueError(f"Unverified backend readouts for {job.name}.")


def verify_existing_shards(config, active_outputs):
    directory = Path(config.run_dir)
    stages = [stage for stage in STAGES if (path := local(directory / f"evaluation-{stage}-depth-4.json")).is_file()
              and path not in active_outputs]
    if not stages:
        return
    run = _Run(config)
    for stage in stages:
        path = run.journal(stage, DEPTH)
        metadata = run.shard_metadata(stage, DEPTH, run.checkpoint_hash(stage))
        try:
            scores = run.read_shard(stage, DEPTH, metadata, complete=False)
            if any(not 0 <= point["score"] <= 1 for point in scores.values()):
                raise ValueError("TRACE score outside the unit interval.")
        except (ValueError, KeyError) as error:
            if (directory / "results.json").is_file():
                raise ValueError(f"A finalized run contains an invalid score shard at {path}.") from error
            rejected = directory / "rejected-shards"
            rejected.mkdir(exist_ok=True)
            archived = rejected / f"{path.stem}-{time.time_ns()}.json"
            path.rename(archived)
            print(f"Preserved invalid shard in {archived}. The evaluator will regenerate it. {error}", flush=True)


def execute(output, gpus):
    output = local(output)
    with archive_runner.supervisor(output):
        receipt, configs = verified_preparation(output)
        for config in configs.values():
            archive_runner.validate_fresh_training(config, receipt)
        proofs, frozen, formal = planned_jobs(output)
        active_outputs = {path for job in formal if archive_runner.lease_gpu(job.lease) is not None
                          for path in job.outputs}
        for config in configs.values():
            verify_existing_shards(config, active_outputs)
        (output / "preflight").mkdir(exist_ok=True)
        jobs = proofs + frozen + formal
        failed = archive_runner.schedule(proofs + frozen, jobs, output, receipt, gpus, len(gpus))
        if failed:
            raise RuntimeError("\n".join(failed))
        for job in proofs:
            verify_preflight(job, receipt, output)
        run = _Run(configs["order1", "inflora"])
        reference = _read_json(local(output / FROZEN))
        if reference["meta"] != {"evaluation": run.protocol, "evaluator": run.evaluator}:
            raise ValueError("Frozen Ouro scores use a different evaluation protocol.")
        run.validate_scores(reference["scores"]["0"][str(DEPTH)], 0, DEPTH, FROZEN, complete=True)
        failed = archive_runner.schedule(formal, jobs, output, receipt, gpus, len(gpus))
        if failed:
            raise RuntimeError("\n".join(failed))
        for config in configs.values():
            finalize(config)


def status(output):
    for (order, method), path in config_paths(output).items():
        progress = path.with_name("training.json")
        if not progress.is_file():
            progress = path.with_name("progress.json")
        done = _read_json(progress)["done"] if progress.is_file() else 0
        scored = sum(archive_runner.stage_complete(path.with_name(f"evaluation-{stage}-depth-4.json"), DEPTH)
                     for stage in STAGES)
        print(f"{order} {method}: trained {done}/8, evaluated {scored}/8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "status"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
            command.add_argument("--cache-dir", type=Path, default=archive_runner.DEFAULT_CACHE)
        if name == "run":
            command.add_argument("--gpus", type=int, nargs="+", choices=range(4), default=list(range(4)))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "prepare":
        prepare(output, args.manifest.resolve(strict=True), args.cache_dir.resolve(strict=True))
    elif args.command == "status":
        status(output)
    else:
        gpus = set(args.gpus)
        if len(gpus) != len(args.gpus) or gpus - archive_runner.gpu_inventory().keys():
            parser.error("Select distinct physical GPUs among indices 0–3.")
        execute(output, gpus)


if __name__ == "__main__":
    main()

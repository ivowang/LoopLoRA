"""Replay only TRACE depth 1 from the two completed Fisher checkpoint sets."""

import argparse
import gc
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import signal
import subprocess
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from looplora.deferred import _Run, _read_json, matching_settings
from looplora.reproduce import require_digest, saved_settings, write_if_unset
from looplora.run import Config, dataset_hash, event, signature_for_evaluation, source_hash
from looplora.spectral_experiments import config_bytes
from looplora.vllm_backend import loop_correction_rank


SCRIPT = Path(__file__).resolve()
PACKAGE = f"experiments.{SCRIPT.parent.name}"
main_runner = import_module(f"{PACKAGE}.runner")
preflight = import_module(f"{PACKAGE}.preflight")
four_depth_report = import_module(f"{PACKAGE}.four_depth_report")
scheduler = main_runner.archive_runner
local = scheduler.local

DEPTH = 1
DEPTHS = (DEPTH, *main_runner.DEPTHS)
ORDERS = main_runner.ORDERS
STAGES = main_runner.STAGES
RANK = main_runner.RANK
GPUS = frozenset(range(4))
BASELINE = "train/order1/fisher234/config.json"
PREPARATION = main_runner.RECEIPT
COMPLETION = "completion.json"
FROZEN = "frozen-depth-1.json"
PROOF = "preflight/depth-1.json"
TRAINING_PROOF = "preflight/training-proof.json"
ABLATIONS = four_depth_report.ABLATIONS


def missing_training(root):
    return [path.with_name("training.json") for (mode, _), path in main_runner.config_paths(root).items()
            if mode == "train" and not local(path.with_name("training.json")).is_file()]


def checked_canary(root, receipt):
    _, training, depths, _ = main_runner.planned_jobs(root)
    training_digest = main_runner.checked_training_proof(training, receipt)
    if training_digest is None or not all(main_runner.check_depth_proof(job, receipt, depth, training_digest)
                                          for depth, job in zip(main_runner.DEPTHS, depths, strict=True)):
        raise ValueError(f"Expected the accepted Fisher234 canary in {root / 'preflight'}.")
    return {"training_proof_sha256": training_digest, "main_config_sha256": receipt["configs"][BASELINE]}


def fresh_replay(config, training, receipt):
    scheduler.validate_fresh_training(config, receipt)
    directory = Path(config.run_dir)
    started = local(directory / "started.json")
    if not started.is_file():
        raise FileNotFoundError(f"Missing fresh training metadata in {started}.")
    settings = _read_json(started)["config"]
    protocol = training["meta"]["evaluation"]
    steps = training["steps"]
    stages = {}
    for stage in STAGES:
        step = str(stage)
        preflight.matching_calibration_tokens(steps[step]["calibration"])
        path = local(directory / f"stage-{stage}.pt")
        digest = dataset_hash(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (checkpoint.get("done") != stage or checkpoint.get("config") != settings
                or checkpoint.get("evaluation") != protocol or checkpoint.get("scores") != training["scores"]
                or config_bytes(checkpoint.get("steps")) != config_bytes({str(i): steps[str(i)]
                                                                           for i in STAGES[:stage]})
                or not isinstance(checkpoint.get("bank"), dict) or not checkpoint["bank"]):
            raise ValueError(f"Inconsistent fresh stage {stage} checkpoint in {path}.")
        stages[step] = {"file": path.name, "sha256": digest}
        for depth in main_runner.DEPTHS:
            journal = local(directory / f"evaluation-{stage}-depth-{depth}.json")
            if journal.is_file():
                metadata = {"config": settings, "evaluation": protocol, "stage": stage, "depth": depth,
                            "checkpoint_sha256": digest, "evaluator": receipt["evaluator"]}
                if _read_json(journal).get("_meta") != metadata:
                    raise ValueError(f"Fresh checkpoint provenance differs in {journal}.")
    return {"directory": str(directory), "config": settings, "evaluation": protocol, "stages": stages}


def preparation(root, output):
    if pending := missing_training(root):
        raise FileNotFoundError(f"Wait for completed Fisher234 training in {', '.join(map(str, pending))}.")
    main_receipt, main_configs = main_runner.load_prepared(root)
    baseline = main_configs["train", "order1"]
    main_paths = main_runner.config_paths(root)
    original_replays = {order: _read_json(local(main_paths["replay", order].with_name("replay.json")))
                        for order in ORDERS}
    checkpoint_dirs = {order: Path(replay["directory"]) for order, replay in original_replays.items()}
    expected, _, archive_prepared = main_runner.preparation(root, Path(baseline.manifest), Path(baseline.cache_dir),
                                                            checkpoint_dirs)
    if main_receipt != expected:
        raise ValueError(f"The signed Fisher-depth preparation differs in {root / PREPARATION}.")
    manifest = main_receipt["manifest_sha256"]
    depths = {key: list(DEPTHS) for key in ("depths", "primary_depths")}
    protocol = signature_for_evaluation(baseline, manifest) | depths
    payloads, training_sources = {}, {}
    for (mode, order), path in main_runner.config_paths(output).items():
        main_path = main_paths[mode, order]
        source = local(main_path.with_name("training.json"))
        training = _read_json(source)
        tasks = list(main_runner.TASK_ORDERS["trace"][order])
        if (training["done"] != len(STAGES) or training["meta"]["order"] != tasks
                or training["steps"].keys() != set(map(str, STAGES))
                or [training["steps"][str(stage)]["task"] for stage in STAGES] != tasks):
            raise ValueError(f"Expected eight completed TRACE stages in {source}.")
        original = main_configs[mode, order]
        replay = fresh_replay(original, training, main_receipt) if mode == "train" else original_replays[order]
        recipe = _read_json(local(main_path)) | depths | {
            "run_dir": str(path.parent), "frozen_reference": str(output / FROZEN),
        }
        config = Config(**recipe)
        config.validate()
        settings = saved_settings(config)
        original_depths = {key: replay["config"][key] for key in depths}
        if (signature_for_evaluation(config, manifest) != protocol
                or not matching_settings(replay["config"], settings, different_depths=True)
                or replay["evaluation"] != protocol | original_depths):
            raise ValueError(f"Cannot extend the original evaluation protocol in {main_path}.")
        payloads[path] = recipe
        payloads[path.with_name("replay.json")] = replay
        payloads[path.with_name("training.json")] = {
            "done": len(STAGES), "scores": {}, "steps": training["steps"],
            "meta": training["meta"] | {"config": settings, "evaluation": protocol},
        }
        training_sources[source.parent.relative_to(root).as_posix()] = dataset_hash(source)

    receipt = {"version": 1, "source_sha256": main_receipt["source_sha256"], "manifest_sha256": manifest,
               "evaluator": main_receipt["evaluator"], "archive_sha256": main_runner.ARCHIVE_SHA256,
               "main_preparation_sha256": dataset_hash(local(root / PREPARATION)),
               "depth1_runner_sha256": dataset_hash(SCRIPT),
               "four_depth_report_sha256": dataset_hash(Path(four_depth_report.__file__)),
               "canary": checked_canary(root, main_receipt),
               "training_sources": training_sources, "configs": {}, "files": {}}
    for path, payload in payloads.items():
        section = "configs" if path.name == "config.json" else "files"
        receipt[section][path.relative_to(output).as_posix()] = sha256(config_bytes(payload)).hexdigest()
    return receipt, payloads, archive_prepared


def load_prepared(root):
    output = local(root / "depth1")
    receipt = _read_json(local(output / PREPARATION))
    paths = main_runner.config_paths(output)
    config_names = {path.relative_to(output).as_posix() for path in paths.values()}
    file_names = {path.with_name(name).relative_to(output).as_posix()
                  for path in paths.values() for name in ("training.json", "replay.json")}
    training_names = {path.parent.relative_to(output).as_posix() for path in paths.values()}
    if (receipt["version"] != 1 or receipt["archive_sha256"] != main_runner.ARCHIVE_SHA256
            or receipt["source_sha256"] != source_hash() or receipt["configs"].keys() != config_names
            or receipt["files"].keys() != file_names or receipt["training_sources"].keys() != training_names):
        raise ValueError(f"Expected a compatible depth-1 preparation in {output / PREPARATION}.")
    require_digest(SCRIPT, receipt["depth1_runner_sha256"])
    require_digest(Path(four_depth_report.__file__), receipt["four_depth_report_sha256"])
    require_digest(local(root / PREPARATION), receipt["main_preparation_sha256"])
    require_digest(local(root / TRAINING_PROOF), receipt["canary"]["training_proof_sha256"])
    require_digest(local(root / BASELINE), receipt["canary"]["main_config_sha256"])
    for name, digest in receipt["training_sources"].items():
        require_digest(local(root / name / "training.json"), digest)
    for name, digest in receipt["files"].items():
        require_digest(local(output / name), digest)
    configs = {}
    for key, path in paths.items():
        digest = receipt["configs"][path.relative_to(output).as_posix()]
        configs[key] = Config(**_read_json(require_digest(local(path), digest)))
        configs[key].validate()
    return receipt, configs


def ensure_prepared(root):
    output = local(root / "depth1")
    receipt_path = local(output / PREPARATION)
    if output.is_dir() and not receipt_path.is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
        raise ValueError(f"Use an empty or previously prepared depth-1 output at {output}.")
    receipt, payloads, archive_prepared = preparation(root, output)
    output.mkdir(exist_ok=True)
    write_if_unset(receipt_path, receipt)
    for path, payload in payloads.items():
        local(path).parent.mkdir(parents=True, exist_ok=True)
        write_if_unset(path, payload)
    _, configs = load_prepared(root)
    return receipt, configs, archive_prepared


def planned_jobs(root):
    output = root / "depth1"
    config = str(output / BASELINE)
    deferred = (sys.executable, "-m", "looplora.deferred")
    frozen = output / FROZEN
    command = deferred + ("frozen", "--config", config, "--depth", str(DEPTH), "--output", str(frozen))
    frozen_job = scheduler.Work("frozen depth 1", command, frozen.with_suffix(".log"), outputs=(frozen,))
    proof = output / PROOF
    command = (sys.executable, str(SCRIPT), "preflight", "--root", str(root))
    proof_job = scheduler.Work("preflight depth 1", command, proof.with_suffix(".log"), outputs=(proof,))
    paths = main_runner.config_paths(output)
    evaluation = [scheduler.evaluation_job(deferred, path.parent, f"{order} {main_runner.PROFILES[mode]}",
                                           DEPTH, first, last, frozen, fresh=False)
                  for first, last in ((1, 4), (5, 8)) for (mode, order), path in paths.items()]
    return [proof_job, frozen_job], evaluation


def proof_identity(receipt):
    return {"status": "passed", "depth": DEPTH, "rank": RANK, "rank_capacity_per_projection": 16,
            "transformers_reference_sdpa_kernel": "MATH", "formal_config_sha256": receipt["configs"][BASELINE],
            "training_proof_sha256": receipt["canary"]["training_proof_sha256"],
            "source_sha256": receipt["source_sha256"], "manifest_sha256": receipt["manifest_sha256"]}


def validate_proof(proof, receipt, path):
    four_depth_report.validate_preflight(proof, proof_identity(receipt), path)


def run_preflight(root):
    receipt, configs = load_prepared(root)
    side = configs["train", "order1"]
    if _Run(side).evaluator != receipt["evaluator"]:
        raise ValueError("Use the locked Ouro snapshot and vLLM environment for the depth-1 preflight.")
    main_receipt = _read_json(local(root / PREPARATION))
    main_runner.verify_source(main_receipt)
    if checked_canary(root, main_receipt) != receipt["canary"]:
        raise ValueError("The accepted Fisher234 training canary has changed.")
    formal = Config(**_read_json(local(root / BASELINE)))
    proof_path = local(root / TRAINING_PROOF)
    canary = preflight.RANK32.canary_config(formal, proof_path)
    hashes = _read_json(proof_path)["stage_checkpoint_sha256"]
    states = {name: preflight.RANK32.read_checkpoint(canary, stage, hashes[str(stage)])
              for name, stage in (("first", preflight.STAGES[0]), ("last", preflight.STAGES[-1]))}
    states.update({name: preflight.without_band(states["last"], band)
                   for band, name in enumerate(ABLATIONS, start=1)})
    readouts = preflight.READOUTS
    with sdpa_kernel(SDPBackend.MATH):
        prompts, expected = readouts.transformer_readouts(side, DEPTH, states)
    gc.collect()
    torch.cuda.empty_cache()
    tasks = len(main_runner.TASK_ORDERS["trace"][side.order])
    actual = readouts.vllm_readouts(side, DEPTH, states, prompts, tasks)
    errors = {name: readouts.max_error(actual[name], values) for name, values in expected.items()}
    errors["reloaded"] = readouts.max_error(actual["reloaded"], expected["last"])

    def changes(observed):
        return {str(band): readouts.max_error(observed["last"], observed[name])
                for band, name in enumerate(ABLATIONS, start=1)}

    proof = proof_identity(receipt) | {
        "rank_capacity_per_projection": loop_correction_rank(side, tasks),
        "prompt_count": len(prompts), "target_count": sum(len(targets) for _, targets in prompts),
        "hf_max_logprob_errors": errors,
        "reload_max_logprob_error": readouts.max_error(actual["last"], actual["reloaded"]),
        "different_stage_max_logprob_change": readouts.max_error(actual["last"], actual["first"]),
        "band_ablation_max_logprob_changes": changes(actual),
        "hf_band_ablation_max_logprob_changes": changes(expected),
    }
    output = local(root / "depth1" / PROOF)
    validate_proof(proof, receipt, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_if_unset(output, proof)
    event("spectral_fisher_depth1_preflight", **proof)


def validate_outputs(output, receipt, runs, *, complete):
    proof = local(output / PROOF)
    if complete or proof.is_file():
        validate_proof(_read_json(proof), receipt, proof)
    frozen = local(output / FROZEN)
    if complete or frozen.is_file():
        run = runs["train", "order1"]
        shard = _read_json(frozen)
        if (shard["meta"] != {"evaluation": run.protocol, "evaluator": run.evaluator}
                or shard["scores"].keys() != {"0"} or shard["scores"]["0"].keys() != {str(DEPTH)}):
            raise ValueError(f"Incompatible frozen reference in {frozen}.")
        run.validate_scores(shard["scores"]["0"][str(DEPTH)], 0, DEPTH, frozen, complete=True)
    for run in runs.values():
        for stage in STAGES:
            if complete or local(run.journal(stage, DEPTH)).is_file():
                digest = run.checkpoint_hash(stage) if complete else run.replay["stages"][str(stage)]["sha256"]
                run.read_shard(stage, DEPTH, run.shard_metadata(stage, DEPTH, digest), complete=complete)


def completion(output, evaluations):
    return {"version": 1, "preparation_sha256": dataset_hash(local(output / PREPARATION)),
            "preflight_sha256": dataset_hash(local(output / PROOF)), "frozen_sha256": dataset_hash(local(output / FROZEN)),
            "evaluations": {path.relative_to(output).as_posix(): dataset_hash(local(path))
                            for job in evaluations for path in job.outputs}}


def execute(root, gpus, limit):
    if not gpus or not gpus <= GPUS or limit not in range(1, 5):
        raise ValueError("Use a GPU limit from 1 to 4 and physical GPU indices 0 through 3.")
    receipt, configs, archive_prepared = ensure_prepared(root)
    output = local(root / "depth1")
    preliminary, evaluations = planned_jobs(root)
    all_jobs = [*preliminary, *evaluations]
    runs = {key: _Run(config) for key, config in configs.items()}
    if any(run.evaluator != receipt["evaluator"] or run.replay is None for run in runs.values()):
        raise ValueError("Use the locked evaluator environment and checkpoint replay recipes.")
    done = local(output / COMPLETION)
    if done.is_file():
        validate_outputs(output, receipt, runs, complete=True)
        write_if_unset(done, completion(output, evaluations))
        print(f"32 depth-1 stage shards and the frozen reference are complete in {output}.", flush=True)
        return
    validate_outputs(output, receipt, runs, complete=False)
    if missing := gpus - scheduler.gpu_inventory().keys():
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")
    for job in all_jobs:
        local(job.log).parent.mkdir(parents=True, exist_ok=True)
    scheduler_receipt = receipt | {key: archive_prepared[key] for key in ("runner_sha256", "preflight_sha256")}
    failures = scheduler.schedule(preliminary, all_jobs, output, scheduler_receipt, gpus, limit)
    if failures:
        raise RuntimeError("\n".join(failures))
    validate_outputs(output, receipt, runs, complete=False)
    pinned = {local(output / name): dataset_hash(local(output / name)) for name in (FROZEN, PROOF)}
    failures = scheduler.schedule(evaluations, all_jobs, output, scheduler_receipt, gpus, limit)
    if failures:
        raise RuntimeError("\n".join(failures))
    if load_prepared(root)[0] != receipt:
        raise ValueError(f"Preparation changed during depth-1 evaluation in {output}.")
    for path, digest in pinned.items():
        require_digest(path, digest)
    validate_outputs(output, receipt, runs, complete=True)
    write_if_unset(done, completion(output, evaluations))
    print(f"32 depth-1 stage shards and the frozen reference are complete in {output}.", flush=True)


def status(root):
    output = local(root / "depth1")
    if not local(output / PREPARATION).is_file():
        pending = missing_training(root)
        if pending:
            print(f"Waiting for Fisher234 training in {', '.join(map(str, pending))}.")
        else:
            print(f"Depth-1 evaluation in {output} is ready for preparation.")
        return
    receipt, configs = load_prepared(root)
    preliminary, evaluations = planned_jobs(root)
    proof = local(output / PROOF)
    if proof.is_file():
        validate_proof(_read_json(proof), receipt, proof)
    print(f"Preflight depth 1 {'passed' if proof.is_file() else 'pending'}")
    print(f"Frozen depth 1 {'written' if local(output / FROZEN).is_file() else 'pending'}")
    for config in configs.values():
        directory = Path(config.run_dir)
        count = sum(scheduler.stage_complete(directory / f"evaluation-{stage}-depth-{DEPTH}.json", DEPTH)
                    for stage in STAGES)
        print(f"{directory.relative_to(output)} · depth 1 {count}/{len(STAGES)}")
    for job in [*preliminary, *evaluations]:
        if (gpu := scheduler.lease_gpu(job.lease)) is not None:
            print(f"GPU {gpu} · {job.name}")
    if local(output / COMPLETION).is_file():
        if _read_json(output / COMPLETION) != completion(output, evaluations):
            raise ValueError(f"Completed depth-1 outputs differ from {output / COMPLETION}.")
        print(f"All 32 stage shards are recorded in {output / COMPLETION}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare", help="Verify finished checkpoint sets and pin the depth-1 recipes.")
    run = actions.add_parser("run", help="Prepare and run the resumable depth-1 GPU evaluation.")
    run.add_argument("--gpu-limit", type=int, choices=range(1, 5), default=4)
    run.add_argument("--gpus", type=int, nargs="+", choices=sorted(GPUS), default=sorted(GPUS))
    for action in (setup, run, actions.add_parser("status"), actions.add_parser("preflight")):
        action.add_argument("--root", required=True, type=Path, help="Output root of the original Fisher-depth run.")
    args = parser.parse_args()

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    try:
        root = args.root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"Expected a run directory in {root}.")
        if args.action == "status":
            status(root)
        elif args.action == "preflight":
            run_preflight(root)
        else:
            if pending := missing_training(root):
                raise FileNotFoundError(f"Wait for completed Fisher234 training in {', '.join(map(str, pending))}.")
            output = local(root / "depth1")
            output.mkdir(exist_ok=True)
            signal.signal(signal.SIGTERM, stop)
            with scheduler.supervisor(output):
                if args.action == "prepare":
                    ensure_prepared(root)
                    print(f"Prepared four depth-1 checkpoint replays in {output}.", flush=True)
                else:
                    if len(set(args.gpus)) != len(args.gpus):
                        run.error("Choose distinct physical GPU indices.")
                    execute(root, set(args.gpus), args.gpu_limit)
    except KeyboardInterrupt:
        return 130
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

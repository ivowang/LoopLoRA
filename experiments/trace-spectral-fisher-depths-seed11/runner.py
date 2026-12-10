"""Compare hard rank-8 spectral LoopLoRA calibrated at two or three depths on TRACE."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import signal
import subprocess
import sys

import torch

from looplora.backends import MODEL_REVISIONS
from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, saved_settings, write_if_unset
from looplora.run import Config, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes, verified_manifest


BUNDLE = Path(__file__).resolve().parent
ARCHIVE = BUNDLE.parent / "trace-spectral-vllm-seed11"
ARCHIVE_SHA256 = "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282"
PREFLIGHT = BUNDLE / "preflight.py"
PREFLIGHT_HELPERS = tuple(f"{study}/preflight.py" for study in
                          ("trace-spectral-rank32-seed11", "trace-spectral-fisher-routing-seed11"))
RECEIPT = "preparation.json"
FROZEN_REFERENCE = "frozen-reference.json"
DEFAULT_CACHE = Path.home() / ".cache/looplora/hf/hub"
ORDERS = ("order1", "order2")
ARCHIVED_DEPTHS = (2, 4)
DEPTHS = (2, 3, 4)
STAGES = tuple(range(1, 9))
RANK = 8
PROFILES = {"train": "fisher234", "replay": "fisher24"}

archive_runner = import_module(f"experiments.{ARCHIVE.name}.runner")
local = archive_runner.local


def config_paths(output):
    return {(mode, order): output / mode / order / profile / "config.json"
            for mode, profile in PROFILES.items() for order in ORDERS}


def archived_json(index, name):
    return _read_json(require_digest(local(ARCHIVE / name), index["files"][name]))


def archive_inputs():
    if archive_runner.BUNDLE != ARCHIVE:
        raise ValueError("Use the hard spectral archive from this worktree.")
    index = _read_json(require_digest(local(ARCHIVE / "artifacts.json"), ARCHIVE_SHA256))
    if (index["version"] != 1 or index["orders"] != list(ORDERS) or index["seed"] != 11
            or index["depths"] != list(ARCHIVED_DEPTHS)
            or index["model_revision"] != list(MODEL_REVISIONS["ouro"])
            or index["evaluator"] != {"backend": "vllm", "version": "0.18.0"}
            or index["fresh_checkpoints"].keys() != set(ORDERS)):
        raise ValueError("The hard spectral archive has an incompatible TRACE protocol.")
    prepared = archived_json(index, f"reference/{RECEIPT}")
    require_digest(local(ARCHIVE / "runner.py"), prepared["runner_sha256"])
    require_digest(local(ARCHIVE / "preflight.py"), prepared["preflight_sha256"])
    reference = archived_json(index, f"reference/{FROZEN_REFERENCE}")["meta"]
    if reference["evaluator"]["source_sha256"] != index["source_sha256"]:
        raise ValueError("The hard spectral archive and reference have different source fingerprints.")
    return index, prepared, reference


def archived_run(index, order, reference, directory):
    archive_root = f"reference/train/{order}/looplora"
    template, started, training, results = (
        archived_json(index, f"{archive_root}/{name}.json")
        for name in ("config", "started", "training", "results")
    )
    original = Config(**template)
    original.validate()
    tasks = list(TASK_ORDERS["trace"][order])
    if (original.order != order or original.model != "ouro" or original.seed != 11
            or original.stage_limit or original.method != "looplora_spectral"
            or original.spectral_gamma != 1. or original.rank != RANK
            or tuple(original.spectral_fisher_depths) != ARCHIVED_DEPTHS
            or not original.full_task_grid or original.eval_backend != "vllm"
            or original.eval_split != "test" or original.eval_cap or original.panel_cap != 256
            or started["config"] != saved_settings(original)
            or started["evaluation"] != signature_for_evaluation(original, index["manifest_sha256"])
            or started["evaluation"] != reference["evaluation"]
            or started["source_sha256"] != index["source_sha256"]
            or started["git"] != index["source_commit"] or started["order"] != tasks):
        raise ValueError(f"Unexpected archived hard rank-8 training recipe for {order}.")
    if (training["done"] != len(STAGES) or training["meta"] != started
            or results["meta"] != started | {"evaluator": reference["evaluator"]}
            or training["steps"] != results["steps"]
            or list(training["steps"]) != list(map(str, STAGES))
            or any(step["task"] != task or step["calibration"]["tokens_by_depth"].keys() != {"2", "4"}
                   for step, task in zip(training["steps"].values(), tasks, strict=True))):
        raise ValueError(f"Archived hard rank-8 training is incomplete or inconsistent for {order}.")

    entries = index["fresh_checkpoints"][order]
    archived_directory = Path(template["run_dir"])
    directory = (directory or archived_directory).resolve(strict=True)
    if entries.keys() != set(map(str, STAGES)):
        raise ValueError(f"Unexpected hard rank-8 checkpoint inventory for {order}.")
    stages = {}
    for stage in STAGES:
        item = entries[str(stage)]
        filename = f"stage-{stage}.pt"
        path = directory / filename
        if Path(item["path"]) != archived_directory / filename or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Unexpected archived checkpoint file or size in {path}.")
        require_digest(path, item["sha256"])
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (checkpoint.get("done") != stage or "bank" not in checkpoint
                or checkpoint.get("config") != started["config"]
                or checkpoint.get("evaluation") != started["evaluation"]):
            raise ValueError(f"Unexpected archived checkpoint metadata in {path}.")
        stages[str(stage)] = {"file": filename, "sha256": item["sha256"]}
    replay = {"directory": str(directory), "config": started["config"],
              "stages": stages, "evaluation": started["evaluation"]}
    sources = {f"{name}_sha256": index["files"][f"{archive_root}/{name}.json"]
               for name in ("training", "results")}
    return template, training, replay, sources


def verify_source(receipt):
    if source_hash() != receipt["source_sha256"]:
        raise ValueError("Resume from the source used to prepare the Fisher-depth TRACE recipes.")
    require_digest(Path(__file__).resolve(), receipt["runner_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])
    if receipt["preflight_helpers_sha256"].keys() != set(PREFLIGHT_HELPERS):
        raise ValueError("The preparation receipt must identify both reused preflight helpers.")
    for name, digest in receipt["preflight_helpers_sha256"].items():
        require_digest(local(BUNDLE.parent / name), digest)


def preparation(output, manifest, cache_dir, checkpoint_dirs=None):
    fingerprint = source_hash()
    index, archive_prepared, reference = archive_inputs()
    tasks, digest = verified_manifest(manifest, stage_limit=0, development=False)
    data = _read_json(manifest)
    counts = [data["tasks"][task]["splits"]["test"]["count"] for task in tasks]
    if (digest != index["manifest_sha256"]
            or any(data["orders"][order] != list(TASK_ORDERS["trace"][order]) for order in ORDERS)
            or sum(counts) != 7794 or sum(min(256, count) for count in counts) != 1817):
        raise ValueError(f"Expected the complete official seed 11 TRACE manifest in {manifest}.")

    paths = config_paths(output)
    protocol = reference["evaluation"] | {"depths": list(DEPTHS), "primary_depths": list(DEPTHS)}
    evaluator = reference["evaluator"] | {"source_sha256": fingerprint}
    payloads, replay_sources = {}, {}
    for order in ORDERS:
        directory = checkpoint_dirs[order] if checkpoint_dirs else None
        template, training, replay, replay_sources[order] = archived_run(index, order, reference, directory)
        common = dict(manifest=str(manifest), cache_dir=str(cache_dir), depths=list(DEPTHS),
                      primary_depths=list(DEPTHS), frozen_reference=str(output / FROZEN_REFERENCE))
        for mode in PROFILES:
            path = paths[mode, order]
            payload = dict(template, **common, run_dir=str(path.parent))
            if mode == "train":
                payload["spectral_fisher_depths"] = list(DEPTHS)
            config = Config(**payload)
            config.validate()
            if signature_for_evaluation(config, digest) != protocol:
                raise ValueError(f"Unexpected full-depth evaluation protocol for {order}.")
            payloads[path] = payload
            if mode == "replay":
                payloads[path.with_name("replay.json")] = replay
                meta = training["meta"] | {"config": saved_settings(config), "evaluation": protocol,
                                           "replay_of": replay_sources[order]["results_sha256"]}
                payloads[path.with_name("training.json")] = {
                    "meta": meta, "done": len(STAGES), "scores": {}, "steps": training["steps"],
                }

    if _evaluator_identity(Config(**payloads[paths["train", "order1"]])) != evaluator:
        raise ValueError("Use the archived Ouro snapshot and vLLM 0.18.0 evaluator environment.")
    receipt = {"version": 1, "source_sha256": fingerprint, "manifest_sha256": digest,
               "archive_sha256": ARCHIVE_SHA256, "evaluator": evaluator, "replay_sources": replay_sources,
               "templates": {order: index["files"][f"reference/train/{order}/looplora/config.json"]
                             for order in ORDERS},
               "runner_sha256": dataset_hash(Path(__file__).resolve()), "preflight_sha256": dataset_hash(PREFLIGHT),
               "preflight_helpers_sha256": {name: dataset_hash(local(BUNDLE.parent / name))
                                            for name in PREFLIGHT_HELPERS},
               "configs": {}, "files": {}}
    for path, payload in payloads.items():
        section = "configs" if path.name == "config.json" else "files"
        receipt[section][path.relative_to(output).as_posix()] = sha256(config_bytes(payload)).hexdigest()
    verify_source(receipt)
    return receipt, payloads, archive_prepared


def load_prepared(output):
    receipt = _read_json(local(output / RECEIPT))
    paths = config_paths(output)
    names = {path.relative_to(output).as_posix() for path in paths.values()}
    files = {path.with_name(name).relative_to(output).as_posix()
             for (mode, _), path in paths.items() if mode == "replay"
             for name in ("replay.json", "training.json")}
    if (receipt["version"] != 1 or receipt["archive_sha256"] != ARCHIVE_SHA256
            or receipt["configs"].keys() != names or receipt["files"].keys() != files
            or receipt["templates"].keys() != set(ORDERS) or receipt["replay_sources"].keys() != set(ORDERS)):
        raise ValueError(f"Expected the two-order Fisher-depth recipes in {output / RECEIPT}.")
    configs = {}
    for (mode, order), path in paths.items():
        digest = receipt["configs"][path.relative_to(output).as_posix()]
        config = Config(**_read_json(require_digest(local(path), digest)))
        config.validate()
        fisher_depths = DEPTHS if mode == "train" else ARCHIVED_DEPTHS
        if (config.order != order or config.method != "looplora_spectral" or config.rank != RANK
                or tuple(config.spectral_fisher_depths) != fisher_depths or tuple(config.depths) != DEPTHS
                or tuple(config.primary_depths) != DEPTHS or not config.full_task_grid
                or config.run_dir != str(path.parent) or config.frozen_reference != str(output / FROZEN_REFERENCE)):
            raise ValueError(f"Unexpected official recipe in {path}.")
        configs[mode, order] = config
    for name, digest in receipt["files"].items():
        require_digest(local(output / name), digest)
    return receipt, configs


def prepare(output, manifest, cache_dir, checkpoint_dirs=None):
    output.mkdir(parents=True, exist_ok=True)
    with archive_runner.supervisor(output):
        receipt_path = local(output / RECEIPT)
        if not receipt_path.is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
            raise ValueError(f"Use an empty or previously prepared experiment output at {output}.")
        receipt, payloads, _ = preparation(output, manifest, cache_dir, checkpoint_dirs)
        # An interrupted prepare can recreate missing files against the same receipt.
        write_if_unset(receipt_path, receipt)
        for path, payload in payloads.items():
            local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
        load_prepared(output)
    print(f"Prepared two fresh Fisher234 recipes and two Fisher24 replays in {output}.", flush=True)
    print(f"Source SHA-256 {receipt['source_sha256']}", flush=True)


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / FROZEN_REFERENCE
    baseline = str(paths["train", "order1"])
    preflight = (sys.executable, str(PREFLIGHT))
    deferred = (sys.executable, "-m", "looplora.deferred")
    proof = output / "preflight" / "training-proof.json"
    command = preflight + ("train", "--config", baseline, "--output", str(proof))
    training_proof = archive_runner.Work("preflight rank-8 training", command, proof.with_suffix(".log"),
                                         reference, outputs=(proof,))
    frozen, depth_proofs, formal = [], [], []
    for depth in DEPTHS:
        shard = output / f"frozen-depth-{depth}.json"
        command = deferred + ("frozen", "--config", baseline, "--depth", str(depth), "--output", str(shard))
        frozen.append(archive_runner.Work(f"frozen depth {depth}", command, shard.with_suffix(".log"),
                                          outputs=(shard,)))
        path = proof.with_name(f"depth-{depth}.json")
        command = preflight + ("evaluate", "--config", baseline, "--proof", str(proof),
                               "--depth", str(depth), "--output", str(path))
        depth_proofs.append(archive_runner.Work(f"preflight depth {depth}", command, path.with_suffix(".log"),
                                                proof, outputs=(path,)))
    for order in ORDERS:
        path = paths["train", order]
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        formal.append(archive_runner.Work(f"{order} Fisher234 training", command, path.with_name("train.log"),
                                          reference, outputs=(path.with_name("training.json"),)))
    # Pair fresh stages to overlap with training and batch replay stages in fours.
    for depth in reversed(DEPTHS):
        for mode, batch in (("train", 2), ("replay", 4)):
            for first in range(1, len(STAGES) + 1, batch):
                for order in ORDERS:
                    root = paths[mode, order].parent
                    formal.append(archive_runner.evaluation_job(
                        deferred, root, f"{order} {PROFILES[mode]}", depth, first, first + batch - 1, reference,
                        fresh=mode == "train"))
    return frozen, training_proof, depth_proofs, formal


def read_proof(path, receipt, **identity):
    if not local(path).is_file():
        return None
    expected = dict(identity, status="passed", source_sha256=receipt["source_sha256"],
                    manifest_sha256=receipt["manifest_sha256"])
    proof = _read_json(path)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a passing preflight for the prepared recipe in {path}.")
    return proof


def checked_training_proof(job, receipt):
    path = job.outputs[0]
    proof = read_proof(path, receipt, rank=RANK,
                       formal_config_sha256=receipt["configs"]["train/order1/fisher234/config.json"])
    if proof is None:
        return None
    hashes = proof.get("stage_checkpoint_sha256")
    if not isinstance(hashes, dict) or hashes.keys() != {"1", "2", "3"}:
        raise ValueError(f"Expected all three canary checkpoint hashes in {path}.")
    for stage, digest in hashes.items():
        require_digest(local(path.parent / "run" / f"stage-{stage}.pt"), digest)
    return dataset_hash(path)


def check_depth_proof(job, receipt, depth, training_digest):
    path = job.outputs[0]
    if not local(path).is_file():
        return False
    if training_digest is None:
        raise ValueError(f"The rank-8 training proof is missing for {path}.")
    return read_proof(path, receipt, depth=depth, rank=RANK, training_proof_sha256=training_digest,
                      formal_config_sha256=receipt["configs"]["train/order1/fisher234/config.json"],
                      rank_capacity_per_projection=16, transformers_reference_sdpa_kernel="MATH") is not None


def merge_frozen(output, config, receipt):
    run = _Run(config)
    if run.evaluator != receipt["evaluator"]:
        raise ValueError("The frozen reference requires the locked vLLM evaluator environment.")
    meta = {"evaluation": run.protocol, "evaluator": run.evaluator}
    scores = {}
    for depth in DEPTHS:
        path = local(output / f"frozen-depth-{depth}.json")
        shard = _read_json(path)
        key = str(depth)
        if shard["meta"] != meta or shard["scores"].keys() != {"0"} or shard["scores"]["0"].keys() != {key}:
            raise ValueError(f"Incompatible vLLM frozen reference shard in {path}.")
        entries = shard["scores"]["0"][key]
        run.validate_scores(entries, 0, depth, path, complete=True)
        scores[key] = entries
    reference = local(output / FROZEN_REFERENCE)
    write_if_unset(reference, {"meta": meta, "scores": {"0": scores}})
    return dataset_hash(reference)


def validate_formal_state(config, receipt, *, fresh):
    root = Path(config.run_dir)
    training = local(root / "training.json")
    results = local(root / "results.json")
    if results.is_file() and not training.is_file():
        raise ValueError(f"Finalized results have no training state in {root}.")
    if fresh:
        archive_runner.validate_fresh_training(config, receipt)
        if training.is_file() and (_read_json(training)["done"] != len(STAGES)
                                   or not all((root / f"stage-{stage}.pt").is_file() for stage in STAGES)):
            raise ValueError(f"Completed training has an incomplete stage inventory in {root}.")
    existing = {stage: [depth for depth in DEPTHS
                        if local(root / f"evaluation-{stage}-depth-{depth}.json").is_file()]
                for stage in STAGES}
    if any(existing.values()):
        if fresh and not (root / "started.json").is_file():
            raise ValueError(f"Evaluations have no fresh training provenance in {root}.")
        run = _Run(config)
        for stage, depths in existing.items():
            if depths:
                digest = run.checkpoint_hash(stage)
                for depth in depths:
                    run.read_shard(stage, depth, run.shard_metadata(stage, depth, digest), complete=False)


def execute(output, gpus, limit):
    if limit not in range(1, 5):
        raise ValueError("Use a GPU limit between 1 and 4.")
    receipt, configs = load_prepared(output)
    verify_source(receipt)
    baseline = configs["train", "order1"]
    checkpoint_dirs = {
        order: Path(_read_json(Path(configs["replay", order].run_dir) / "replay.json")["directory"])
        for order in ORDERS
    }
    expected, _, archive_prepared = preparation(output, Path(baseline.manifest), Path(baseline.cache_dir),
                                                 checkpoint_dirs)
    if receipt != expected:
        raise ValueError(f"The verified official inputs or recipes differ from {output / RECEIPT}.")
    for order in ORDERS:
        archive_runner.validate_fresh_training(configs["train", order], receipt)

    frozen, training_proof, depth_proofs, formal = planned_jobs(output)
    all_jobs = [*frozen, training_proof, *depth_proofs, *formal]
    proof_digest = checked_training_proof(training_proof, receipt)
    for depth, job in zip(DEPTHS, depth_proofs, strict=True):
        check_depth_proof(job, receipt, depth, proof_digest)
    for job in all_jobs:
        local(job.log).parent.mkdir(parents=True, exist_ok=True)
    local(training_proof.outputs[0].parent / "run")
    if gpus is not None and (missing := gpus - archive_runner.gpu_inventory().keys()):
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")

    # The shared scheduler verifies its own archived scripts and each config/receipt file before launch.
    scheduler_receipt = dict(receipt, runner_sha256=archive_prepared["runner_sha256"],
                             preflight_sha256=archive_prepared["preflight_sha256"])

    def schedule(jobs):
        verify_source(receipt)
        failures = archive_runner.schedule(jobs, all_jobs, output, scheduler_receipt, gpus, limit)
        verify_source(receipt)
        return failures

    if failures := schedule(frozen):
        raise RuntimeError("\n".join(failures))
    reference_digest = merge_frozen(output, baseline, receipt)
    if failures := schedule([training_proof]):
        raise RuntimeError("\n".join(failures))
    if checked_training_proof(training_proof, receipt) is None:
        raise RuntimeError("The rank-8 training preflight must pass before the depth preflights.")
    if failures := schedule(depth_proofs):
        raise RuntimeError("\n".join(failures))

    if load_prepared(output)[0] != receipt:
        raise ValueError(f"Preparation changed during preflight in {output}.")
    require_digest(Path(baseline.manifest), receipt["manifest_sha256"])
    require_digest(local(output / FROZEN_REFERENCE), reference_digest)
    proof_digest = checked_training_proof(training_proof, receipt)
    if proof_digest is None or not all(check_depth_proof(job, receipt, depth, proof_digest)
                                       for depth, job in zip(DEPTHS, depth_proofs, strict=True)):
        raise RuntimeError("The training and all three depth preflights must pass before formal TRACE work.")
    for (mode, _), config in configs.items():
        validate_formal_state(config, receipt, fresh=mode == "train")

    failures = schedule(formal)
    require_digest(local(output / FROZEN_REFERENCE), reference_digest)
    for config in configs.values():
        root = Path(config.run_dir)
        try:
            if not local(root / "training.json").is_file() or not all(
                archive_runner.stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                for stage in STAGES for depth in DEPTHS
            ):
                failures.append(f"Training or evaluation outputs are incomplete in {root}.")
                continue
            local(root / "results.json")
            finalize(config)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            failures.append(f"Could not finalize {root}. {error}")
    if failures:
        raise RuntimeError("\n".join(failures))


def status(output):
    receipt, configs = load_prepared(output)
    verify_source(receipt)
    frozen, training_proof, depth_proofs, formal = planned_jobs(output)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    merged = "merged" if local(output / FROZEN_REFERENCE).is_file() else "pending"
    print(f"Frozen reference {sum(job.complete() for job in frozen)}/{len(DEPTHS)} depth shards · {merged}")
    proof_digest = checked_training_proof(training_proof, receipt)
    print(f"Preflight rank-8 training {'passed' if proof_digest else 'pending'}")
    for depth, job in zip(DEPTHS, depth_proofs, strict=True):
        passed = check_depth_proof(job, receipt, depth, proof_digest)
        print(f"Preflight depth {depth} {'passed' if passed else 'pending'}")
    for (mode, order), config in configs.items():
        root = Path(config.run_dir)
        stages = (len(STAGES) if mode == "replay"
                  else sum(local(root / f"stage-{stage}.pt").is_file() for stage in STAGES))
        counts = [sum(archive_runner.stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                      for stage in STAGES) for depth in DEPTHS]
        evaluations = " · ".join(f"depth {depth} {count}/{len(STAGES)}"
                                 for depth, count in zip(DEPTHS, counts, strict=True))
        result = " · finalized" if local(root / "results.json").is_file() else ""
        print(f"{mode}/{order}/{PROFILES[mode]} · checkpoints {stages}/{len(STAGES)} · {evaluations}{result}")
    for job in [*frozen, training_proof, *depth_proofs, *formal]:
        if (gpu := archive_runner.lease_gpu(job.lease)) is not None:
            print(f"GPU {gpu} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare")
    setup.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    setup.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    setup.add_argument("--checkpoint-root", type=Path,
                       help="Host directory containing the archived train/order*/looplora stages.")
    run = actions.add_parser("run")
    run.add_argument("--gpu-limit", type=int, choices=range(1, 5), default=4)
    run.add_argument("--gpus", type=int, nargs="+", metavar="INDEX", help="Eligible physical GPU indices.")
    for action in (setup, run, actions.add_parser("status")):
        action.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    try:
        if args.action == "prepare":
            checkpoint_dirs = None if args.checkpoint_root is None else {
                order: args.checkpoint_root / "train" / order / "looplora" for order in ORDERS
            }
            prepare(output, args.manifest.resolve(strict=True), args.cache_dir.resolve(strict=True), checkpoint_dirs)
        elif args.action == "status":
            status(output)
        else:
            gpus = None if args.gpus is None else set(args.gpus)
            if gpus is not None and (min(gpus) < 0 or len(gpus) != len(args.gpus)):
                run.error("Choose distinct nonnegative GPU indices.")
            signal.signal(signal.SIGTERM, stop)
            with archive_runner.supervisor(output):
                execute(output, gpus, args.gpu_limit)
    except KeyboardInterrupt:
        return 130
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

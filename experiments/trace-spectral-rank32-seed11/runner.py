"""Train hard spectral LoopLoRA at rank 32 on both official TRACE orders."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copyfile
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes, verified_manifest


BUNDLE = Path(__file__).resolve().parent
ARCHIVE = BUNDLE.parent / "trace-spectral-vllm-seed11"
FROZEN_ARCHIVE = BUNDLE.parent / "trace-spectral-fisher-routing-seed11"
ARCHIVE_SHA256 = "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282"
FROZEN_ARCHIVE_SHA256 = "bbb1f26c828c739288ace2fc4d07685fa0b573ffbf67a005d71bfea5511ea995"
PREFLIGHT = BUNDLE / "preflight.py"
RECEIPT = "preparation.json"
FROZEN_REFERENCE = "frozen-reference.json"
DEFAULT_CACHE = Path.home() / ".cache/looplora/hf/hub"
ORDERS = ("order1", "order2")
DEPTHS = (2, 4)
STAGES = range(1, 9)
RANK = 32

fisher_runner = import_module(f"experiments.{FROZEN_ARCHIVE.name}.runner")
archive_runner = fisher_runner.archive_runner
local = archive_runner.local


def config_paths(output):
    return {order: output / "train" / order / "rank32" / "config.json" for order in ORDERS}


def archive_inputs():
    if (fisher_runner.BUNDLE != FROZEN_ARCHIVE or fisher_runner.ARCHIVE_SHA256 != ARCHIVE_SHA256
            or archive_runner.BUNDLE != ARCHIVE):
        raise ValueError("Use the hard and Fisher routing archives from this worktree.")
    frozen_index = _read_json(require_digest(local(FROZEN_ARCHIVE / "artifacts.json"), FROZEN_ARCHIVE_SHA256))
    if (frozen_index["version"] != 1 or frozen_index["seed"] != 11
            or frozen_index["hard_fisher_archive_sha256"] != ARCHIVE_SHA256):
        raise ValueError("The frozen reference archive has a different TRACE protocol.")
    files = frozen_index["files"]
    reference = require_digest(local(FROZEN_ARCHIVE / "reference" / FROZEN_REFERENCE),
                               files[f"reference/{FROZEN_REFERENCE}"])
    prepared = _read_json(require_digest(local(FROZEN_ARCHIVE / "reference" / RECEIPT),
                                         files[f"reference/{RECEIPT}"]))
    require_digest(local(FROZEN_ARCHIVE / "runner.py"), prepared["runner_sha256"])
    hard_index, hard_prepared, templates, _ = fisher_runner.archive_inputs()
    return hard_index, hard_prepared, templates, frozen_index, reference


def verify_source(receipt):
    if source_hash() != receipt["source_sha256"]:
        raise ValueError("Resume from the source used to prepare the rank-32 TRACE recipes.")
    require_digest(Path(__file__).resolve(), receipt["runner_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])


def preparation(output, manifest, cache_dir):
    fingerprint = source_hash()
    index, hard_prepared, templates, frozen_index, reference = archive_inputs()
    _, digest = verified_manifest(manifest, stage_limit=0, development=False)
    data = _read_json(manifest)
    if (digest != index["manifest_sha256"] or digest != frozen_index["manifest_sha256"]
            or any(data["orders"][order] != list(TASK_ORDERS["trace"][order]) for order in ORDERS)):
        raise ValueError(f"Expected the official seed 11 TRACE manifest in {manifest}.")

    reference_meta = _read_json(reference)["meta"]
    configs, payloads = {}, {}
    for order, path in config_paths(output).items():
        template = templates[order]
        payload = dict(template, rank=RANK, manifest=str(manifest), cache_dir=str(cache_dir),
                       run_dir=str(path.parent), frozen_reference=str(output / FROZEN_REFERENCE))
        config = Config(**payload)
        config.validate()
        if (template["rank"] != 8 or config.order != order or config.method != "looplora_spectral"
                or config.spectral_gamma != 1. or config.seed != 11 or config.stage_limit
                or config.eval_backend != "vllm" or not config.full_task_grid
                or signature_for_evaluation(config, digest) != reference_meta["evaluation"]):
            raise ValueError(f"The archived hard rank-8 recipe or frozen evaluation protocol differs for {order}.")
        configs[order] = config
        payloads[path] = payload

    if (fingerprint != frozen_index["source_sha256"]
            or _evaluator_identity(configs["order1"]) != reference_meta["evaluator"]):
        raise ValueError("The archived frozen reference requires the original source, Ouro snapshot and vLLM environment.")

    receipt = {
        "version": 1,
        "source_sha256": fingerprint,
        "manifest_sha256": digest,
        "archive_sha256": ARCHIVE_SHA256,
        "frozen_archive_sha256": FROZEN_ARCHIVE_SHA256,
        "frozen_reference_sha256": frozen_index["files"][f"reference/{FROZEN_REFERENCE}"],
        "templates": {order: index["files"][f"reference/train/{order}/looplora/config.json"] for order in ORDERS},
        "configs": {path.relative_to(output).as_posix(): sha256(config_bytes(payload)).hexdigest()
                    for path, payload in payloads.items()},
        "runner_sha256": dataset_hash(Path(__file__).resolve()),
        "preflight_sha256": dataset_hash(PREFLIGHT),
    }
    verify_source(receipt)
    return receipt, payloads, hard_prepared, reference


def load_prepared(output):
    receipt = _read_json(local(output / RECEIPT))
    paths = config_paths(output)
    if (receipt["version"] != 1 or receipt["archive_sha256"] != ARCHIVE_SHA256
            or receipt["frozen_archive_sha256"] != FROZEN_ARCHIVE_SHA256 or receipt["templates"].keys() != set(ORDERS)
            or receipt["configs"].keys() != {path.relative_to(output).as_posix() for path in paths.values()}):
        raise ValueError(f"Expected the two prepared rank-32 TRACE recipes in {output / RECEIPT}.")
    reference = require_digest(local(output / FROZEN_REFERENCE), receipt["frozen_reference_sha256"])
    configs = {}
    for order, path in paths.items():
        digest = receipt["configs"][path.relative_to(output).as_posix()]
        config = Config(**_read_json(require_digest(local(path), digest)))
        config.validate()
        if (config.order != order or config.method != "looplora_spectral" or config.rank != RANK
                or config.run_dir != str(path.parent) or config.frozen_reference != str(reference)):
            raise ValueError(f"Unexpected rank-32 TRACE recipe in {path}.")
        configs[order] = config
    return receipt, configs


def prepare(output, manifest, cache_dir):
    output.mkdir(parents=True, exist_ok=True)
    with archive_runner.supervisor(output):
        receipt_path = local(output / RECEIPT)
        if not receipt_path.is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
            raise ValueError(f"Use an empty or previously prepared experiment output at {output}.")
        receipt, payloads, _, source_reference = preparation(output, manifest, cache_dir)
        # A repeated prepare can recreate any files missing after an interrupted write.
        write_if_unset(receipt_path, receipt)
        for path, payload in payloads.items():
            local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
        reference = local(output / FROZEN_REFERENCE)
        if not reference.is_file():
            with TemporaryDirectory(dir=output) as temporary:
                copied = Path(temporary) / FROZEN_REFERENCE
                copyfile(source_reference, copied)
                require_digest(copied, receipt["frozen_reference_sha256"]).replace(reference)
        load_prepared(output)
    print(f"Prepared fresh rank-32 TRACE recipes for both orders in {output}.", flush=True)
    print(f"Source SHA-256 {receipt['source_sha256']}", flush=True)


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / FROZEN_REFERENCE
    preflight = (sys.executable, str(PREFLIGHT))
    formal_config = str(paths["order1"])
    proof = output / "preflight" / "training-proof.json"
    command = preflight + ("train", "--config", formal_config, "--output", str(proof))
    training_proof = archive_runner.Work("preflight rank-32 training", command, proof.with_suffix(".log"),
                                         reference, outputs=(proof,))
    depth_proofs = []
    for depth in DEPTHS:
        path = proof.with_name(f"depth-{depth}.json")
        command = preflight + ("evaluate", "--config", formal_config, "--proof", str(proof),
                               "--depth", str(depth), "--output", str(path))
        depth_proofs.append(archive_runner.Work(f"preflight depth {depth}", command, path.with_suffix(".log"),
                                               proof, outputs=(path,)))

    official = []
    for order, path in paths.items():
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        official.append(archive_runner.Work(f"{order} rank-32 training", command, path.with_name("train.log"),
                                            reference, outputs=(path.with_name("training.json"),)))
    deferred = (sys.executable, "-m", "looplora.deferred")
    # Release pairs of checkpoints to evaluators while each order continues training.
    for depth in reversed(DEPTHS):
        for first in range(1, len(STAGES) + 1, 2):
            for order, path in paths.items():
                official.append(archive_runner.evaluation_job(deferred, path.parent, f"{order} rank-32",
                                                              depth, first, first + 1, reference, fresh=True))
    return training_proof, depth_proofs, official


def read_proof(path, receipt, **identity):
    if not local(path).is_file():
        return None
    expected = dict(identity, status="passed", source_sha256=receipt["source_sha256"],
                    manifest_sha256=receipt["manifest_sha256"])
    proof = _read_json(path)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a passing rank-32 preflight for the prepared recipe in {path}.")
    return proof


def checked_training_proof(job, receipt, config_digest):
    path = job.outputs[0]
    proof = read_proof(path, receipt, rank=RANK, formal_config_sha256=config_digest)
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
        raise ValueError(f"The rank-32 training proof is missing for {path}.")
    return read_proof(path, receipt, depth=depth, training_proof_sha256=training_digest,
                      rank_capacity_per_projection=64, transformers_reference_sdpa_kernel="MATH") is not None


def validate_formal_state(config, receipt):
    archive_runner.validate_fresh_training(config, receipt)
    root = Path(config.run_dir)
    training = local(root / "training.json")
    if local(root / "results.json").is_file() and not training.is_file():
        raise ValueError(f"Finalized results have no training state in {root}.")
    if training.is_file() and (_read_json(training)["done"] != len(STAGES)
                               or not all((root / f"stage-{stage}.pt").is_file() for stage in STAGES)):
        raise ValueError(f"Completed training has an incomplete stage inventory in {root}.")
    existing = {stage: [depth for depth in DEPTHS
                        if local(root / f"evaluation-{stage}-depth-{depth}.json").is_file()]
                for stage in STAGES}
    if any(existing.values()):
        if not (root / "started.json").is_file():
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
    baseline = configs["order1"]
    expected, _, hard_prepared, _ = preparation(output, Path(baseline.manifest), Path(baseline.cache_dir))
    if receipt != expected:
        raise ValueError(f"The verified official inputs or recipes differ from {output / RECEIPT}.")
    for config in configs.values():
        archive_runner.validate_fresh_training(config, receipt)

    training_proof, depth_proofs, official = planned_jobs(output)
    all_jobs = [training_proof, *depth_proofs, *official]
    config_digest = receipt["configs"][config_paths(output)["order1"].relative_to(output).as_posix()]
    training_digest = checked_training_proof(training_proof, receipt, config_digest)
    for depth, job in zip(DEPTHS, depth_proofs, strict=True):
        check_depth_proof(job, receipt, depth, training_digest)
    for job in all_jobs:
        local(job.log).parent.mkdir(parents=True, exist_ok=True)
    local(training_proof.outputs[0].parent / "run")
    if gpus is not None and (missing := gpus - archive_runner.gpu_inventory().keys()):
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")

    # The shared scheduler checks its own archived scripts and each config before launch.
    scheduler_receipt = dict(receipt, runner_sha256=hard_prepared["runner_sha256"],
                             preflight_sha256=hard_prepared["preflight_sha256"], files={})

    def schedule(jobs):
        verify_source(receipt)
        failures = archive_runner.schedule(jobs, all_jobs, output, scheduler_receipt, gpus, limit)
        verify_source(receipt)
        return failures

    if failures := schedule([training_proof]):
        raise RuntimeError("\n".join(failures))
    if checked_training_proof(training_proof, receipt, config_digest) is None:
        raise RuntimeError("The rank-32 training preflight must pass before either vLLM preflight.")
    if failures := schedule(depth_proofs):
        raise RuntimeError("\n".join(failures))

    # Reread the locked inputs and proofs after the canaries, before offering any formal GPU jobs.
    if load_prepared(output)[0] != receipt:
        raise ValueError(f"Preparation changed during preflight in {output}.")
    require_digest(Path(baseline.manifest), receipt["manifest_sha256"])
    training_digest = checked_training_proof(training_proof, receipt, config_digest)
    if training_digest is None or not all(check_depth_proof(job, receipt, depth, training_digest)
                                          for depth, job in zip(DEPTHS, depth_proofs, strict=True)):
        raise RuntimeError("The training and both depth preflights must pass before formal TRACE work.")
    for config in configs.values():
        validate_formal_state(config, receipt)

    failures = schedule(official)
    require_digest(local(output / FROZEN_REFERENCE), receipt["frozen_reference_sha256"])
    for config in configs.values():
        root = Path(config.run_dir)
        try:
            if not (root / "training.json").is_file() or not all(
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
    training_proof, depth_proofs, official = planned_jobs(output)
    config_digest = receipt["configs"][config_paths(output)["order1"].relative_to(output).as_posix()]
    training_digest = checked_training_proof(training_proof, receipt, config_digest)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    print(f"Frozen reference SHA-256 {receipt['frozen_reference_sha256']}")
    print(f"Preflight rank-32 training {'passed' if training_digest else 'pending'}")
    for depth, job in zip(DEPTHS, depth_proofs, strict=True):
        passed = check_depth_proof(job, receipt, depth, training_digest)
        print(f"Preflight depth {depth} {'passed' if passed else 'pending'}")
    for order, config in configs.items():
        root = Path(config.run_dir)
        stages = sum(local(root / f"stage-{stage}.pt").is_file() for stage in STAGES)
        counts = [sum(archive_runner.stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                      for stage in STAGES) for depth in DEPTHS]
        result = " · finalized" if local(root / "results.json").is_file() else ""
        print(f"train/{order}/rank32 · checkpoints {stages}/8 · depth 2 {counts[0]}/8 · depth 4 {counts[1]}/8{result}")
    for job in [training_proof, *depth_proofs, *official]:
        if (gpu := archive_runner.lease_gpu(job.lease)) is not None:
            print(f"GPU {gpu} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare")
    setup.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    setup.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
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
            prepare(output, args.manifest.resolve(strict=True), args.cache_dir.resolve(strict=True))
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
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

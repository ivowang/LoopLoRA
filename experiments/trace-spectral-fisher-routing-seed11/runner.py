"""Train two Fisher-protected spectral depth profiles on the official TRACE orders."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import signal
import subprocess
import sys

from looplora.backends import MODEL_REVISIONS
from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes, verified_manifest


BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[1]
ARCHIVE = BUNDLE.parent / "trace-spectral-vllm-seed11"
ARCHIVE_SHA256 = "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282"
PREFLIGHT = BUNDLE / "preflight.py"
RECEIPT = "preparation.json"
DEFAULT_CACHE = Path.home() / ".cache/looplora/hf/hub"
ORDERS = ("order1", "order2")
PROFILES = {"learned": "looplora_spectral_learned", "gain": "looplora_spectral_gain"}
DEPTHS = (2, 4)
STAGES = range(1, 9)

archive_runner = import_module(f"experiments.{ARCHIVE.name}.runner")


def config_paths(output):
    return {(order, profile): output / "train" / order / profile / "config.json"
            for order in ORDERS for profile in PROFILES}


def archive_inputs():
    if archive_runner.BUNDLE != ARCHIVE:
        raise ValueError("Use the hard Fisher archive from this worktree.")
    index = _read_json(require_digest(ARCHIVE / "artifacts.json", ARCHIVE_SHA256))
    if (index["version"] != 1 or index["orders"] != list(ORDERS) or index["seed"] != 11
            or index["depths"] != list(DEPTHS) or index["model_revision"] != list(MODEL_REVISIONS["ouro"])
            or index["evaluator"] != {"backend": "vllm", "version": "0.18.0"}):
        raise ValueError("The hard Fisher archive has an incompatible TRACE protocol.")
    for name, digest in index["files"].items():
        require_digest(archive_runner.local(ARCHIVE / name), digest)
    for name, digest in index["matrix_documents"].items():
        require_digest(archive_runner.local(REPO / name), digest)
    reference = ARCHIVE / "reference"
    prepared = _read_json(reference / RECEIPT)
    require_digest(ARCHIVE / "runner.py", prepared["runner_sha256"])
    require_digest(ARCHIVE / "preflight.py", prepared["preflight_sha256"])
    templates = {order: _read_json(reference / "train" / order / "looplora" / "config.json")
                 for order in ORDERS}
    return index, prepared, templates, _read_json(reference / "frozen-reference.json")


def verify_source(receipt):
    if source_hash() != receipt["source_sha256"]:
        raise ValueError("Resume from the source used to prepare the TRACE recipes.")
    require_digest(Path(__file__).resolve(), receipt["runner_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])


def preparation(output, manifest, cache_dir):
    fingerprint = source_hash()
    index, archive_prepared, templates, hard_reference = archive_inputs()
    _, digest = verified_manifest(manifest, stage_limit=0, development=True)
    data = _read_json(manifest)
    if (digest != index["manifest_sha256"] or any(data["orders"][order] != list(TASK_ORDERS["trace"][order])
                                                 for order in ORDERS)):
        raise ValueError(f"Expected the official seed 11 TRACE manifest in {manifest}.")

    paths = config_paths(output)
    payloads = {}
    protocol = hard_reference["meta"]["evaluation"]
    for (order, profile), path in paths.items():
        payload = dict(templates[order], manifest=str(manifest), cache_dir=str(cache_dir),
                       run_dir=str(path.parent), frozen_reference=str(output / "frozen-reference.json"),
                       method=PROFILES[profile], spectral_ramp=0., spectral_sigma_lr_scale=2.5,
                       spectral_route_lr=.01)
        config = Config(**payload)
        config.validate()
        if signature_for_evaluation(config, digest) != protocol:
            raise ValueError(f"The inherited evaluation protocol differs for {order} {profile}.")
        payloads[path] = payload

    evaluator = dict(hard_reference["meta"]["evaluator"], source_sha256=fingerprint)
    if _evaluator_identity(Config(**payloads[paths["order1", "learned"]])) != evaluator:
        raise ValueError("Use the archived Ouro snapshot and vLLM 0.18.0 evaluator environment.")

    receipt = {"version": 1, "source_sha256": fingerprint, "manifest_sha256": digest,
               "archive_sha256": ARCHIVE_SHA256,
               "templates": {order: index["files"][f"reference/train/{order}/looplora/config.json"]
                             for order in ORDERS},
               "runner_sha256": dataset_hash(Path(__file__).resolve()), "preflight_sha256": dataset_hash(PREFLIGHT),
               "configs": {path.relative_to(output).as_posix(): sha256(config_bytes(payload)).hexdigest()
                           for path, payload in payloads.items()}}
    verify_source(receipt)
    return receipt, payloads, archive_prepared


def load_prepared(output):
    receipt = _read_json(archive_runner.local(output / RECEIPT))
    paths = config_paths(output)
    if (receipt["version"] != 1 or receipt["archive_sha256"] != ARCHIVE_SHA256
            or receipt["templates"].keys() != set(ORDERS)
            or receipt["configs"].keys() != {path.relative_to(output).as_posix() for path in paths.values()}):
        raise ValueError(f"Expected the four official TRACE recipes in {output / RECEIPT}.")
    configs = {}
    for (order, profile), path in paths.items():
        digest = receipt["configs"][path.relative_to(output).as_posix()]
        config = Config(**_read_json(require_digest(archive_runner.local(path), digest)))
        config.validate()
        if (config.order != order or config.method != PROFILES[profile] or config.run_dir != str(path.parent)
                or config.frozen_reference != str(output / "frozen-reference.json")):
            raise ValueError(f"Unexpected TRACE recipe in {path}.")
        configs[order, profile] = config
    return receipt, configs


def prepare(output, manifest, cache_dir):
    output.mkdir(parents=True, exist_ok=True)
    with archive_runner.supervisor(output):
        receipt_path = archive_runner.local(output / RECEIPT)
        if not receipt_path.is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
            raise ValueError(f"Use an empty or previously prepared experiment output at {output}.")
        receipt, payloads, _ = preparation(output, manifest, cache_dir)
        # The receipt lets an interrupted prepare regenerate the same missing recipes.
        write_if_unset(receipt_path, receipt)
        for path, payload in payloads.items():
            archive_runner.local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
        load_prepared(output)
    print(f"Prepared {len(payloads)} fresh TRACE training recipes in {output}.", flush=True)
    print(f"Source SHA-256 {receipt['source_sha256']}", flush=True)


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / "frozen-reference.json"
    learned = str(paths["order1", "learned"])
    proof_root = output / "preflight"
    learned_proof = proof_root / "learned" / "training-proof.json"
    deferred = (sys.executable, "-m", "looplora.deferred")
    preflight = (sys.executable, str(PREFLIGHT))
    frozen, training_proofs, depth_proofs, official = [], [], [], []
    for depth in DEPTHS:
        shard = output / f"frozen-depth-{depth}.json"
        command = deferred + ("frozen", "--config", learned, "--depth", str(depth), "--output", str(shard))
        frozen.append(archive_runner.Work(f"frozen depth {depth}", command, shard.with_suffix(".log"),
                                          outputs=(shard,)))
        path = proof_root / f"depth-{depth}.json"
        command = preflight + ("evaluate", "--config", learned, "--proof", str(learned_proof),
                               "--depth", str(depth), "--output", str(path))
        depth_proofs.append(archive_runner.Work(f"preflight depth {depth}", command, path.with_suffix(".log"),
                                                learned_proof, outputs=(path,)))
    for profile in PROFILES:
        proof = proof_root / profile / "training-proof.json"
        command = preflight + ("train", "--config", str(paths["order1", profile]), "--output", str(proof))
        training_proofs.append(archive_runner.Work(f"preflight {profile} training", command,
                                                   proof.with_suffix(".log"), reference, outputs=(proof,)))
    for (order, profile), path in paths.items():
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        official.append(archive_runner.Work(f"{order} {profile} training", command, path.with_name("train.log"),
                                             reference, outputs=(path.with_name("training.json"),)))
    # Pairs amortize vLLM startup while allowing completed stages to run alongside training.
    for depth in reversed(DEPTHS):
        for first in range(1, len(STAGES) + 1, 2):
            for (order, profile), path in paths.items():
                official.append(archive_runner.evaluation_job(deferred, path.parent, f"{order} {profile}", depth,
                                                               first, first + 1, reference, fresh=True))
    return frozen, training_proofs, depth_proofs, official


def check_proof(path, receipt, **identity):
    if not archive_runner.local(path).is_file():
        return False
    expected = dict(identity, status="passed", source_sha256=receipt["source_sha256"],
                    manifest_sha256=receipt["manifest_sha256"])
    proof = _read_json(path)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a passing preflight for the prepared recipe in {path}.")
    return True


def check_training_proof(job, receipt, profile):
    config_digest = receipt["configs"][f"train/order1/{profile}/config.json"]
    return check_proof(job.outputs[0], receipt, profile=profile, formal_config_sha256=config_digest)


def check_depth_proof(job, receipt, depth):
    path = archive_runner.local(job.outputs[0])
    if not path.is_file():
        return False
    training_digest = dataset_hash(archive_runner.local(job.ready))
    return check_proof(path, receipt, depth=depth, training_proof_sha256=training_digest,
                       rank_capacity_per_projection=64)


def execute(output, gpus, limit):
    receipt, configs = load_prepared(output)
    verify_source(receipt)
    baseline = configs["order1", "learned"]
    expected, _, archive_prepared = preparation(output, Path(baseline.manifest), Path(baseline.cache_dir))
    if receipt != expected:
        raise ValueError(f"The verified official inputs or recipes differ from {output / RECEIPT}.")
    for config in configs.values():
        archive_runner.validate_fresh_training(config, receipt)

    frozen, training_proofs, depth_proofs, official = planned_jobs(output)
    all_jobs = frozen + training_proofs + depth_proofs + official
    for job in all_jobs:
        archive_runner.local(job.log).parent.mkdir(parents=True, exist_ok=True)
    if gpus is not None and (missing := gpus - archive_runner.gpu_inventory().keys()):
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")

    # The shared scheduler verifies its scripts and each runnable config immediately before launching it.
    scheduler_receipt = dict(receipt, runner_sha256=archive_prepared["runner_sha256"],
                             preflight_sha256=archive_prepared["preflight_sha256"], files={})

    def schedule(jobs):
        verify_source(receipt)
        failures = archive_runner.schedule(jobs, all_jobs, output, scheduler_receipt, gpus, limit)
        verify_source(receipt)
        return failures

    if failures := schedule(frozen):
        raise RuntimeError("\n".join(failures))
    archive_runner.merge_frozen(output, baseline)
    if failures := schedule(training_proofs):
        raise RuntimeError("\n".join(failures))
    if not all(check_training_proof(job, receipt, profile)
               for profile, job in zip(PROFILES, training_proofs, strict=True)):
        raise RuntimeError("Both training preflights must pass before the vLLM preflights.")
    if failures := schedule(depth_proofs):
        raise RuntimeError("\n".join(failures))
    if not all(check_depth_proof(job, receipt, depth)
               for depth, job in zip(DEPTHS, depth_proofs, strict=True)):
        raise RuntimeError("Both depth preflights must pass before formal training and evaluation.")

    failures = schedule(official)
    for config in configs.values():
        root = Path(config.run_dir)
        try:
            if not (root / "training.json").is_file() or not all(
                archive_runner.stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                for stage in STAGES for depth in DEPTHS
            ):
                failures.append(f"Training or evaluation outputs are incomplete in {root}.")
                continue
            archive_runner.local(root / "results.json")
            finalize(config)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            failures.append(f"Could not finalize {root}. {error}")
    if failures:
        raise RuntimeError("\n".join(failures))


def status(output):
    receipt, configs = load_prepared(output)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    frozen, training_proofs, depth_proofs, official = planned_jobs(output)
    shards = sum(job.complete() for job in frozen)
    merged = (output / "frozen-reference.json").is_file()
    print(f"Frozen reference {shards}/{len(DEPTHS)} depth shards · {'merged' if merged else 'pending'}")
    for profile, job in zip(PROFILES, training_proofs, strict=True):
        passed = check_training_proof(job, receipt, profile)
        print(f"Preflight {profile} training {'passed' if passed else 'pending'}")
    for depth, job in zip(DEPTHS, depth_proofs, strict=True):
        passed = check_depth_proof(job, receipt, depth)
        print(f"Preflight depth {depth} {'passed' if passed else 'pending'}")
    for (order, profile), config in configs.items():
        root = Path(config.run_dir)
        stages = sum((root / f"stage-{stage}.pt").is_file() for stage in STAGES)
        counts = [sum(archive_runner.stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                      for stage in STAGES) for depth in DEPTHS]
        result = " · finalized" if (root / "results.json").is_file() else ""
        print(f"train/{order}/{profile} · checkpoints {stages}/8 · depth 2 {counts[0]}/8 "
              f"· depth 4 {counts[1]}/8{result}")
    for job in frozen + training_proofs + depth_proofs + official:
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

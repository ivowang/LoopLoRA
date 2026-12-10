"""Train Fisher234 and original static InfLoRA afresh and evaluate TRACE at depths 1–8."""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import signal
import subprocess
import sys

from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import Config, EVALUATOR_SETTINGS, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes, verified_manifest


BUNDLE = Path(__file__).resolve().parent
PREFLIGHT = BUNDLE / "preflight.py"
RECEIPT = "preparation.json"
FROZEN_REFERENCE = "frozen-reference.json"
ORDERS = ("order1", "order2")
PROFILES = ("fisher234", "inflora")
DEPTHS = tuple(range(1, 9))
STAGES = tuple(range(1, 9))
METHODS = {"fisher234": "looplora_spectral", "inflora": "inflora"}
HELPER_SHA256 = {
    "trace-spectral-fisher-all-depths-seed11/runner.py": "21c71aa0b060430f8f1a75b9351d9b783607420cba54fd3ad5ca5dc7f4693b4d",
    "trace-spectral-vllm-seed11/runner.py": "8d8d70ab14a437ee51b84f61874b6d9dcd200b522310141e805a6452be8bfad7",
    "trace-spectral-vllm-seed11/preflight.py": "8458b1d4171a4e5e86e2f2d581b544882c2898b3269c58bc14f2381bd8568874",
}

recipe_archive = import_module("experiments.trace-spectral-fisher-all-depths-seed11.runner")
archive_runner = recipe_archive.archive_runner
local = archive_runner.local


def config_paths(output):
    return {(order, profile): output / "train" / order / profile / "config.json"
            for order in ORDERS for profile in PROFILES}


def validate_recipe(config, order, profile):
    recipe_archive.validate_recipe(config, order, METHODS[profile], DEPTHS, DEPTHS)
    if profile == "fisher234":
        if (config.spectral_gamma != 1. or tuple(config.spectral_fisher_depths) != (2, 3, 4)
                or config.continuation != "zero"):
            raise ValueError(f"Expected hard Fisher234 with zero continuation for {order}.")
    elif config.continuation != "last":
        raise ValueError(f"Expected the original static InfLoRA recipe for {order}.")


def archived_recipes(index, reference, template, order):
    fisher, fisher_sha = recipe_archive.archived_template(index, template, order)
    vllm_static, _, _, vllm_sources = recipe_archive.archived_inflora(index, reference, order)
    archive = BUNDLE.parent / f"trace-{order}-seed11"
    archive_sha = index["archive_indices"][order]["index_sha256"]
    original = _read_json(require_digest(local(archive / "artifacts.json"), archive_sha))
    static_sha = original["methods"]["inflora"]["config_sha256"]
    static = _read_json(require_digest(local(archive / "configs/inflora.json"), static_sha))
    static.update({key: vllm_static[key] for key in EVALUATOR_SETTINGS}, full_task_grid=True)
    sources = {
        "fisher234": {"archive_index_sha256": recipe_archive.TEMPLATE_ARCHIVE_SHA256,
                      "config": f"{recipe_archive.TEMPLATE_ARCHIVE.name}/reference/train/{order}/fisher234/config.json",
                      "config_sha256": fisher_sha},
        "inflora": {"archive_index_sha256": archive_sha, "config": f"{archive.name}/configs/inflora.json",
                    "config_sha256": static_sha, "vllm_evaluation_config_sha256": vllm_sources["config_sha256"]},
    }
    return {"fisher234": fisher, "inflora": static}, sources


def verify_helpers():
    for name, digest in HELPER_SHA256.items():
        require_digest(local(BUNDLE.parent / name), digest)


def verify_source(receipt):
    if source_hash() != receipt["source_sha256"]:
        raise ValueError("Resume from the looplora source used to prepare this TRACE experiment.")
    if receipt["helper_sha256"] != HELPER_SHA256:
        raise ValueError("The TRACE preparation receipt identifies different archived helpers.")
    require_digest(Path(__file__).resolve(), receipt["runner_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])
    verify_helpers()


def preparation(output, manifest, cache_dir):
    verify_helpers()
    index, archive_receipt, reference, template = recipe_archive.archive_inputs()
    tasks, digest = verified_manifest(manifest, stage_limit=0, development=False)
    data = _read_json(manifest)
    counts = [data["tasks"][task]["splits"]["test"]["count"] for task in tasks]
    if (digest != index["manifest_sha256"] or sum(counts) != 7794 or sum(min(256, n) for n in counts) != 1817
            or any(data["orders"][order] != list(TASK_ORDERS["trace"][order]) for order in ORDERS)):
        raise ValueError(f"Expected the complete official seed 11 TRACE manifest in {manifest}.")

    fingerprint = source_hash()
    depths = {"depths": list(DEPTHS), "primary_depths": list(DEPTHS)}
    protocol = reference["evaluation"] | depths
    evaluator = reference["evaluator"] | {"source_sha256": fingerprint}
    common = dict(depths, manifest=str(manifest), cache_dir=str(cache_dir),
                  frozen_reference=str(output / FROZEN_REFERENCE))
    paths = config_paths(output)
    payloads, sources = {}, {}
    for order in ORDERS:
        recipes, sources[order] = archived_recipes(index, reference, template, order)
        for profile, recipe in recipes.items():
            path = paths[order, profile]
            payload = dict(recipe, **common, run_dir=str(path.parent))
            config = Config(**payload)
            validate_recipe(config, order, profile)
            if signature_for_evaluation(config, digest) != protocol:
                raise ValueError(f"Unexpected eight-depth evaluation protocol in {path}.")
            payloads[path] = payload

    baseline = Config(**payloads[paths["order1", "fisher234"]])
    if _evaluator_identity(baseline) != evaluator:
        raise ValueError("Use the archived Ouro snapshot and vLLM 0.18.0 evaluator environment.")
    receipt = {
        "version": 1, "source_sha256": fingerprint, "manifest_sha256": digest,
        "archive_sha256": recipe_archive.ARCHIVE_SHA256,
        "template_archive_sha256": recipe_archive.TEMPLATE_ARCHIVE_SHA256,
        "evaluator": evaluator, "evaluation": protocol, "recipe_sources": sources,
        "runner_sha256": dataset_hash(Path(__file__).resolve()), "preflight_sha256": dataset_hash(PREFLIGHT),
        "helper_sha256": HELPER_SHA256,
        "configs": {path.relative_to(output).as_posix(): sha256(config_bytes(payload)).hexdigest()
                    for path, payload in payloads.items()},
        "files": {},
    }
    verify_source(receipt)
    return receipt, payloads, archive_receipt


def load_prepared(output):
    receipt = _read_json(local(output / RECEIPT))
    paths = config_paths(output)
    names = {path.relative_to(output).as_posix() for path in paths.values()}
    if (receipt["version"] != 1 or receipt["archive_sha256"] != recipe_archive.ARCHIVE_SHA256
            or receipt["template_archive_sha256"] != recipe_archive.TEMPLATE_ARCHIVE_SHA256
            or receipt["configs"].keys() != names or receipt["files"] != {}
            or receipt["recipe_sources"].keys() != set(ORDERS)
            or any(recipes.keys() != set(PROFILES) for recipes in receipt["recipe_sources"].values())):
        raise ValueError(f"Expected four fresh TRACE training recipes in {output / RECEIPT}.")
    configs = {}
    for (order, profile), path in paths.items():
        digest = receipt["configs"][path.relative_to(output).as_posix()]
        config = Config(**_read_json(require_digest(local(path), digest)))
        validate_recipe(config, order, profile)
        if (config.run_dir != str(path.parent) or config.frozen_reference != str(output / FROZEN_REFERENCE)
                or signature_for_evaluation(config, receipt["manifest_sha256"]) != receipt["evaluation"]):
            raise ValueError(f"Unexpected official recipe in {path}.")
        configs[order, profile] = config
    return receipt, configs


def prepare(output, manifest, cache_dir):
    output.mkdir(parents=True, exist_ok=True)
    with archive_runner.supervisor(output):
        receipt_path = local(output / RECEIPT)
        if not receipt_path.is_file() and any(path.name != "runner.lock" for path in output.iterdir()):
            raise ValueError(f"Use an empty or previously prepared experiment output at {output}.")
        receipt, payloads, _ = preparation(output, manifest, cache_dir)
        # An interrupted preparation can reconstruct missing configs using the same receipt.
        write_if_unset(receipt_path, receipt)
        for path, payload in payloads.items():
            local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
        load_prepared(output)
    print(f"Prepared four fresh seed 11 TRACE recipes in {output}.", flush=True)
    print(f"Source SHA-256 {receipt['source_sha256']}", flush=True)


def training_complete(root):
    path = local(root / "training.json")
    if not path.is_file():
        return False
    if (_read_json(path).get("done") != len(STAGES)
            or not all(local(root / f"stage-{stage}.pt").is_file() for stage in STAGES)):
        raise ValueError(f"Expected all eight fresh training stages and checkpoints in {root}.")
    return True


class TrainingWork(archive_runner.Work):
    def complete(self):
        return training_complete(self.outputs[0].parent)


def proof_path(output, profile, depth):
    return output / "preflight" / f"{profile}-depth-{depth}.json"


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / FROZEN_REFERENCE
    baseline = str(paths["order1", "fisher234"])
    deferred = (sys.executable, "-m", "looplora.deferred")
    preflight = (sys.executable, str(PREFLIGHT))
    frozen, proofs, formal = [], [], []
    for depth in reversed(DEPTHS):
        shard = output / f"frozen-depth-{depth}.json"
        command = deferred + ("frozen", "--config", baseline, "--depth", str(depth), "--output", str(shard))
        frozen.append(archive_runner.Work(f"frozen depth {depth}", command, shard.with_suffix(".log"),
                                          outputs=(shard,)))
        for profile in PROFILES:
            path = proof_path(output, profile, depth)
            command = preflight + ("--config", str(paths["order1", profile]), "--method", profile,
                                   "--depth", str(depth), "--output", str(path))
            proofs.append(archive_runner.Work(f"preflight {profile} depth {depth}", command,
                                              path.with_suffix(".log"), outputs=(path,)))
    for (order, profile), path in paths.items():
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        formal.append(TrainingWork(f"{order} {profile} training", command, path.with_name("train.log"),
                                   reference, outputs=(path.with_name("training.json"),)))
    # Each evaluator reuses its engine for two adjacent stages as training commits their checkpoints.
    for depth in reversed(DEPTHS):
        for first in range(1, len(STAGES) + 1, 2):
            for (order, profile), path in paths.items():
                formal.append(archive_runner.evaluation_job(
                    deferred, path.parent, f"{order} {profile}", depth, first, first + 1, reference, fresh=True))
    return frozen, proofs, formal


def checked_depth_proof(output, receipt, profile, depth):
    path = local(proof_path(output, profile, depth))
    if not path.is_file():
        return None
    identity = {"source_sha256": receipt["source_sha256"], "manifest_sha256": receipt["manifest_sha256"],
                "formal_config_sha256": receipt["configs"][f"train/order1/{profile}/config.json"]}
    proof = _read_json(path)
    preflight = import_module(f"experiments.{BUNDLE.name}.preflight")
    try:
        preflight.validate_proof(proof, profile, depth, identity)
    except ValueError as error:
        raise ValueError(f"Invalid comparative preflight in {path}. {error}") from error
    return proof


def merge_frozen(output, config, receipt):
    run = _Run(config)
    meta = {"evaluation": run.protocol, "evaluator": run.evaluator}
    if meta != {key: receipt[key] for key in meta}:
        raise ValueError("The frozen reference requires the locked vLLM protocol and evaluator.")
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


def validate_formal_state(config, receipt):
    root = Path(config.run_dir)
    archive_runner.validate_fresh_training(config, receipt)
    complete = training_complete(root)
    if local(root / "results.json").is_file() and not complete:
        raise ValueError(f"Finalized results have no complete fresh training state in {root}.")
    existing = {stage: [depth for depth in DEPTHS
                        if local(root / f"evaluation-{stage}-depth-{depth}.json").is_file()]
                for stage in STAGES}
    if any(existing.values()):
        if not local(root / "started.json").is_file():
            raise ValueError(f"Evaluations have no fresh training provenance in {root}.")
        run = _Run(config)
        if run.evaluator != receipt["evaluator"]:
            raise ValueError(f"Incompatible existing evaluator identity in {root}.")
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
    baseline = configs["order1", "fisher234"]
    manifest = Path(baseline.manifest)
    expected, _, archive_receipt = preparation(output, manifest, Path(baseline.cache_dir))
    if receipt != expected:
        raise ValueError(f"The verified official inputs or recipes differ from {output / RECEIPT}.")
    for config in configs.values():
        validate_formal_state(config, receipt)

    frozen, proofs, formal = planned_jobs(output)
    all_jobs = [*frozen, *proofs, *formal]
    for profile in PROFILES:
        for depth in DEPTHS:
            checked_depth_proof(output, receipt, profile, depth)
    for job in all_jobs:
        local(job.log).parent.mkdir(parents=True, exist_ok=True)
    if missing := gpus - archive_runner.gpu_inventory().keys():
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")

    # The shared scheduler checks its archived entry points and the locked configs at each launch.
    scheduler_receipt = dict(receipt, runner_sha256=archive_receipt["runner_sha256"],
                             preflight_sha256=archive_receipt["preflight_sha256"])

    def schedule(jobs):
        verify_source(receipt)
        failures = archive_runner.schedule(jobs, all_jobs, output, scheduler_receipt, gpus, limit)
        verify_source(receipt)
        return failures

    if failures := schedule(proofs):
        raise RuntimeError("\n".join(failures))
    proof_digests = {}
    for profile in PROFILES:
        for depth in DEPTHS:
            path = local(proof_path(output, profile, depth))
            if checked_depth_proof(output, receipt, profile, depth) is None:
                raise RuntimeError(f"All 16 comparative preflights must pass before formal work. Missing {path}.")
            proof_digests[path] = dataset_hash(path)

    if failures := schedule(frozen):
        raise RuntimeError("\n".join(failures))
    reference_digest = merge_frozen(output, baseline, receipt)
    if load_prepared(output)[0] != receipt:
        raise ValueError(f"Preparation changed before formal work in {output}.")
    require_digest(manifest, receipt["manifest_sha256"])
    for path, digest in proof_digests.items():
        require_digest(path, digest)

    failures = schedule(formal)
    require_digest(local(output / FROZEN_REFERENCE), reference_digest)
    for path, digest in proof_digests.items():
        require_digest(path, digest)
    for config in configs.values():
        root = Path(config.run_dir)
        try:
            archive_runner.validate_fresh_training(config, receipt)
            if not training_complete(root) or not all(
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
    frozen, proofs, formal = planned_jobs(output)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    merged = "merged" if local(output / FROZEN_REFERENCE).is_file() else "pending"
    print(f"Frozen reference {sum(job.complete() for job in frozen)}/{len(DEPTHS)} depth shards · {merged}")
    for profile in PROFILES:
        passed = sum(checked_depth_proof(output, receipt, profile, depth) is not None for depth in DEPTHS)
        print(f"Preflight {profile} {passed}/{len(DEPTHS)} depth proofs")
    for (order, profile), config in configs.items():
        root = Path(config.run_dir)
        stages = sum(local(root / f"stage-{stage}.pt").is_file() for stage in STAGES)
        training = "training done=8" if training_complete(root) else "training pending"
        counts = [sum(archive_runner.stage_complete(root / f"evaluation-{stage}-depth-{depth}.json", depth)
                      for stage in STAGES) for depth in DEPTHS]
        evaluations = " · ".join(f"depth {depth} {count}/{len(STAGES)}"
                                 for depth, count in zip(DEPTHS, counts, strict=True))
        result = " · finalized" if local(root / "results.json").is_file() else ""
        print(f"train/{order}/{profile} · {training} · checkpoints {stages}/{len(STAGES)} · {evaluations}{result}")
    for job in [*frozen, *proofs, *formal]:
        if (gpu := archive_runner.lease_gpu(job.lease)) is not None:
            print(f"GPU {gpu} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare")
    setup.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    setup.add_argument("--cache-dir", type=Path, default=archive_runner.DEFAULT_CACHE)
    run = actions.add_parser("run")
    run.add_argument("--gpu-limit", type=int, choices=range(1, 5), default=4)
    run.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3], metavar="INDEX",
                     help="Eligible physical GPU indices, with idle cards used at dispatch.")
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
            gpus = set(args.gpus)
            if min(gpus) < 0 or len(gpus) != len(args.gpus):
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

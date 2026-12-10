"""Train hard rank-8 Fisher1234 and replay static InfLoRA on both TRACE orders."""

import argparse
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
import signal
import subprocess
import sys

import torch

from looplora.backends import MODEL_REVISIONS
from looplora.data import ORDERS as TASK_ORDERS
from looplora.deferred import _Run, _evaluator_identity, _read_json, finalize, matching_settings
from looplora.reproduce import require_digest, saved_settings, write_if_unset
from looplora.run import Config, dataset_hash, signature_for_evaluation, source_hash
from looplora.spectral_experiments import DEFAULT_MANIFEST, config_bytes, verified_manifest


BUNDLE = Path(__file__).resolve().parent
ARCHIVE = BUNDLE.parent / "trace-spectral-vllm-seed11"
ARCHIVE_SHA256 = "68b889c196efecc656afbf7660511d985326ffb3bf121f896672cb4e466f8282"
TEMPLATE_ARCHIVE = BUNDLE.parent / "trace-spectral-fisher-depths-seed11"
TEMPLATE_ARCHIVE_SHA256 = "54b15efcce0c10f2edd73237008280dda94c3b383eb8d890a67a024b4744a3ee"
PREFLIGHT = BUNDLE / "preflight.py"
PREFLIGHT_HELPERS = tuple(f"trace-spectral-{study}-seed11/preflight.py"
                          for study in ("fisher-depths", "rank32", "fisher-routing", "vllm"))
RECEIPT = "preparation.json"
FROZEN_REFERENCE = "frozen-reference.json"
DEFAULT_CACHE = Path.home() / ".cache/looplora/hf/hub"
ORDERS = ("order1", "order2")
ARCHIVED_DEPTHS = (2, 4)
TEMPLATE_DEPTHS = (2, 3, 4)
DEPTHS = (1, 2, 3, 4)
STAGES = tuple(range(1, 9))
CANARY_STAGES = ("1", "2", "3")
STATIC_CANARY_STAGES = ("1", "8")
RANK = 8
PROFILES = {"train": "fisher1234", "replay": "inflora"}
METHODS = {"train": "looplora_spectral", "replay": "inflora"}

archive_runner = import_module(f"experiments.{ARCHIVE.name}.runner")
local = archive_runner.local


def config_paths(output):
    return {(mode, order): output / mode / order / profile / "config.json"
            for mode, profile in PROFILES.items() for order in ORDERS}


def archived_json(index, name, *, root=ARCHIVE):
    return _read_json(require_digest(local(root / name), index["files"][name]))


def archive_inputs():
    index = _read_json(require_digest(local(ARCHIVE / "artifacts.json"), ARCHIVE_SHA256))
    if (archive_runner.BUNDLE != ARCHIVE or index["version"] != 1 or index["orders"] != list(ORDERS)
            or index["seed"] != 11 or tuple(index["depths"]) != ARCHIVED_DEPTHS
            or index["model_revision"] != list(MODEL_REVISIONS["ouro"])
            or index["evaluator"] != {"backend": "vllm", "version": "0.18.0"}):
        raise ValueError("The vLLM archive has an incompatible TRACE protocol.")
    prepared = archived_json(index, f"reference/{RECEIPT}")
    require_digest(local(ARCHIVE / "runner.py"), prepared["runner_sha256"])
    require_digest(local(ARCHIVE / "preflight.py"), prepared["preflight_sha256"])
    frozen = archived_json(index, f"reference/{FROZEN_REFERENCE}")
    reference = frozen["meta"]
    if (reference["evaluator"]["source_sha256"] != index["source_sha256"]
            or reference["evaluator"]["backend"] != "vllm"
            or reference["evaluator"]["packages"]["vllm"]["version"] != "0.18.0"
            or reference["evaluation"]["manifest_sha256"] != index["manifest_sha256"]):
        raise ValueError("The vLLM archive and frozen reference have different provenance.")
    template = _read_json(require_digest(local(TEMPLATE_ARCHIVE / "artifacts.json"), TEMPLATE_ARCHIVE_SHA256))
    if (template["version"] != 1 or template["seed"] != 11
            or template["hard_fisher_archive_sha256"] != ARCHIVE_SHA256
            or template["manifest_sha256"] != index["manifest_sha256"]):
        raise ValueError("The Fisher234 template archive has an incompatible TRACE protocol.")
    return index, prepared, reference, template


def validate_recipe(config, order, method, depths, primary_depths):
    config.validate()
    if (config.order != order or config.model != "ouro" or config.seed != 11 or config.stage_limit
            or config.initial_stage_checkpoint is not None or config.method != method or config.rank != RANK
            or config.train_depth != 4 or config.auxiliary_depth_weight != .2
            or config.eval_backend != "vllm" or config.eval_split != "test" or config.eval_cap
            or config.panel_cap != 256 or not config.full_task_grid or not config.deferred_evaluation
            or tuple(config.depths) != depths or tuple(config.primary_depths) != primary_depths):
        raise ValueError(f"Unexpected official TRACE configuration for {order} {method}.")


def archived_template(index, template_index, order):
    name = f"reference/train/{order}/fisher234/config.json"
    recipe = archived_json(template_index, name, root=TEMPLATE_ARCHIVE)
    original = archived_json(index, f"reference/train/{order}/looplora/config.json")
    for config, depths, primary in ((Config(**recipe), TEMPLATE_DEPTHS, TEMPLATE_DEPTHS),
                                    (Config(**original), ARCHIVED_DEPTHS, (4,))):
        validate_recipe(config, order, METHODS["train"], depths, primary)
        if config.spectral_gamma != 1. or tuple(config.spectral_fisher_depths) != depths:
            raise ValueError(f"Expected hard rank-8 spectral training for {order}.")
    overrides = {"depths", "primary_depths", "spectral_fisher_depths", "run_dir", "frozen_reference"}
    if {key: value for key, value in recipe.items() if key not in overrides} != {
        key: value for key, value in original.items() if key not in overrides
    }:
        raise ValueError(f"The Fisher234 and Fisher24 training recipes differ for {order}.")
    return recipe, template_index["files"][name]


def archived_inflora(index, reference, order):
    name = f"reference/replay/{order}/inflora"
    recipe, training, replay, results = (
        archived_json(index, f"{name}/{filename}.json")
        for filename in ("config", "training", "replay", "results")
    )
    config = Config(**recipe)
    validate_recipe(config, order, METHODS["replay"], ARCHIVED_DEPTHS, (4,))
    tasks = list(TASK_ORDERS["trace"][order])
    meta = training["meta"]
    protocol = reference["evaluation"]
    if (meta["config"] != saved_settings(config) or meta["order"] != tasks
            or meta["evaluation"] != signature_for_evaluation(config, index["manifest_sha256"])
            or meta["evaluation"] != protocol or training["done"] != len(STAGES)
            or training["scores"] != {} or results["meta"] != meta | {"evaluator": reference["evaluator"]}
            or training["steps"] != results["steps"]
            or training["steps"].keys() != set(map(str, STAGES))
            or any(training["steps"][str(stage)]["task"] != task
                   for stage, task in zip(STAGES, tasks, strict=True))):
        raise ValueError(f"Archived vLLM InfLoRA training is incomplete or inconsistent for {order}.")

    # Bind the replay to the original Transformers run that wrote the stage files.
    root = BUNDLE.parent / f"trace-{order}-seed11"
    archive = index["archive_indices"][order]
    original = _read_json(require_digest(local(root / "artifacts.json"), archive["index_sha256"]))
    item = original["methods"]["inflora"]
    original_config = Config(**_read_json(require_digest(local(root / "configs/inflora.json"), item["config_sha256"])))
    original_config.validate()
    original_results = _read_json(require_digest(local(root / "reference/inflora/results.json"), item["results_sha256"]))
    original_meta = original_results["meta"]
    expected_meta = {key: value for key, value in original_meta.items() if key != "evaluator"}
    expected_meta.update(config=saved_settings(config), replay_of=item["results_sha256"])
    if (original["version"] != 1 or original.get("order", "order1") != order
            or original["data_manifest_sha256"] != index["manifest_sha256"]
            or item["method"] != METHODS["replay"] or original_meta["git"] != item["source_commit"]
            or meta != expected_meta or training["steps"] != original_results["steps"]
            or replay["config"] != original_meta["config"] or replay["config"] != saved_settings(original_config)
            or not matching_settings(replay["config"], saved_settings(config))
            or replay["directory"] != str(Path(archive["checkpoint_root"]) / item["archive_dir"])
            or replay["directory"] != original_config.run_dir or replay["stages"] != item["stages"]
            or {stage: info["file"] for stage, info in replay["stages"].items()}
               != {str(stage): f"stage-{stage}.pt" for stage in STAGES}):
        raise ValueError(f"Unexpected original static InfLoRA checkpoint inventory for {order}.")
    sources = {f"{filename}_sha256": index["files"][f"{name}/{filename}.json"]
               for filename in ("config", "training", "replay", "results")}
    return recipe, training, replay | {"evaluation": meta["evaluation"]}, sources


def verify_inflora_checkpoints(replay, training):
    directory = Path(replay["directory"])
    expected = {f"core.{layer}.{target}" for layer in range(24) for target in ("q_proj", "v_proj")}
    for stage in STAGES:
        item = replay["stages"][str(stage)]
        path = require_digest(directory / item["file"], item["sha256"])
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (checkpoint.get("done") != stage or checkpoint.get("config") != replay["config"]
                or checkpoint.get("evaluation") != replay["evaluation"]
                or checkpoint.get("steps") != {str(i): training["steps"][str(i)] for i in range(1, stage + 1)}
                or checkpoint["bank"].keys() != expected):
            raise ValueError(f"Unexpected original InfLoRA checkpoint metadata in {path}.")


def verify_source(receipt):
    if source_hash() != receipt["source_sha256"]:
        raise ValueError("Resume from the source used to prepare the Fisher1234 TRACE recipes.")
    require_digest(Path(__file__).resolve(), receipt["runner_sha256"])
    require_digest(PREFLIGHT, receipt["preflight_sha256"])
    if receipt["preflight_helpers_sha256"].keys() != set(PREFLIGHT_HELPERS):
        raise ValueError("The preparation receipt must identify each reused preflight helper.")
    for name, digest in receipt["preflight_helpers_sha256"].items():
        require_digest(local(BUNDLE.parent / name), digest)


def preparation(output, manifest, cache_dir, checkpoint_dirs=None):
    fingerprint = source_hash()
    index, archive_prepared, reference, template_index = archive_inputs()
    tasks, digest = verified_manifest(manifest, stage_limit=0, development=False)
    data = _read_json(manifest)
    counts = [data["tasks"][task]["splits"]["test"]["count"] for task in tasks]
    if (digest != index["manifest_sha256"]
            or any(data["orders"][order] != list(TASK_ORDERS["trace"][order]) for order in ORDERS)
            or sum(counts) != 7794 or sum(min(256, count) for count in counts) != 1817):
        raise ValueError(f"Expected the complete official seed 11 TRACE manifest in {manifest}.")

    paths = config_paths(output)
    overrides = {"depths": list(DEPTHS), "primary_depths": list(DEPTHS)}
    protocol = reference["evaluation"] | overrides
    evaluator = reference["evaluator"] | {"source_sha256": fingerprint}
    common = dict(overrides, manifest=str(manifest), cache_dir=str(cache_dir),
                  frozen_reference=str(output / FROZEN_REFERENCE))
    payloads, templates, replay_sources = {}, {}, {}
    for order in ORDERS:
        fresh, templates[order] = archived_template(index, template_index, order)
        control, training, replay, replay_sources[order] = archived_inflora(index, reference, order)
        checkpoint_directory = (checkpoint_dirs or {}).get(order, Path(replay["directory"])).resolve(strict=True)
        replay["directory"] = str(checkpoint_directory)
        verify_inflora_checkpoints(replay, training)

        fresh["spectral_fisher_depths"] = list(DEPTHS)
        for mode, recipe in (("train", fresh), ("replay", control)):
            path = paths[mode, order]
            payload = dict(recipe, **common, run_dir=str(path.parent))
            config = Config(**payload)
            validate_recipe(config, order, METHODS[mode], DEPTHS, DEPTHS)
            if signature_for_evaluation(config, digest) != protocol:
                raise ValueError(f"Unexpected full-depth evaluation protocol for {order}.")
            payloads[path] = payload
            if mode == "replay":
                if not matching_settings(replay["config"], saved_settings(config), different_depths=True):
                    raise ValueError(f"Unexpected static InfLoRA recipe changes for {order}.")
                payloads[path.with_name("replay.json")] = replay
                meta = training["meta"] | {"config": saved_settings(config), "evaluation": protocol,
                                           "replay_of": replay_sources[order]["results_sha256"]}
                payloads[path.with_name("training.json")] = training | {"meta": meta}

    if _evaluator_identity(Config(**payloads[paths["train", "order1"]])) != evaluator:
        raise ValueError("Use the archived Ouro snapshot and vLLM 0.18.0 evaluator environment.")
    receipt = {
        "version": 1, "source_sha256": fingerprint, "manifest_sha256": digest,
        "archive_sha256": ARCHIVE_SHA256, "template_archive_sha256": TEMPLATE_ARCHIVE_SHA256,
        "evaluator": evaluator, "replay_sources": replay_sources, "templates": templates,
        "runner_sha256": dataset_hash(Path(__file__).resolve()), "preflight_sha256": dataset_hash(PREFLIGHT),
        "preflight_helpers_sha256": {name: dataset_hash(local(BUNDLE.parent / name)) for name in PREFLIGHT_HELPERS},
        "configs": {}, "files": {},
    }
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
            or receipt["template_archive_sha256"] != TEMPLATE_ARCHIVE_SHA256
            or receipt["configs"].keys() != names or receipt["files"].keys() != files
            or receipt["templates"].keys() != set(ORDERS) or receipt["replay_sources"].keys() != set(ORDERS)):
        raise ValueError(f"Expected the two-order Fisher1234 and InfLoRA recipes in {output / RECEIPT}.")
    configs = {}
    for (mode, order), path in paths.items():
        digest = receipt["configs"][path.relative_to(output).as_posix()]
        config = Config(**_read_json(require_digest(local(path), digest)))
        validate_recipe(config, order, METHODS[mode], DEPTHS, DEPTHS)
        if (config.run_dir != str(path.parent) or config.frozen_reference != str(output / FROZEN_REFERENCE)
                or (mode == "train" and (config.spectral_gamma != 1.
                                        or tuple(config.spectral_fisher_depths) != DEPTHS))):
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
        # A preparation interrupted after the receipt can recreate its missing files.
        write_if_unset(receipt_path, receipt)
        for path, payload in payloads.items():
            local(path).parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, payload)
        load_prepared(output)
    print(f"Prepared two fresh Fisher1234 recipes and two original static InfLoRA replays in {output}.", flush=True)
    print(f"Source SHA-256 {receipt['source_sha256']}", flush=True)


def planned_jobs(output):
    paths = config_paths(output)
    reference = output / FROZEN_REFERENCE
    baseline = str(paths["train", "order1"])
    control = str(paths["replay", "order1"])
    preflight = (sys.executable, str(PREFLIGHT))
    deferred = (sys.executable, "-m", "looplora.deferred")
    proof = output / "preflight" / "training-proof.json"
    command = preflight + ("train", "--config", baseline, "--output", str(proof))
    training_proof = archive_runner.Work("preflight rank-8 training", command, proof.with_suffix(".log"),
                                         reference, outputs=(proof,))
    frozen, depth_proofs, static_proofs, formal = [], [], [], []
    for depth in DEPTHS:
        shard = output / f"frozen-depth-{depth}.json"
        command = deferred + ("frozen", "--config", baseline, "--depth", str(depth), "--output", str(shard))
        frozen.append(archive_runner.Work(f"frozen depth {depth}", command, shard.with_suffix(".log"),
                                          outputs=(shard,)))
        path = proof.with_name(f"depth-{depth}.json")
        command = preflight + ("evaluate", "--config", baseline, "--proof", str(proof),
                               "--depth", str(depth), "--output", str(path))
        depth_proofs.append(archive_runner.Work(f"preflight Fisher1234 depth {depth}", command,
                                                path.with_suffix(".log"), proof, outputs=(path,)))
        path = proof.with_name(f"inflora-depth-{depth}.json")
        command = preflight + ("inflora", "--config", control, "--depth", str(depth), "--output", str(path))
        static_proofs.append(archive_runner.Work(f"preflight InfLoRA depth {depth}", command,
                                                 path.with_suffix(".log"), outputs=(path,)))
    for order in ORDERS:
        path = paths["train", order]
        command = (sys.executable, "-m", "looplora.run", "--config", str(path))
        formal.append(archive_runner.Work(f"{order} Fisher1234 training", command, path.with_name("train.log"),
                                          reference, outputs=(path.with_name("training.json"),)))
    # Pair fresh stages for overlap with training and reuse each replay engine over four stages.
    for depth in reversed(DEPTHS):
        for mode, batch in (("train", 2), ("replay", 4)):
            for first in range(1, len(STAGES) + 1, batch):
                for order in ORDERS:
                    root = paths[mode, order].parent
                    formal.append(archive_runner.evaluation_job(
                        deferred, root, f"{order} {PROFILES[mode]}", depth, first, first + batch - 1, reference,
                        fresh=mode == "train"))
    return frozen, training_proof, depth_proofs, static_proofs, formal


def read_proof(path, receipt, **identity):
    if not local(path).is_file():
        return None
    expected = dict(identity, status="passed", rank=RANK, source_sha256=receipt["source_sha256"],
                    manifest_sha256=receipt["manifest_sha256"])
    proof = _read_json(path)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected a passing preflight for the prepared recipe in {path}.")
    return proof


def checked_training_proof(job, receipt):
    path = job.outputs[0]
    proof = read_proof(path, receipt, formal_config_sha256=receipt["configs"]["train/order1/fisher1234/config.json"],
                       max_encoded_training_length=2048, nominal_components_by_loop=[2, 2, 2, 2])
    if proof is None:
        return None
    if job.ready is None:
        raise ValueError("The training proof must identify the formal frozen reference.")
    require_digest(local(job.ready), proof["frozen_reference_sha256"])
    counts = proof["calibration_tokens_by_stage"]
    nonzero = proof["min_nonzero_components_by_loop"]
    hashes = proof["stage_checkpoint_sha256"]
    if (counts.keys() != set(CANARY_STAGES) or hashes.keys() != set(CANARY_STAGES)
            or any(tokens.keys() != set(map(str, DEPTHS)) or len(set(tokens.values())) != 1
                   or any(type(count) is not int or count <= 0 for count in tokens.values())
                   for tokens in counts.values())
            or len(nonzero) != len(DEPTHS) or any(type(n) is not int or not 0 <= n <= 2 for n in nonzero)):
        raise ValueError(f"Expected equal positive calibration tokens at all depths of all three stages in {path}.")
    for stage, digest in hashes.items():
        require_digest(local(path.parent / "run" / f"stage-{stage}.pt"), digest)
    return dataset_hash(path)


def check_readout(path, proof, ablations=()):
    def in_range(value, lower, upper=float("inf")):
        return type(value) in (int, float) and isfinite(value) and lower <= value <= upper

    errors = proof["hf_max_logprob_errors"]
    if (errors.keys() != {"first", "last", "reloaded", *(f"without_band_{band}" for band in ablations)}
            or not all(in_range(error, 0, .5) for error in errors.values())
            or not in_range(proof["reload_max_logprob_error"], 0, .05)
            or not in_range(proof["different_stage_max_logprob_change"], .005)
            or any(type(proof[key]) is not int or proof[key] <= 0 for key in ("prompt_count", "target_count"))):
        raise ValueError(f"Invalid vLLM readout evidence in {path}.")
    for key in ("band_ablation_max_logprob_changes", "hf_band_ablation_max_logprob_changes"):
        if ablations and (proof[key].keys() != set(map(str, ablations))
                         or any(not (in_range(change, .005) if int(band) <= proof["depth"]
                                     else in_range(change, 0, 1e-5))
                                for band, change in proof[key].items())):
            raise ValueError(f"Invalid hard band ablation evidence in {path}.")


def check_depth_proof(job, receipt, depth, training_digest):
    path = job.outputs[0]
    if not local(path).is_file():
        return False
    if training_digest is None or job.ready is None:
        raise ValueError(f"The rank-8 training proof is missing for {path}.")
    train = _read_json(require_digest(local(job.ready), training_digest))
    proof = read_proof(path, receipt, depth=depth, training_proof_sha256=training_digest,
                       formal_config_sha256=receipt["configs"]["train/order1/fisher1234/config.json"],
                       rank_capacity_per_projection=16, transformers_reference_sdpa_kernel="MATH",
                       frozen_reference_sha256=train["frozen_reference_sha256"],
                       stage_checkpoint_sha256=train["stage_checkpoint_sha256"])
    check_readout(path, proof, tuple(band for band in (depth, depth + 1) if band in DEPTHS))
    return True


def check_inflora_proof(job, receipt, depth, replay):
    path = job.outputs[0]
    proof = read_proof(path, receipt, depth=depth, formal_config_sha256=receipt["configs"]["replay/order1/inflora/config.json"],
                       rank_capacity_per_projection=0, transformers_reference_sdpa_kernel="MATH",
                       replay_sha256=receipt["files"]["replay/order1/inflora/replay.json"], static_update_rank=RANK,
                       stage_checkpoint_sha256={stage: replay["stages"][stage]["sha256"] for stage in STATIC_CANARY_STAGES})
    if proof is None:
        return False
    check_readout(path, proof)
    return True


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
                                   or not all(local(root / f"stage-{stage}.pt").is_file() for stage in STAGES)):
            raise ValueError(f"Completed training has an incomplete stage inventory in {root}.")
    existing = {stage: [depth for depth in DEPTHS
                        if local(root / f"evaluation-{stage}-depth-{depth}.json").is_file()]
                for stage in STAGES}
    if any(existing.values()):
        if fresh and not local(root / "started.json").is_file():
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
    replays = {order: _read_json(local(Path(configs["replay", order].run_dir) / "replay.json")) for order in ORDERS}
    checkpoint_dirs = {order: Path(replay["directory"]) for order, replay in replays.items()}
    expected, _, archive_prepared = preparation(output, Path(baseline.manifest), Path(baseline.cache_dir),
                                                 checkpoint_dirs)
    if receipt != expected:
        raise ValueError(f"The verified official inputs or recipes differ from {output / RECEIPT}.")
    for order in ORDERS:
        archive_runner.validate_fresh_training(configs["train", order], receipt)

    frozen, training_proof, depth_proofs, static_proofs, formal = planned_jobs(output)
    all_jobs = [*frozen, training_proof, *depth_proofs, *static_proofs, *formal]
    proof_digest = checked_training_proof(training_proof, receipt)
    for depth, hard, static in zip(DEPTHS, depth_proofs, static_proofs, strict=True):
        check_depth_proof(hard, receipt, depth, proof_digest)
        check_inflora_proof(static, receipt, depth, replays["order1"])
    for job in all_jobs:
        local(job.log).parent.mkdir(parents=True, exist_ok=True)
    local(training_proof.outputs[0].parent / "run")
    if gpus is not None and (missing := gpus - archive_runner.gpu_inventory().keys()):
        raise ValueError(f"Unknown physical GPU indices {sorted(missing)}.")

    # The shared scheduler verifies its archived scripts and the prepared inputs before each launch.
    scheduler_receipt = dict(receipt, runner_sha256=archive_prepared["runner_sha256"],
                             preflight_sha256=archive_prepared["preflight_sha256"])

    def schedule(jobs):
        verify_source(receipt)
        failures = archive_runner.schedule(jobs, all_jobs, output, scheduler_receipt, gpus, limit)
        verify_source(receipt)
        return failures

    if failures := schedule([*frozen, *static_proofs]):
        raise RuntimeError("\n".join(failures))
    reference_digest = merge_frozen(output, baseline, receipt)
    if failures := schedule([training_proof]):
        raise RuntimeError("\n".join(failures))
    if checked_training_proof(training_proof, receipt) is None:
        raise RuntimeError("The rank-8 training preflight must pass before the hard readout preflights.")
    if failures := schedule(depth_proofs):
        raise RuntimeError("\n".join(failures))

    if load_prepared(output)[0] != receipt:
        raise ValueError(f"Preparation changed during preflight in {output}.")
    require_digest(Path(baseline.manifest), receipt["manifest_sha256"])
    require_digest(local(output / FROZEN_REFERENCE), reference_digest)
    proof_digest = checked_training_proof(training_proof, receipt)
    if (proof_digest is None
            or not all(check_depth_proof(job, receipt, depth, proof_digest)
                       for depth, job in zip(DEPTHS, depth_proofs, strict=True))
            or not all(check_inflora_proof(job, receipt, depth, replays["order1"])
                       for depth, job in zip(DEPTHS, static_proofs, strict=True))):
        raise RuntimeError("Training and all eight readout preflights must pass before formal TRACE work.")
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
    frozen, training_proof, depth_proofs, static_proofs, formal = planned_jobs(output)
    print(f"Source SHA-256 {receipt['source_sha256']}")
    merged = "merged" if local(output / FROZEN_REFERENCE).is_file() else "pending"
    print(f"Frozen reference {sum(job.complete() for job in frozen)}/{len(DEPTHS)} depth shards · {merged}")
    proof_digest = checked_training_proof(training_proof, receipt)
    print(f"Preflight rank-8 training {'passed' if proof_digest else 'pending'}")
    replay = _read_json(local(Path(configs["replay", "order1"].run_dir) / "replay.json"))
    for depth, hard, static in zip(DEPTHS, depth_proofs, static_proofs, strict=True):
        hard_passed = check_depth_proof(hard, receipt, depth, proof_digest)
        static_passed = check_inflora_proof(static, receipt, depth, replay)
        print(f"Preflight depth {depth} · Fisher1234 {'passed' if hard_passed else 'pending'}"
              f" · InfLoRA {'passed' if static_passed else 'pending'}")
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
    for job in [*frozen, training_proof, *depth_proofs, *static_proofs, *formal]:
        if (gpu := archive_runner.lease_gpu(job.lease)) is not None:
            print(f"GPU {gpu} · {job.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare")
    setup.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    setup.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    setup.add_argument("--checkpoint-root", type=Path,
                       help="Host directory containing the two trace-order*-seed11-inflora checkpoint directories.")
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
                order: args.checkpoint_root / f"trace-{order}-seed11-inflora" for order in ORDERS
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

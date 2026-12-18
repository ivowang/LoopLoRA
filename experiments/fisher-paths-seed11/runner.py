"""Schedule the seed-11 gradient path and marginal-prediction ablations."""

import argparse
from dataclasses import replace
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import signal

import torch

from looplora import deferred, run
from looplora.deferred import _read_json as read
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import configuration_recipe, configuration_settings, dataset_hash, source_hash, write_json
from . import estimators

protocol = import_module("experiments.refinement-drift-seed11.protocol")
BASE = import_module("experiments.inkling-mini-trace-crg-seed11.runner")
SHARED = import_module("experiments.trace-crg-shared-fisher-seed11.report")
REUSE = import_module("experiments.trace-native-ce-seed11.vllm_stage_reuse")
MODULE = f"{__package__}.runner"
HERE = Path(__file__).resolve().parent
ROOT = BASE.DATA_ROOT / HERE.name
DEV = ROOT / "preflight"
MAIN = "ours-rank8"
ARMS = estimators.ARMS
DEPTH = protocol.DEPTH
PRIORITY = [(model, bench, arm) for model in ("inkling", "ouro") for bench in ("trace", "crg") for arm in ARMS]
SEA = Path("/root/miniconda3/envs/sea")
INK = BASE.DATA_ROOT / "envs/inkling-mini-vllm035"
RENEW = ("ouro", "crg")


def source():
    files = (Path(__file__), Path(estimators.__file__), Path(protocol.__file__), Path(REUSE.__file__),
             HERE.parent / "inkling-fisher-ablation-seed11/runner.py")
    return {p.relative_to(BASE.REPO).as_posix(): dataset_hash(p) for p in files}


def reference(model, bench, dev):
    _, original = protocol.archive(model, bench, MAIN)
    directory = Path(original["config"]["run_dir"])
    if not dev:
        return directory
    if (model, bench) == RENEW:
        # The old canary used rank 32. Only borrow its two-stage data and evaluation limits.
        return directory.parents[1] / "preflight/crg-ours-rank32"
    return directory.parents[1] / "preflight" / bench / MAIN


def recipe(root, model, bench, arm, *, dev=False):
    _, original = protocol.archive(model, bench, MAIN)
    cfg = protocol.config(original)
    if dev:
        cfg = run.Config(**read(reference(model, bench, True) / "config.json"))
    if (model, bench) == RENEW:
        cfg = replace(cfg, frozen_reference=str(root / model / bench / "frozen-reference.json"))
    return replace(cfg, run_dir=str(root / model / bench / arm), rank=8,
                   shared_fisher_readouts=estimators.readouts(arm, DEPTH[model]))


def as_json(data):
    return json.loads(json.dumps(data))


def verify_reference(model, bench, dev):
    folder = reference(model, bench, dev)
    data, record = protocol.archive(model, bench, MAIN)
    cfg = run.Config(**read(folder / "config.json"))
    ref = read(folder / "training.json")
    if not dev:
        if as_json(configuration_recipe(cfg)) != as_json(configuration_recipe(protocol.config(record))):
            raise ValueError("Rank-8 reference differs from the main experiment.")
        files = record["artifacts"]["files"]
        for filename in ("training.json", "config.json", "results.json"):
            require_digest(folder / filename, files[f"{bench}/{MAIN}/{filename}"])
        for stage in range(1, len(data["order"]) + 1):
            require_digest(*protocol.checkpoint(record, stage))
    manifest = require_digest(Path(cfg.manifest), ref["meta"]["evaluation"]["manifest_sha256"])
    meta = read(manifest)
    if meta["orders"][cfg.order] != data["order"] or data["order"] != list(BASE.TASKS[bench]):
        raise ValueError("Unexpected training order.")
    for task in data["order"]:
        for split in ("train", "calibration", cfg.eval_split):
            run.verify_split_hash(manifest, meta, task, split)
    if (cfg.rank != (32 if dev and (model, bench) == RENEW else 8) or cfg.model != model
            or cfg.auxiliary_depth_weight or cfg.train_depth != DEPTH[model]
            or cfg.strength != .1 or cfg.seed != 11 or cfg.probe_width != 8 or cfg.shared_fisher_rank != 24
            or cfg.method != "shared_fisher_lora" or cfg.eval_backend != "vllm" or not cfg.full_task_grid
            or (cfg.eval_split, cfg.stage_limit) != (("dev", 2) if dev else ("test", 0))
            or cfg.initial_stage_checkpoint or not cfg.activation_checkpointing):
        raise ValueError(f"Invalid base recipe for {model}/{bench}.")
    return {name: dataset_hash(folder / name) for name in ("config.json", "training.json", "stage-1.pt")} | {
        "frozen": dataset_hash(Path(cfg.frozen_reference)), "manifest": dataset_hash(manifest)}


def specification(cfg, arm):
    return {"estimator": arm, "config": protocol.digest(as_json(configuration_recipe(cfg))),
            "draws_per_batch": 6, "depths": sorted(set(cfg.shared_fisher_readouts)),
            "score": "log_mean_probability" if arm == "prediction-only" else "log_probability",
            "calls_with_probe": "all" if arm == "prediction-only" else "readout_only",
            "sources": source(), "library": source_hash()}


def prepare(root, dev):
    info = {"source_sha256": source_hash(), "study_files": BASE.study_hashes(), "code": source(),
            "configs": {}, "references": {}}
    for model, bench, arm in PRIORITY:
        key = f"{model}/{bench}"
        if key not in info["references"]:
            info["references"][key] = verify_reference(model, bench, dev)
        cfg = recipe(root, model, bench, arm, dev=dev)
        cfg.validate()
        folder = Path(cfg.run_dir)
        folder.mkdir(parents=True, exist_ok=True)
        if (model, bench) != RENEW:
            write_if_unset(folder.parent / "frozen-reference.json", read(Path(cfg.frozen_reference)))
        config = folder / "config.json"
        write_if_unset(config, configuration_recipe(cfg))
        write_if_unset(folder / "estimator.json", specification(cfg, arm))
        info["configs"][str(config.relative_to(root))] = dataset_hash(config)
    write_if_unset(root / "preparation.json", info)
    return info


def binding(root, model, bench, arm, dev):
    info = read(root / "preparation.json")
    BASE.verify_source(info)
    cfg = recipe(root, model, bench, arm, dev=dev)
    path = Path(cfg.run_dir) / "config.json"
    require_digest(path, info["configs"][str(path.relative_to(root))])
    if (info["code"] != source() or read(path) != as_json(configuration_recipe(cfg))
            or read(path.with_name("estimator.json")) != specification(cfg, arm)):
        raise ValueError(f"Changed study code or recipe in {path}.")
    record = info["references"][f"{model}/{bench}"]
    ref = reference(model, bench, dev)
    for name in ("config.json", "training.json", "stage-1.pt"):
        require_digest(ref / name, record[name])
    require_digest(Path(cfg.manifest), record["manifest"])
    require_digest(Path(read(ref / "config.json")["frozen_reference"]), record["frozen"])
    return cfg


def command(model, module=MODULE):
    """Keep one physical lease pool while selecting each backbone's pinned runtime."""
    if model == "inkling":
        return (str(INK / "bin/python"), "-m", module)
    if model != "ouro":
        raise ValueError("Unknown backbone.")
    deps = f"{BASE.REPO}:/root/.cache/looplora/vendor:{BASE.DATA_ROOT}/crg-deps"
    return ("env", "-u", "CUDA_HOME", "-u", "FLASHINFER_WORKSPACE_BASE", "-u", "TRITON_CACHE_DIR",
            "-u", "VLLM_CACHE_ROOT", f"PATH={SEA}/bin:{os.environ['PATH']}", f"PYTHONPATH={deps}",
            "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", str(SEA / "bin/python"), "-m", module)


def jobs(root, dev):
    jobs, checks = [], []
    for model, bench, arm in PRIORITY:
        cfg = recipe(root, model, bench, arm, dev=dev)
        folder = Path(cfg.run_dir)
        path, frozen = folder / "config.json", Path(cfg.frozen_reference)
        cmd = command(model)
        key = f"{model} {bench} {arm}"
        opts = (model, bench, arm, *(("--dev",) if dev else ()))
        dependencies = (frozen,)
        if (model, bench) == RENEW:
            proof = frozen.with_name("frozen-proof.json")
            dependencies = (frozen, proof)
            if arm == ARMS[0]:
                jobs.insert(0, BASE.Job(f"{model} {bench} frozen", (*cmd, "frozen", *opts), path,
                                        frozen.with_suffix(".log"), 1, dependencies))
        count = 2 if dev else len(BASE.TASKS[bench])
        outputs = (folder / "training.json", *(folder / f"stage-{i}.pt" for i in range(1, count+1)),
                   folder / "verified.json")
        jobs.append(BASE.Job(f"{key} train", (*cmd, "train", *opts), path, folder / "train.log",
                             1, outputs, dependencies))
        if dev:
            checks.append(BASE.Job(f"{key} develop", (*cmd, "develop", *opts), path,
                                   folder / "eval.log", 1, (folder / "results.json",), outputs))
    return jobs + checks


def leased_gpu(job):
    return import_module("experiments.inkling-fisher-ablation-seed11.runner").leased_gpu(job)


def check_calibration(stats, cfg, arm, count):
    ds = tuple(cfg.shared_fisher_readouts)
    passes = {d: 6 if arm == "prediction-only" else ds.count(d) for d in set(ds)}
    if (stats["estimator"] != arm or stats["draws"] != 6 or stats["tokens"] != count or count <= 0
            or stats["score_tokens"] != 6 * count or stats["rank"] != cfg.shared_fisher_rank
            or {int(k): v for k, v in stats["readout_passes"].items()} != passes
            or {int(k): v for k, v in stats["tokens_by_depth"].items()} != {d: n*count for d, n in passes.items()}
            or any(not isfinite(stats[k]) or stats[k] <= 0 for k in ("seconds", "trace_sum", "captured_trace_sum"))
            or stats["captured_trace_sum"] > 1.0001 * stats["trace_sum"]
            or (arm == "prediction-only" and not 0 <= stats["posterior_error"] < 1e-4)):
        raise ValueError(f"Unexpected Fisher accounting for {arm}.")


def check_training(cfg, bench, arm, dev):
    directory = Path(cfg.run_dir)
    ref = reference(cfg.model, bench, dev)
    data, prior = read(directory / "training.json"), read(ref / "training.json")
    count = 2 if dev else len(BASE.TASKS[bench])
    if (data["meta"]["config"] != as_json(configuration_settings(cfg)) or data["done"] != count
            or data["meta"]["order"] != list(BASE.TASKS[bench][:count]) or data["meta"]["source_sha256"] != source_hash()
            or data["meta"]["evaluation"] != prior["meta"]["evaluation"] or data["steps"].keys() != prior["steps"].keys()
            or data["scores"] != read(Path(cfg.frozen_reference))["scores"]):
        raise ValueError(f"Changed training metadata or initial scores in {directory}.")
    prev = None
    for i in range(1, count+1):
        current, old = data["steps"][str(i)], prior["steps"][str(i)]
        penalty = current["mean_weighted_regularizer"]
        if (any(current.get(k) != old.get(k) for k in ("task", "tokens", "padded_tokens", "updates", "train_examples"))
                or [e["target_tokens"] for e in current["epochs"]] != [e["target_tokens"] for e in old["epochs"]]
                or current["trainable_parameters"] != {"ouro": 1572864, "inkling": 835584}[cfg.model]
                or not isfinite(current["loss"]) or not isfinite(penalty) or (penalty <= 0 if i > 1 else penalty != 0.)
                or current.get("auxiliary_loss", 0.)):
            raise ValueError(f"Training budget or regularization mismatch at stage {i}.")
        check_calibration(current["calibration"], cfg, arm, old["calibration"]["tokens"])
        stage = directory / f"stage-{i}.pt"
        prev = SHARED.check_stage(stage, i, cfg, prev, current)
        if i == 1:
            first = SHARED.factor_digest(prev)
            if not (dev and (cfg.model, bench) == RENEW):
                expected = torch.load(ref / "stage-1.pt", weights_only=True, map_location="cpu")["bank"]
                if SHARED.factor_digest(expected) != first:
                    raise ValueError(f"Different first-stage factors at {stage}.")
    return first


def task(root, model, bench, arm, dev, action):
    selected, = (j for j in jobs(root, dev) if j.config.parent == root / model / bench / arm
                 and j.name.endswith(" " + action))
    return selected


def frozen_changes(old, new):
    if set(old) != set(new):
        raise ValueError("Changed frozen task set.")
    changed = []
    for name, before in old.items():
        after = new[name]
        for key in (before.keys() | after.keys()) - {"seconds", "predictions_sha256"}:
            if before[key] != after[key]:
                raise ValueError(f"Different frozen {name}/{key}.")
        if before["predictions_sha256"] != after["predictions_sha256"]:
            changed.append(name)
    return sorted(changed)


def freeze(cfg, bench, dev):
    path = Path(cfg.frozen_reference)
    prior = read(Path(read(reference(cfg.model, bench, dev) / "config.json")["frozen_reference"]))
    if not path.exists():
        deferred.frozen_depth(cfg, cfg.train_depth, path)
    new = read(path)
    if (new["meta"]["evaluation"] != prior["meta"]["evaluation"]
            or new["meta"]["evaluator"] != deferred._evaluator_identity(cfg)):
        raise ValueError("Incompatible frozen evaluation.")
    BASE.MAIN.verify_evaluator(new["meta"]["evaluator"], prior["meta"]["evaluator"], path)
    changed = frozen_changes(prior["scores"]["0"]["4"], new["scores"]["0"]["4"])
    write_if_unset(path.with_name("frozen-proof.json"), {
        "sha256": dataset_hash(path), "matched_scores": True, "different_output_files": changed})


def stress_batch(items, size, task):
    def key(batch):
        tokens = sum(len(x.target_ids) for x in batch)
        padded = max(len(x.ids) for x in batch) * len(batch)
        return (tokens, padded) if task == "ScienceQA" else (padded, tokens)
    return max((items[i:i+size] for i in range(0, len(items), size)), key=key)


def stress(backend, cfg):
    return {task: stress_task(backend, cfg, task) for task in ("ScienceQA", "MeetingBank")}


def stress_task(backend, cfg, task):
    """Check vocabulary and attention memory separately on real calibration examples."""
    from looplora.training import AdapterBank, METHODS

    targets = [(t.parent, t.attribute, getattr(t.parent, t.attribute)) for t in backend.targets()]
    try:
        bank = AdapterBank(backend, METHODS[cfg.method], cfg.train_depth, cfg.half_life)
        torch.manual_seed(cfg.seed)
        bank.start_task(cfg.rank)
        bank.finish_task()
        size = cfg.calibration_batch
        items = run.encode_split(backend, Path(cfg.manifest), task, "calibration", 128, cfg.max_length)
        batch = stress_batch(items, size, task)
        torch.cuda.reset_peak_memory_stats()
        stats = estimators.calibrate(bank, batch, arm="prediction-only", device=cfg.device, depth=cfg.train_depth,
                                     seed=cfg.seed, micro_batch=size, width=cfg.probe_width,
                                     sketch_rank=cfg.shared_fisher_rank, readout_depths=cfg.shared_fisher_readouts)
        check_calibration(stats, cfg, "prediction-only", sum(len(x.target_ids) for x in batch))
        return {"task": task, "calibration": stats, "peak_bytes": torch.cuda.max_memory_allocated(),
                "max_length": max(len(x.ids) for x in batch), "size": len(batch)}
    finally:
        for parent, attr, layer in targets:
            setattr(parent, attr, layer)
        backend.model.requires_grad_(False).eval()


def train(job, cfg, bench, arm, dev, gpu):
    root = DEV if dev else ROOT
    folder = job.config.parent
    before = folder / "bound.json"
    if (folder / "replay.json").exists() or (not before.exists() and (
            (folder / "started.json").exists() or any(folder.glob("*.pt")))):
        raise ValueError("Unbound prior training artifacts.")
    signature = {"spec_sha256": dataset_hash(folder / "estimator.json"),
                 "config_sha256": dataset_hash(job.config), "preparation_sha256": dataset_hash(root / "preparation.json"),
                 "frozen_sha256": dataset_hash(Path(cfg.frozen_reference))}
    if (cfg.model, bench) == RENEW:
        require_digest(Path(cfg.frozen_reference), read(folder.parent / "frozen-proof.json")["sha256"])
    if not dev:
        signature["development_sha256"] = dataset_hash(DEV / "receipt.json")
    write_if_unset(before, signature)
    record = dict(signature, gpu=gpu)
    long_test = dev and bench == "trace" and arm == "prediction-only"
    if cfg.model == "inkling":
        ink = import_module("experiments.inkling-fisher-ablation-seed11.runner")
        proof = ink.admission()
        record["preflight_sha256"] = dataset_hash(ink.PROOF / "receipt.json")
        backend, record["weights"] = ink.STORAGE.load_packed(BASE.MODEL_SNAPSHOT, ink.CACHE, cfg.device,
                                                            torch.bfloat16, checkpointing=True)
        with ink.PACK.relative_runtime.activate(backend, proof, record):
            if long_test:
                record["stress"] = stress(backend, cfg)
            with estimators.intervention(arm):
                ink.STORAGE.train_with_backend(backend, cfg)
        ink.PACK.relative_runtime.verify_binding(record, record["preflight_sha256"])
    else:
        if long_test:
            from unittest.mock import patch
            backend = run.load_backend(cfg.model, cfg.device, torch.bfloat16, cfg.cache_dir, checkpointing=True)
            record["stress"] = stress(backend, cfg)
            with patch.object(run, "load_backend", return_value=backend), estimators.intervention(arm):
                run.run(cfg)
        else:
            with estimators.intervention(arm):
                run.run(cfg)
    binding(root, cfg.model, bench, arm, dev)
    record["first_factors"] = check_training(cfg, bench, arm, dev)
    record["outputs"] = {p.name: dataset_hash(p) for p in job.outputs[:-1]}
    write_json(job.outputs[-1], record | {"status": "complete"})


def verify_training(model, bench, arm, dev):
    root = DEV if dev else ROOT
    job = task(root, model, bench, arm, dev, "train")
    cfg = binding(root, model, bench, arm, dev)
    record = read(job.outputs[-1])
    if (record["status"] != "complete" or record["gpu"] not in BASE.PHYSICAL_GPUS
            or record["config_sha256"] != dataset_hash(job.config)
            or record["spec_sha256"] != dataset_hash(job.config.with_name("estimator.json"))
            or record["preparation_sha256"] != dataset_hash(root / "preparation.json")
            or record["frozen_sha256"] != dataset_hash(Path(cfg.frozen_reference))
            or (not dev and record["development_sha256"] != dataset_hash(DEV / "receipt.json"))
            or record["outputs"] != {p.name: dataset_hash(p) for p in job.outputs[:-1]}
            or record["first_factors"] != check_training(cfg, bench, arm, dev)):
        raise ValueError(f"Incomplete or altered training at {cfg.run_dir}.")
    if model == "inkling":
        ink = import_module("experiments.inkling-fisher-ablation-seed11.runner")
        if (record["preflight_sha256"] != dataset_hash(ink.PROOF / "receipt.json")
                or record["weights"]["state_sha256"] != ink.PACK.storage.STATE_SHA256
                or record["weights"]["checked"] != 693 or record["weights"]["expanded"] != 40):
            raise ValueError("Unverified frozen tensors.")
        ink.PACK.relative_runtime.verify_binding(record, record["preflight_sha256"])
    return cfg, record


def verify_development():
    receipts, factors = {}, {}
    for model, bench, arm in PRIORITY:
        cfg, record = verify_training(model, bench, arm, True)
        directory = Path(cfg.run_dir)
        prior = factors.setdefault((model, bench), record["first_factors"])
        result = read(directory / "results.json")
        if (prior != record["first_factors"] or result["meta"]["config"] != as_json(configuration_settings(cfg))
                or set(result["scores"]) != {"0", "1", "2"}):
            raise ValueError("Invalid preflight training factors or metadata.")
        counts = [cell["count"] for stage in ("1", "2") for cell in result["scores"][stage][str(cfg.train_depth)].values()]
        if counts != [cfg.eval_cap] * 4:
            raise ValueError(f"Incomplete preflight at {directory}.")
        if arm == "prediction-only" and bench == "trace":
            checks = record["stress"]
            if (checks["MeetingBank"]["max_length"] != cfg.max_length
                    or any(not 0 < checks[t]["peak_bytes"] < 40 * 2**30 for t in ("ScienceQA", "MeetingBank"))):
                raise ValueError("Missing long-answer or attention memory test.")
        receipts[f"{model}/{bench}/{arm}"] = {"first_factors": prior, "counts": counts,
            "results": dataset_hash(directory / "results.json"), "training": dataset_hash(directory / "verified.json"),
            "stress": record.get("stress")}
    write_if_unset(DEV / "receipt.json", {"status": "passed", "runs": receipts})


def execute(action, gpus):
    dev = action == "preflight"
    root = DEV if dev else ROOT
    if action == "prepare":
        for trial in (True, False):
            prepare(DEV if trial else ROOT, trial)
        return
    info = prepare(root, dev)
    if not dev:
        verify_development()
    with BASE.SCHEDULER.supervisor(root):
        BASE.schedule(root, jobs(root, dev), info, set(gpus))
    if dev:
        verify_development()
    else:
        for model, bench, arm in PRIORITY:
            verify_training(model, bench, arm, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "train", "develop", "frozen"))
    parser.add_argument("key", nargs="*")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--gpus", type=int, choices=range(4), nargs="+", default=list(range(4)))
    args = parser.parse_args()
    if args.action in ("prepare", "preflight", "run"):
        def interrupt(_sig, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        execute(args.action, args.gpus)
        return
    model, bench, arm = args.key
    root = DEV if args.dev else ROOT
    job = task(root, model, bench, arm, args.dev, args.action)
    gpu = leased_gpu(job)
    cfg = binding(root, model, bench, arm, args.dev)
    if args.action == "train":
        train(job, cfg, bench, arm, args.dev, gpu)
    elif args.action == "frozen":
        freeze(cfg, bench, args.dev)
    else:
        verify_training(model, bench, arm, True)
        REUSE.evaluate_range(cfg, 1, 2)
        deferred.finalize(cfg)


if __name__ == "__main__":
    main()

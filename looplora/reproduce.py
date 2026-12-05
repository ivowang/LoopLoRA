"""Verify, prepare and evaluate a locked TRACE seed 11 comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys

from looplora.backends import MODEL_REVISIONS, ouro_snapshot
from looplora.data import ORDERS
from looplora.deferred import _read_json, _snapshot_implementation, matching_settings
from looplora.metrics import summarize_run
from looplora.run import Config, configuration_recipe, configuration_settings, dataset_hash, eval_plan, signature_for_evaluation, write_json
from looplora.spectral_experiments import DEFAULT_MANIFEST, verified_manifest


BUNDLE = Path(__file__).resolve().parent.parent / "experiments" / "trace-order1-seed11"
CHECKPOINT_ROOT = Path("/data0/ziyi/looplora/spectral-20261203/formal")
METHODS = {
    "looplora": "looplora_spectral",
    "sd-lora": "sd_lora",
    "o-lora": "o_lora",
    "inflora": "inflora",
    "lora": "lora",
}
TRAINING_COUNTS = ("task", "updates", "tokens", "padded_tokens", "adapter_state_tensor_bytes")


def require_digest(path, expected):
    if dataset_hash(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}.")
    return path


def saved_settings(config):
    return json.loads(json.dumps(configuration_settings(config)))


def compare_results(observed, expected):
    """Check every score, sample identity and training count on the reported grids."""
    for field in ("order", "evaluation"):
        if observed["meta"][field] != expected["meta"][field]:
            raise ValueError(f"Result metadata differs at {field}.")
    if not matching_settings(observed["meta"]["config"], expected["meta"]["config"]):
        raise ValueError("Result training configuration differs.")

    count = 0
    for stage, depths in expected["scores"].items():
        for depth, tasks in depths.items():
            actual_tasks = observed["scores"][stage][depth]
            if actual_tasks.keys() != tasks.keys():
                raise ValueError(f"Task coverage differs at stage {stage}, depth {depth}.")
            for task, record in tasks.items():
                actual = actual_tasks[task]
                if ({key: value for key, value in actual.items() if key != "seconds"}
                        != {key: value for key, value in record.items() if key != "seconds"}):
                    raise ValueError(f"Score or sample identity differs at stage {stage}, depth {depth}, {task}.")
                count += 1
    if ({stage: set(depths) for stage, depths in observed["scores"].items()}
            != {stage: set(depths) for stage, depths in expected["scores"].items()}):
        raise ValueError("Stage or depth coverage differs.")
    if observed["steps"].keys() != expected["steps"].keys():
        raise ValueError("Training stage coverage differs.")
    for stage, step in expected["steps"].items():
        if any(observed["steps"][stage][key] != step[key] for key in TRAINING_COUNTS):
            raise ValueError(f"Training counters differ at stage {stage}.")
    if observed["summary"] != expected["summary"]:
        raise ValueError("Result summary differs.")
    return count


def read_bundle(bundle):
    """Audit archived score grids against their per-stage evaluation journals."""
    index = _read_json(bundle / "artifacts.json")
    names = index["methods"].keys()
    if index["version"] != 1 or not {"looplora", "sd-lora"} <= names <= METHODS.keys():
        raise ValueError("Unexpected TRACE artifact index.")
    model = index["model"]
    if (model["repo"], model["revision"]) != MODEL_REVISIONS["ouro"]:
        raise ValueError("Unexpected Ouro revision in the artifact index.")
    manifest = require_digest(bundle / "trace-manifest.json", index["data_manifest_sha256"])
    data = _read_json(manifest)
    order_name = index.get("order", "order1")
    tasks = ORDERS["trace"].get(order_name)
    order = data["orders"].get(order_name)
    if tasks is None or order != list(tasks) or data.get("suite") != "trace" or data.get("seed") != 11:
        raise ValueError(f"Unexpected TRACE seed 11 order in {manifest}: {order_name}.")
    frozen_path = require_digest(bundle / "frozen-reference.json", index["frozen_reference_sha256"])
    frozen = _read_json(frozen_path)
    runs = {}
    for name, entry in index["methods"].items():
        method = METHODS[name]
        config_path = require_digest(bundle / "configs" / f"{name}.json", entry["config_sha256"])
        config = Config(**_read_json(config_path))
        config.validate()
        root = bundle / "reference" / name
        result = _read_json(require_digest(root / "results.json", entry["results_sha256"]))
        stages = {str(i): f"stage-{i}.pt" for i in range(1, len(order) + 1)}
        if {stage: item["file"] for stage, item in entry["stages"].items()} != stages:
            raise ValueError(f"Unexpected stage inventory for {name}.")
        meta = result["meta"]
        protocol = signature_for_evaluation(config, index["data_manifest_sha256"])
        if (config.method != method or entry["method"] != method or meta["config"] != saved_settings(config)
                or config.order != order_name or config.seed != data["seed"]
                or meta["order"] != order or meta["evaluation"] != protocol
                or meta["git"] != entry.get("source_commit", index["original_source_commit"])
                or frozen["meta"]["evaluation"] != protocol or result["scores"]["0"] != frozen["scores"]["0"]):
            raise ValueError(f"Archived data, configuration or frozen reference differs for {name}.")
        if result["summary"] != summarize_run(result["scores"], order, config.depths, config.train_depth):
            raise ValueError(f"Archived metrics differ for {name}.")
        for stage, item in entry["stages"].items():
            for depth, tasks in eval_plan(config, order, int(stage)).items():
                path = root / f"evaluation-{stage}-depth-{depth}.json"
                journal = _read_json(path)
                expected_meta = {
                    "stage": int(stage), "depth": depth, "checkpoint_sha256": item["sha256"],
                    "config": meta["config"], "evaluation": protocol, "evaluator": meta["evaluator"],
                }
                if (journal["_meta"] != expected_meta or set(journal[str(depth)]) != set(tasks)
                        or journal[str(depth)] != result["scores"][stage][str(depth)]):
                    raise ValueError(f"Archived journal differs from its result or stage inventory at {path}.")
        runs[name] = (config, result)
    return index, runs


def verify_data(manifest, index):
    require_digest(manifest, index["data_manifest_sha256"])
    verified_manifest(manifest, stage_limit=0, development=True)


def verify_model(cache_dir, index, runs):
    snapshot = ouro_snapshot(cache_dir)
    for filename, digest in index["model"]["weights"].items():
        require_digest(snapshot / filename, digest)
    found = _snapshot_implementation(replace(runs["looplora"][0], cache_dir=str(cache_dir)))
    if any(result["meta"]["evaluator"]["hf_snapshot_implementation_sha256"] != found for _, result in runs.values()):
        raise ValueError(f"Ouro snapshot implementation differs at {snapshot}.")


def checkpoint_directory(root, entry):
    directory = root / entry["archive_dir"]
    for item in entry["stages"].values():
        require_digest(directory / item["file"], item["sha256"])
    return directory.resolve()


def write_if_unset(path, payload):
    normalized = json.loads(json.dumps(payload))
    if path.is_file():
        if _read_json(path) != normalized:
            raise ValueError(f"Existing file has different settings: {path}.")
    else:
        write_json(path, normalized)


def select_runs(runs, methods):
    if methods is None:
        return runs
    if len(set(methods)) != len(methods) or not set(methods) <= runs.keys():
        raise ValueError(f"Choose distinct archived methods from {', '.join(runs)}.")
    return {name: runs[name] for name in methods}


def prepare(bundle, output, manifest, cache_dir, checkpoint_root, *, replay, methods=None):
    index, runs = read_bundle(bundle)
    verify_data(manifest, index)
    verify_model(cache_dir, index, runs)
    runs = select_runs(runs, methods)
    directories = {name: checkpoint_directory(checkpoint_root, index["methods"][name])
                   for name in runs} if replay else {}
    for name, (original, reference) in runs.items():
        root = (output / name).resolve()
        root.mkdir(parents=True, exist_ok=True)
        replay_path = root / "replay.json"
        if (replay and ((root / "started.json").exists() or (root / "checkpoint.pt").exists())
                or (not replay and replay_path.exists())):
            raise ValueError(f"Use separate output directories for training and replay: {root}.")
        config = replace(original, run_dir=str(root), manifest=str(manifest.resolve()),
                         frozen_reference=str((bundle / "frozen-reference.json").resolve()),
                         cache_dir=str(cache_dir.resolve()))
        write_if_unset(root / "config.json", configuration_recipe(config))
        if replay:
            entry = index["methods"][name]
            write_if_unset(replay_path, {"directory": str(directories[name]),
                                       "config": reference["meta"]["config"], "stages": entry["stages"]})
            meta = dict(reference["meta"])
            del meta["evaluator"]
            meta.update(config=saved_settings(config), replay_of=entry["results_sha256"])
            write_if_unset(root / "training.json", {
                "meta": meta, "done": len(meta["order"]), "scores": {}, "steps": reference["steps"],
            })
        print(root / "config.json", flush=True)


def evaluate_all(bundle, output, gpus, *, methods=None):
    index, runs = read_bundle(bundle)
    archived = runs
    runs = select_runs(runs, methods)
    jobs = []
    cache_dirs = set()
    for name, (original, reference) in runs.items():
        root = output / name
        config = Config(**_read_json(root / "config.json"))
        if (Path(config.run_dir).resolve() != root.resolve()
                or not matching_settings(saved_settings(config), saved_settings(original))):
            raise ValueError(f"Configuration differs from the locked recipe for {name}.")
        if not (root / "training.json").is_file():
            raise FileNotFoundError(f"Training or replay preparation must finish before evaluation: {root}.")
        cache_dirs.add(config.cache_dir)
        for stage, depths in reference["scores"].items():
            if stage == "0":
                continue
            for depth, tasks in depths.items():
                seconds = sum(record["seconds"] for record in tasks.values())
                jobs.append((seconds, name, stage, depth))

    for cache_dir in cache_dirs:
        verify_model(cache_dir, index, archived)

    queue = SimpleQueue()
    for _, name, stage, depth in sorted(jobs, reverse=True):
        queue.put((name, stage, depth))

    def worker(gpu):
        env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                            "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        while True:
            try:
                name, stage, depth = queue.get_nowait()
            except Empty:
                return
            root = output / name
            log_path = root / f"evaluate-stage-{stage}-depth-{depth}.log"
            print(f"GPU {gpu}  {name}  stage {stage}  depth {depth}", flush=True)
            command = [sys.executable, "-m", "looplora.deferred", "evaluate", "--config", str(root / "config.json"),
                       "--depth", depth, "--first-stage", stage, "--last-stage", stage]
            with log_path.open("a", encoding="utf-8") as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Evaluation failed. See {log_path}.")

    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        workers = [executor.submit(worker, gpu) for gpu in gpus]
        for future in workers:
            future.result()
    for name in runs:
        root = output / name
        log_path = root / "finalize.log"
        with log_path.open("a", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-m", "looplora.deferred", "finalize",
                                     "--config", str(root / "config.json")],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Finalization failed. See {log_path}.")
    for name, (_, reference) in runs.items():
        cells = compare_results(_read_json(output / name / "results.json"), reference)
        print(f"{name}: matched {cells} score cells including frozen stage zero, all panels and training counts.",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("verify", help="Audit the archived evidence and any supplied external artifacts.")
    verify.add_argument("--manifest", type=Path)
    verify.add_argument("--cache-dir", type=Path)
    verify.add_argument("--checkpoint-root", type=Path)
    verify.add_argument("--results-root", type=Path)
    setup = commands.add_parser("prepare", help="Relocate the original recipes for training or checkpoint replay.")
    setup.add_argument("--mode", choices=("train", "replay"), required=True)
    setup.add_argument("--output", type=Path, required=True)
    setup.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path)
    setup.add_argument("--cache-dir", default=Path(Config.__dataclass_fields__["cache_dir"].default), type=Path)
    setup.add_argument("--checkpoint-root", default=CHECKPOINT_ROOT, type=Path)
    evaluate = commands.add_parser("evaluate", help="Distribute the locked score grid across the selected GPUs.")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3"])
    for command in (verify, setup, evaluate):
        command.add_argument("--bundle", type=Path, default=BUNDLE, help="TRACE experiment archive directory.")
        command.add_argument("--methods", nargs="+", choices=METHODS, help="Limit external runs to these methods.")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.bundle, args.output, args.manifest, args.cache_dir, args.checkpoint_root,
                replay=args.mode == "replay", methods=args.methods)
    elif args.action == "evaluate":
        if len(set(args.gpus)) != len(args.gpus) or any("," in gpu for gpu in args.gpus):
            parser.error("--gpus expects distinct CUDA device IDs, one per argument.")
        evaluate_all(args.bundle, args.output, args.gpus, methods=args.methods)
    else:
        index, runs = read_bundle(args.bundle)
        if args.manifest is not None:
            verify_data(args.manifest, index)
        if args.cache_dir is not None:
            verify_model(args.cache_dir, index, runs)
        runs = select_runs(runs, args.methods)
        if args.checkpoint_root is not None:
            for name in runs:
                checkpoint_directory(args.checkpoint_root, index["methods"][name])
        if args.results_root is not None:
            for name, (_, reference) in runs.items():
                cells = compare_results(_read_json(args.results_root / name / "results.json"), reference)
                print(f"{name}: matched {cells} score cells including frozen stage zero, all panels and training counts.")
        print("Archived TRACE artifacts verified.")


if __name__ == "__main__":
    main()

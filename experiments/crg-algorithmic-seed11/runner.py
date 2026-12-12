"""Prepare and run the four-method CRG Algorithmic study on idle local GPUs."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
import signal
import sys

from looplora.backends import ouro_snapshot
from looplora.crg_data import verify_dataset
from looplora.crg_scoring import CRG_TASKS
from looplora.deferred import _Run, _evaluator_identity, _read_json, finalize
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import (Config, EVAL_TOKENS, configuration_recipe, configuration_settings, dataset_hash,
                          load_rows, signature_for_evaluation, source_hash)
from looplora.spectral_experiments import config_bytes


BUNDLE = Path(__file__).resolve().parent
PREFLIGHT = BUNDLE / "preflight.py"
METHODS = ("looplora", "o_lora", "sd_lora", "inflora")
ORDER = "algorithmic"
STAGES = tuple(range(1, len(CRG_TASKS) + 1))
COUNTS = {"train": 1600, "calibration": 128, "dev": 256, "test": 400}
DEPTH = 4
DEFERRED = (sys.executable, "-m", "looplora.deferred")
TRAIN = (sys.executable, "-m", "looplora.run")
archive = import_module("experiments.trace-spectral-vllm-seed11.runner")
OURO_SNAPSHOT = import_module("experiments.trace-depth-gain-seed11.runner").OURO_SNAPSHOT


def config_path(root, method):
    return root / "train" / ORDER / method / "config.json"


def recipes(root, manifest, cache):
    common = dict(manifest=str(manifest), cache_dir=str(cache), frozen_reference=str(root / "frozen-reference.json"),
                  order=ORDER, train_depth=DEPTH, depths=(DEPTH,), primary_depths=(DEPTH,), seed=11,
                  epochs=3, train_cap=COUNTS["train"], max_length=2048, micro_batch=16, effective_batch=16,
                  microbatch_tokens=8192, calibration_cap=COUNTS["calibration"], calibration_batch=4,
                  auxiliary_depth_weight=0., activation_checkpointing=True, eval_backend="vllm", eval_batch=64,
                  panel_cap=0, full_task_grid=True, deferred_evaluation=True)
    methods = {
        "looplora": dict(method="looplora_spectral", rank=32, continuation="zero", strength=.1,
                         learning_rate=.0003, spectral_sigma_lr_scale=5., spectral_fisher_depths=(2, 4)),
        "o_lora": dict(method="o_lora", rank=8, strength=.5, learning_rate=.0003),
        "sd_lora": dict(method="sd_lora", rank=8, strength=0., learning_rate=.001, sd_amplitude_lr=.008),
        "inflora": dict(method="inflora", rank=8, strength=0., learning_rate=.0005),
    }
    return {name: Config(run_dir=str(config_path(root, name).parent), **common, **settings)
            for name, settings in methods.items()}


def development_configs(root, manifest, template):
    directory = root / "development"
    shared = replace(template, manifest=str(manifest), frozen_reference=str(directory / "frozen-reference.json"),
                     method="lora", strength=0., learning_rate=.0003, eval_split="dev", eval_cap=0)
    configs = {directory / task / "config.json": replace(shared, order=task, run_dir=str(directory / task))
               for task in CRG_TASKS}
    configs[directory / "config.json"] = replace(shared, run_dir=str(directory))
    return configs


def token_audit(manifest, cache, maximum):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ouro_snapshot(cache)), local_files_only=True, trust_remote_code=True)
    result = {task: {} for task in CRG_TASKS}
    for task in CRG_TASKS:
        limit = EVAL_TOKENS[task]
        for split in COUNTS:
            rows = load_rows(manifest, task, split)
            prompt_ids = tokenizer([row["prompt"] for row in rows], add_special_tokens=False).input_ids
            target_ids = tokenizer([row["target"] for row in rows], add_special_tokens=False).input_ids
            prompt_max = max(map(len, prompt_ids)) + int(tokenizer.bos_token_id is not None)
            target_max = max(map(len, target_ids)) + int(tokenizer.eos_token_id is not None)
            if (prompt_max + max(target_max, limit) > maximum or target_max > limit
                    or any(not ids for ids in target_ids)):
                raise ValueError(f"Token budgets do not fit {task}/{split}: {prompt_max=}, {target_max=}, {limit=}.")
            result[task][split] = {"prompts": prompt_max, "targets": target_max, "generation_limit": limit}
    return result


def preparation(root, cache):
    manifest = root / "data" / "manifest.json"
    data = verify_dataset(manifest)
    if data["caps"] != COUNTS:
        raise ValueError("Use the audited full CRG Algorithmic data splits.")
    development_manifest = manifest.with_name("development-manifest.json")
    write_if_unset(development_manifest, data | {"orders": data["orders"] | {task: [task] for task in CRG_TASKS}})
    configs = recipes(root, manifest, cache)
    paths = {config_path(root, name): config for name, config in configs.items()}
    paths.update(development_configs(root, development_manifest, configs["inflora"]))
    for config in paths.values():
        config.validate()
    example = configs["looplora"]
    evaluator = _evaluator_identity(example)
    if any(evaluator[key] != digest for key, digest in OURO_SNAPSHOT.items()):
        raise ValueError("Use the Ouro-1.4B snapshot of the archived TRACE experiments.")
    if (evaluator["packages"]["vllm"] or {}).get("version") != "0.18.0":
        raise ValueError("This study uses vLLM 0.18.0.")
    payloads = {path: configuration_recipe(config) for path, config in paths.items()}
    digest = dataset_hash(manifest)
    receipt = {"version": 1, "source_sha256": source_hash(), "manifest_sha256": digest, "cache": str(cache),
               "evaluation": signature_for_evaluation(example, digest), "evaluator": evaluator,
               "study_runner_sha256": dataset_hash(Path(__file__)), "study_preflight_sha256": dataset_hash(PREFLIGHT),
               "runner_sha256": dataset_hash(Path(archive.__file__)), "preflight_sha256": dataset_hash(archive.PREFLIGHT),
               "configs": {path.relative_to(root).as_posix(): sha256(config_bytes(settings)).hexdigest()
                           for path, settings in payloads.items()},
               "files": {development_manifest.relative_to(root).as_posix(): dataset_hash(development_manifest)}}
    return receipt, configs, payloads


def prepare(root, cache):
    with archive.supervisor(root):
        receipt, _, payloads = preparation(root, cache)
        for path, settings in payloads.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            write_if_unset(path, settings)
            require_digest(path, receipt["configs"][path.relative_to(root).as_posix()])
        tokens = token_audit(root / "data" / "manifest.json", cache, maximum=2048)
        write_if_unset(root / "token-audit.json", tokens)
        write_if_unset(root / "preparation.json", receipt)
    print(f"Prepared four full CRG trajectories and ten single-task development checks at {root}.", flush=True)


def stage_evaluated(path, tasks=CRG_TASKS):
    return path.is_file() and _read_json(path).get(str(DEPTH), {}).keys() == set(tasks)


@dataclass(frozen=True)
class Evaluation(archive.Work):
    tasks: tuple[str, ...] = CRG_TASKS

    def complete(self):
        return all(stage_evaluated(path, self.tasks) for path in self.outputs)


def evaluate_job(path, tasks, first, last, reference):
    work = archive.evaluation_job(DEFERRED, path.parent, path.parent.name, DEPTH, first, last, reference, fresh=True)
    return Evaluation(work.name, work.command, work.log, work.ready, work.outputs, work.checkpoints, work.depth, tasks)


def frozen_job(path, out):
    command = DEFERRED + ("frozen", "--config", str(path), "--depth", str(DEPTH), "--output", str(out))
    return archive.Work(f"{out.parent.name} frozen Ouro", command, out.with_suffix(".log"), outputs=(out,))


def train_job(path, reference, count):
    outputs = (path.with_name("training.json"), *(path.with_name(f"stage-{stage}.pt") for stage in range(1, count + 1)))
    return archive.Work(f"{path.parent.name} training", TRAIN + ("--config", str(path)), path.with_name("train.log"),
                        reference, outputs=outputs)


def planned_jobs(root):
    reference = root / "frozen-reference.json"
    dev = root / "development"
    dev_reference = dev / "frozen-reference.json"
    probes = []
    for method in METHODS:
        proof = root / "preflight" / f"{method}.json"
        command = (sys.executable, str(PREFLIGHT), "--config", str(config_path(root, method)), "--output", str(proof))
        probes.append(archive.Work(method, command, proof.with_suffix(".log"), outputs=(proof,)))
    development = [frozen_job(dev / "config.json", dev_reference)]
    for task in CRG_TASKS:
        path = dev / task / "config.json"
        development.extend((train_job(path, dev_reference, 1), evaluate_job(path, (task,), 1, 1, dev_reference)))
    formal = [frozen_job(config_path(root, "inflora"), reference)]
    formal.extend(train_job(config_path(root, method), reference, len(STAGES)) for method in METHODS)
    for first in STAGES[::2]:
        formal.extend(evaluate_job(config_path(root, method), CRG_TASKS, first, first + 1, reference)
                      for method in METHODS)
    return probes, development, formal


def verify_training(config, source_digest):
    root = Path(config.run_dir)
    if (root / "replay.json").exists():
        raise ValueError(f"Use fresh training in {root}.")
    path = Path(config.manifest)
    manifest = _read_json(path)
    order = manifest["orders"][config.order]
    protocol = signature_for_evaluation(config, dataset_hash(path))
    settings = json.loads(json.dumps(configuration_settings(config)))
    started = root / "started.json"
    if any(root.glob("*.pt")) and not started.is_file():
        raise ValueError(f"A checkpoint is missing its training provenance in {root}.")
    for artifact in (started, root / "progress.json", root / "training.json", root / "results.json"):
        if artifact.is_file():
            data = _read_json(artifact)
            meta = data if artifact == started else data["meta"]
            if (meta.get("config") != settings or meta.get("evaluation") != protocol or meta.get("order") != order
                    or meta.get("source_sha256") != source_digest or "initial_source_sha256" in meta):
                raise ValueError(f"Wrong training provenance in {artifact}.")


def validate_probes(root, receipt, jobs):
    for job in jobs:
        proof = _read_json(job.outputs[0])
        config = config_path(root, job.name)
        if (proof["status"] != "passed" or proof["source_sha256"] != receipt["source_sha256"]
                or proof["config_sha256"] != receipt["configs"][config.relative_to(root).as_posix()]
                or proof["depth"] != DEPTH or proof["training_updates"] != 8
                or not math.isfinite(proof["backend_max_logprob_error"])
                or not math.isfinite(proof["roundtrip_max_logprob_error"])
                or proof["backend_max_logprob_error"] > .5 or proof["roundtrip_max_logprob_error"] > .05):
            raise ValueError(f"Incomplete or incompatible GPU preflight for {job.name}.")


def summarize_development(root):
    dev = root / "development"
    reference_path = dev / "frozen-reference.json"
    reference = _read_json(reference_path)
    frozen_run = _Run(Config(**_read_json(dev / "config.json")))
    if reference["meta"] != {"evaluation": frozen_run.protocol, "evaluator": frozen_run.evaluator}:
        raise ValueError("The development reference uses a different evaluation protocol.")
    initial = reference["scores"]["0"][str(DEPTH)]
    frozen_run.validate_scores(initial, 0, DEPTH, reference_path, complete=True)
    scores = {}
    for task in CRG_TASKS:
        config = Config(**_read_json(dev / task / "config.json"))
        run = _Run(config)
        snapshot = run.checkpoint_hash(1)
        entries = run.read_shard(1, DEPTH, run.shard_metadata(1, DEPTH, snapshot), complete=True)
        learned, base = entries[task], initial[task]
        if any(base[key] != learned[key] for key in ("count", "ids_sha256")):
            raise ValueError(f"Unpaired development predictions for {task}.")
        scores[task] = {"n": base["count"], "frozen": base["score"], "after": learned["score"],
                        "gain": learned["score"] - base["score"], "format_valid": learned["format_valid"]}
    write_if_unset(dev / "summary.json", scores)
    for task, scores_for_task in scores.items():
        print(f"{task}: {scores_for_task['frozen']:.2%} → {scores_for_task['after']:.2%} on dev", flush=True)


def execute(root, gpus, *, develop_only):
    with archive.supervisor(root):
        receipt = _read_json(root / "preparation.json")
        expected, configs, paths = preparation(root, Path(receipt["cache"]))
        if expected != receipt:
            raise ValueError("Prepared CRG source, environment or input data changed.")
        for path in paths:
            require_digest(path, receipt["configs"][path.relative_to(root).as_posix()])
            verify_training(Config(**paths[path]), receipt["source_sha256"])
        (root / "preflight").mkdir(exist_ok=True)
        probes, development, formal = planned_jobs(root)
        jobs = probes + development + formal
        if develop_only:
            for group in (probes, development):
                failed = archive.schedule(group, jobs, root, receipt, gpus, len(gpus))
                if failed:
                    raise RuntimeError("\n".join(failed))
                if group == probes:
                    validate_probes(root, receipt, probes)
            summarize_development(root)
            return
        if not all(job.complete() for job in probes + development) or not (root / "development/summary.json").is_file():
            raise ValueError("Complete the real-model CRG development phase before formal training.")
        validate_probes(root, receipt, probes)
        summarize_development(root)
        failed = archive.schedule(formal, jobs, root, receipt, gpus, len(gpus))
        if failed:
            raise RuntimeError("\n".join(failed))
        for config in configs.values():
            finalize(config)


def status(root):
    accepted = sum((root / "preflight" / f"{method}.json").is_file() for method in METHODS)
    development = sum(stage_evaluated(root / "development" / task / "evaluation-1-depth-4.json", (task,))
                      for task in CRG_TASKS)
    print(f"GPU preflight {accepted}/4 · development {development}/10")
    for method in METHODS:
        directory = config_path(root, method).parent
        progress = directory / "progress.json"
        trained = _read_json(progress)["done"] if progress.is_file() else 0
        evaluated = sum(stage_evaluated(directory / f"evaluation-{stage}-depth-4.json") for stage in STAGES)
        print(f"{method}: trained {trained}/10, evaluated {evaluated}/10")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "develop", "run", "status"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=archive.DEFAULT_CACHE)
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(4), default=list(range(4)))
    args = parser.parse_args()
    root = args.output.resolve()
    if args.phase == "prepare":
        prepare(root, args.cache_dir.resolve(strict=True))
    elif args.phase == "status":
        status(root)
    else:
        def stop(_signum, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            execute(root, set(args.gpus), develop_only=args.phase == "develop")
        except KeyboardInterrupt:
            return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

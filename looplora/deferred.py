"""Evaluate depth-specific shards of archived training stages and combine their scores."""

import argparse
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, distribution
import json
import math
from pathlib import Path
import time

import torch

from looplora.backends import load_backend, model_snapshot, ouro_snapshot
from looplora.crg_scoring import CRG_TASKS
from looplora.metrics import summarize_run
from looplora.run import (
    Config, EVALUATOR_SETTINGS, configuration_settings, dataset_hash, eval_plan, evaluate, evaluate_scores,
    evaluation_records, event, panel_indices, read_frozen_reference, signature_for_evaluation, source_hash,
    verify_split_hash, write_json,
)
from looplora.training import AdapterBank, METHODS


REPLAY_OVERRIDES = ("manifest", "run_dir", "cache_dir", "frozen_reference", "full_task_grid", *EVALUATOR_SETTINGS)
REPLAY_DEPTH_SETTINGS = ("depths", "primary_depths")


def matching_settings(left, right, *, different_depths=False):
    overrides = REPLAY_OVERRIDES + REPLAY_DEPTH_SETTINGS if different_depths else REPLAY_OVERRIDES
    return ({key: value for key, value in left.items() if key not in overrides}
            == {key: value for key, value in right.items() if key not in overrides})


def _read_json(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _sample_identity(rows):
    ids = json.dumps([row["id"] for row in rows], separators=(",", ":"))
    return len(rows), hashlib.sha256(ids.encode()).hexdigest()


def _validate_point(point, identity, location):
    if not isinstance(point, dict) or type(point.get("score")) not in (int, float):
        raise ValueError(f"Missing or invalid score in {location}.")
    if not math.isfinite(point["score"]):
        raise ValueError(f"Nonfinite score in {location}.")
    if (point.get("count"), point.get("ids_sha256")) != identity:
        raise ValueError(f"Mismatched sample IDs or count in {location}.")


def _distribution_identity(name):
    try:
        package = distribution(name)
    except PackageNotFoundError:
        return None
    record = package.read_text("RECORD")
    return {"version": package.version,
            "record_sha256": hashlib.sha256(record.encode()).hexdigest() if record else None}


def _snapshot_implementation(config):
    if config.model == "toy":
        return None
    snapshot = model_snapshot(config.model, config.cache_dir)
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(f"Cannot identify the model implementation in {snapshot}.")
    suffixes = {".py", ".json", ".txt", ".model", ".tiktoken", ".jinja"}
    files = {path.relative_to(snapshot).as_posix(): dataset_hash(path) for path in snapshot.rglob("*")
             if path.is_file() and path.suffix in suffixes}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _evaluator_identity(config):
    packages = ["torch", "rouge", "sacrebleu"]
    if config.model != "toy":
        packages.extend(["transformers", "tokenizers", "huggingface-hub", "safetensors"])
    if config.eval_backend == "vllm":
        packages.extend(["vllm", "flashinfer-python", "triton"])
    identity = {"source_sha256": source_hash(), "torch_version": str(torch.__version__),
                "torch_cuda": torch.version.cuda, "torch_revision": torch.version.git_version,
                "packages": {name: _distribution_identity(name) for name in packages},
                "hf_snapshot_implementation_sha256": _snapshot_implementation(config)}
    if config.model == "ouro":
        weights = ouro_snapshot(config.cache_dir) / "model.safetensors"
        identity["hf_snapshot_weights_sha256"] = dataset_hash(weights)
    if config.model == "inkling":
        from looplora.inkling import verified_weight_digest

        identity["hf_snapshot_weights_sha256"] = verified_weight_digest(model_snapshot("inkling", config.cache_dir))
    if config.eval_backend == "vllm":
        if config.model == "inkling":
            from looplora.inkling_vllm import INKLING_VLLM_WORKER_ENV

            worker_environment = INKLING_VLLM_WORKER_ENV
        else:
            from looplora.vllm_backend import VLLM_WORKER_ENV

            worker_environment = VLLM_WORKER_ENV
        identity["backend"] = config.eval_backend
        identity["engine"] = {key: getattr(config, key) for key in EVALUATOR_SETTINGS if key != "eval_backend"}
        identity["worker_environment"] = worker_environment.copy()
    return identity


def _vllm_backend(config, depth, tasks):
    if config.model == "inkling":
        from looplora.inkling_vllm import InklingVLLM

        return InklingVLLM(config, depth, tasks)
    from looplora.vllm_backend import VLLMBackend

    return VLLMBackend(config, depth, tasks)


class _Run:
    def __init__(self, config):
        config.validate()
        if not config.deferred_evaluation:
            raise ValueError("The run configuration must enable deferred_evaluation.")
        self.config = config
        self.root = Path(config.run_dir)
        self.manifest = Path(config.manifest).resolve()
        data = _read_json(self.manifest)
        self.order = data["orders"][config.order]
        if config.stage_limit:
            if config.stage_limit > len(self.order):
                raise ValueError("Stage limit exceeds the length of the task order.")
            self.order = self.order[:config.stage_limit]
        if not self.order or len(set(self.order)) != len(self.order):
            raise ValueError("The deferred task order must be nonempty and contain distinct tasks.")
        splits = [config.eval_split]
        if config.eval_split == "dev" and config.exclude_test_prompt_duplicates:
            splits.append("test")
        for task in self.order:
            for split in splits:
                verify_split_hash(self.manifest, data, task, split)
        self.settings = json.loads(json.dumps(configuration_settings(config)))
        self.protocol = signature_for_evaluation(config, dataset_hash(self.manifest))
        self.checkpoint_protocol = self.protocol
        replay_path = self.root / "replay.json"
        self.replay = _read_json(replay_path) if replay_path.is_file() else None
        if self.replay is not None:
            original_settings = self.replay["config"]
            different_depths = "evaluation" in self.replay
            if not matching_settings(original_settings, self.settings, different_depths=different_depths):
                raise ValueError(f"Archived configuration differs from the replay configuration in {replay_path}.")
            if different_depths:
                original_depths = {key: original_settings[key] for key in REPLAY_DEPTH_SETTINGS}
                self.checkpoint_protocol = self.protocol | original_depths
                if self.replay["evaluation"] != self.checkpoint_protocol:
                    raise ValueError(f"The archived evaluation protocol is inconsistent in {replay_path}.")
            expected = {str(stage): f"stage-{stage}.pt" for stage in range(1, len(self.order) + 1)}
            actual = {stage: item["file"] for stage, item in self.replay["stages"].items()}
            if actual != expected:
                raise ValueError(f"Invalid archived stage inventory in {replay_path}.")
        self.evaluator = _evaluator_identity(config)
        self.plans = {i: eval_plan(config, self.order, i) for i in range(len(self.order) + 1)}
        self.sample_identities = {}

    def check_protocol(self, metadata, location, *, checkpoint=False):
        settings = self.replay["config"] if checkpoint and self.replay else self.settings
        protocol = self.checkpoint_protocol if checkpoint else self.protocol
        if (not isinstance(metadata, dict) or metadata.get("config") != settings
                or metadata.get("evaluation") != protocol):
            raise ValueError(f"Incompatible configuration or evaluation protocol in {location}.")

    def checkpoint(self, stage):
        if self.replay is not None:
            return Path(self.replay["directory"]) / self.replay["stages"][str(stage)]["file"]
        return self.root / f"stage-{stage}.pt"

    def checkpoint_hash(self, stage):
        path = self.checkpoint(stage)
        digest = dataset_hash(path)
        if self.replay is not None and digest != self.replay["stages"][str(stage)]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for archived checkpoint {path}.")
        return digest

    def journal(self, stage, depth):
        return self.root / f"evaluation-{stage}-depth-{depth}.json"

    def predictions(self, stage, depth):
        root = self.root if stage else Path(self.config.frozen_reference).parent
        return root / "predictions" / f"stage-{stage}-depth-{depth}"

    def evaluates_crg(self):
        return all(task in CRG_TASKS for task in self.order) and self.config.eval_backend == "vllm"

    def archives_predictions(self):
        return self.config.eval_backend == "vllm" and (self.config.model == "inkling" or self.evaluates_crg())

    def matches_predictions(self, stage, depth, task, point):
        predictions = self.predictions(stage, depth) / f"{task}.json"
        return (isinstance(point, dict) and predictions.is_file()
                and dataset_hash(predictions) == point.get("predictions_sha256"))

    def shard_metadata(self, stage, depth, snapshot_sha):
        return {"config": self.settings, "evaluation": self.protocol, "stage": stage, "depth": depth,
                "checkpoint_sha256": snapshot_sha, "evaluator": self.evaluator}

    def identities(self, task, depth):
        key = (task, depth)
        if key not in self.sample_identities:
            rows = evaluation_records(self.config, self.manifest, task, depth)
            cap = self.config.panel_cap
            panel = [rows[i] for i in panel_indices(rows, cap, self.config.eval_seed)] if cap and len(rows) > cap else None
            self.sample_identities[key] = (_sample_identity(rows), _sample_identity(panel) if panel else None)
        return self.sample_identities[key]

    def validate_scores(self, scores, stage, depth, location, *, complete):
        expected = set(self.plans[stage][depth])
        if not isinstance(scores, dict):
            raise ValueError(f"Expected task scores in {location}.")
        extra, missing = scores.keys() - expected, expected - scores.keys()
        if extra or (complete and missing):
            raise ValueError(f"Unexpected or missing tasks in {location}. Extra {sorted(extra)}; missing {sorted(missing)}.")
        for task, point in scores.items():
            full, panel = self.identities(task, depth)
            _validate_point(point, full, f"{location}, task {task}")
            if self.archives_predictions() and not self.matches_predictions(stage, depth, task, point):
                raise ValueError(f"Missing or inconsistent raw predictions in {location}, task {task}.")
            if self.evaluates_crg():
                correct, valid = point.get("correct"), point.get("format_valid")
                if (type(correct) is not int or type(valid) is not int
                        or not 0 <= correct <= valid <= point["count"]
                        or point["score"] != correct / point["count"]):
                    raise ValueError(f"Inconsistent CRG prediction data in {location}, task {task}.")
            if panel is not None:
                _validate_point(point.get("panel"), panel, f"{location}, panel for {task}")
            elif "panel" in point:
                raise ValueError(f"Unexpected panel in {location}, task {task}.")

    def read_shard(self, stage, depth, metadata, *, complete):
        path = self.journal(stage, depth)
        payload = _read_json(path)
        actual = payload.get("_meta")
        self.check_protocol(actual, path)
        if actual.get("evaluator") != self.evaluator:
            raise ValueError(f"Incompatible evaluator identity in {path}.")
        if actual != metadata:
            raise ValueError(f"Incompatible training checkpoint, stage or depth in {path}.")
        depth_key = str(depth)
        if payload.keys() != {"_meta", depth_key}:
            raise ValueError(f"Expected a single score depth {depth} in {path}.")
        entries = payload[depth_key]
        if (not complete and self.config.model == "inkling" and self.archives_predictions()
                and isinstance(entries, dict) and set(entries).issubset(self.plans[stage][depth])):
            retained = {task: point for task, point in entries.items()
                        if self.matches_predictions(stage, depth, task, point)}
            if retained.keys() != entries.keys():
                self.validate_scores(retained, stage, depth, path, complete=False)
                write_json(path, {"_meta": metadata, depth_key: retained})
                return retained
        self.validate_scores(entries, stage, depth, path, complete=complete)
        return entries


def _wait_for_stage(run, stage, depth, poll_seconds):
    checkpoint = run.checkpoint(stage)
    if not checkpoint.is_file():
        event("deferred_stage_waiting", run=str(run.root), stage=stage, depth=depth)
    while not checkpoint.is_file():
        if (run.root / "training.json").is_file() and not checkpoint.is_file():
            raise FileNotFoundError(f"Training completed without the required stage checkpoint {checkpoint}.")
        time.sleep(poll_seconds)
    return checkpoint


def evaluate_depth(config: Config, depth: int, *, first_stage: int = 1,
                   last_stage: int | None = None, poll_seconds: float = 10.) -> None:
    run = _Run(config)
    if depth not in config.depths:
        raise ValueError(f"Depth {depth} is not in the run's evaluation protocol.")
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError("Stage polling interval must be positive and finite.")
    last_stage = len(run.order) if last_stage is None else last_stage
    if not 1 <= first_stage <= last_stage <= len(run.order):
        raise ValueError(f"Expected an inclusive stage range between 1 and {len(run.order)}.")
    run.root.mkdir(parents=True, exist_ok=True)
    bank = vllm = None
    for stage in range(first_stage, last_stage + 1):
        journal = run.journal(stage, depth)
        with journal.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another evaluator owns stage {stage}, depth {depth} of {run.root}.") from error
            checkpoint_path = _wait_for_stage(run, stage, depth, poll_seconds)
            metadata = run.shard_metadata(stage, depth, run.checkpoint_hash(stage))
            tasks = run.plans[stage][depth]
            if journal.is_file():
                entries = run.read_shard(stage, depth, metadata, complete=False)
                if len(entries) == len(tasks):
                    continue
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            run.check_protocol(checkpoint, checkpoint_path, checkpoint=True)
            if checkpoint.get("done") != stage or "bank" not in checkpoint:
                raise ValueError(f"Expected a complete stage {stage} checkpoint in {checkpoint_path}.")
            if config.eval_backend == "vllm":
                if vllm is None:
                    vllm = _vllm_backend(config, depth, len(run.order))
                vllm.restore(checkpoint["bank"])
            else:
                if bank is None:
                    torch.manual_seed(config.seed)
                    backend = load_backend(config.model, config.device, getattr(torch, config.dtype),
                                           cache_dir=config.cache_dir, toy_checkpoint=config.toy_checkpoint)
                    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life,
                                       config.continuation, config.survival)
                bank.restore(checkpoint["bank"])
            del checkpoint
            if not journal.is_file():
                write_json(journal, {"_meta": metadata, str(depth): {}})
            if vllm is None:
                evaluate(bank, config, run.manifest, {depth: tasks}, journal=journal)
            elif run.archives_predictions():
                evaluate_scores(config, run.manifest, {depth: tasks}, vllm.predict_details, journal=journal,
                                prediction_dir=run.predictions(stage, depth))
            else:
                evaluate_scores(config, run.manifest, {depth: tasks}, vllm.predict, journal=journal)
            run.read_shard(stage, depth, metadata, complete=True)
            event("deferred_stage_evaluated", run=str(run.root), stage=stage, depth=depth)


def frozen_depth(config, depth, output):
    run = _Run(config)
    if config.eval_backend != "vllm" or depth not in config.depths:
        raise ValueError("Select a configured depth for the vLLM frozen reference.")
    if output.is_file() and config.model == "inkling":
        saved = _read_json(output)
        if saved.get("meta") != {"evaluation": run.protocol, "evaluator": run.evaluator}:
            raise ValueError(f"Frozen reference has incompatible provenance in {output}.")
        if all(run.matches_predictions(0, depth, task, point)
               for task, point in saved["scores"]["0"][str(depth)].items()):
            run.validate_scores(saved["scores"]["0"][str(depth)], 0, depth, output, complete=True)
            return
    elif output.exists():
        raise FileExistsError(f"Frozen reference already exists in {output}.")
    engine = _vllm_backend(config, depth, tasks=0)
    if run.archives_predictions():
        if Path(config.frozen_reference or "").resolve() != output.resolve():
            raise ValueError("Use the configured frozen reference path for archived predictions.")
        scores = evaluate_scores(config, run.manifest, {depth: run.plans[0][depth]}, engine.predict_details,
                                 prediction_dir=run.predictions(0, depth))
    else:
        scores = evaluate_scores(config, run.manifest, {depth: run.plans[0][depth]}, engine.predict)
    run.validate_scores(scores[str(depth)], 0, depth, output, complete=True)
    write_json(output, {"meta": {"evaluation": run.protocol, "evaluator": run.evaluator},
                        "scores": {"0": scores}})


def finalize(config: Config) -> dict:
    run = _Run(config)
    training_path = run.root / "training.json"
    training = _read_json(training_path)
    meta = training.get("meta")
    run.check_protocol(meta, training_path)
    last_stage = len(run.order)
    if training.get("done") != last_stage or meta.get("order") != run.order:
        raise ValueError(f"Incomplete training or incompatible task order in {training_path}.")
    steps = training.get("steps")
    if (not isinstance(steps, dict) or steps.keys() != {str(i) for i in range(1, last_stage + 1)}
            or any(not isinstance(steps[str(i)], dict) or steps[str(i)].get("task") != task
                   for i, task in enumerate(run.order, start=1))):
        raise ValueError(f"Missing or mismatched training steps in {training_path}.")
    recorded = training.get("scores")
    if not isinstance(recorded, dict) or recorded.keys() - {"0"}:
        raise ValueError(f"Expected at most frozen scores in {training_path}.")
    frozen = recorded.get("0")
    if frozen is None or config.eval_backend == "vllm":
        reference = read_frozen_reference(config.frozen_reference, run.protocol, backend=config.eval_backend)
        if reference is None:
            raise FileNotFoundError(f"Missing frozen stage-zero reference {config.frozen_reference}.")
        if frozen is not None and frozen != reference:
            raise ValueError("Training used a different frozen reference.")
        if config.eval_backend == "vllm" and _read_json(Path(config.frozen_reference))["meta"]["evaluator"] != run.evaluator:
            raise ValueError("Frozen reference uses a different vLLM evaluator identity.")
        frozen = reference
    if not isinstance(frozen, dict) or frozen.keys() != {str(d) for d in config.depths}:
        raise ValueError("Frozen stage zero must cover each requested depth.")
    scores = {"0": frozen}
    for depth in config.depths:
        run.validate_scores(frozen[str(depth)], 0, depth, "frozen stage zero", complete=True)
    for stage in range(1, last_stage + 1):
        snapshot_sha = run.checkpoint_hash(stage)
        scores[str(stage)] = {
            str(depth): run.read_shard(stage, depth, run.shard_metadata(stage, depth, snapshot_sha), complete=True)
            for depth in config.depths
        }
    summary = summarize_run(scores, run.order, config.depths, config.train_depth)
    result = {"meta": meta | {"evaluator": run.evaluator}, "scores": scores, "steps": steps, "summary": summary}
    path = run.root / "results.json"
    if path.is_file():
        run.check_protocol(_read_json(path).get("meta"), path)
    write_json(path, result)
    event("complete", run=str(run.root), summary=summary)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    evaluator = commands.add_parser("evaluate", help="Evaluate every archived stage for one depth.")
    evaluator.add_argument("--config", type=Path, required=True)
    evaluator.add_argument("--depth", type=int, required=True)
    evaluator.add_argument("--first-stage", type=int, default=1, help="First training stage to evaluate, inclusive.")
    evaluator.add_argument("--last-stage", type=int, help="Last training stage to evaluate, inclusive.")
    evaluator.add_argument("--poll-seconds", type=float, default=10.)
    freezer = commands.add_parser("frozen", help="Generate one vLLM depth shard of the frozen reference.")
    freezer.add_argument("--config", type=Path, required=True)
    freezer.add_argument("--depth", type=int, required=True)
    freezer.add_argument("--output", type=Path, required=True)
    merger = commands.add_parser("finalize", help="Combine complete depth shards with the frozen reference.")
    merger.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = Config(**_read_json(args.config))
    if args.action == "evaluate":
        evaluate_depth(config, args.depth, first_stage=args.first_stage, last_stage=args.last_stage,
                       poll_seconds=args.poll_seconds)
    elif args.action == "frozen":
        frozen_depth(config, args.depth, args.output)
    else:
        finalize(config)


if __name__ == "__main__":
    main()

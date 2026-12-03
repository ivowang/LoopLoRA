import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unicodedata

import torch

from looplora.backends import MODEL_REVISIONS, load_backend
from looplora.metrics import summarize_run
from looplora.scoring import score_task
from looplora.training import AdapterBank, METHODS, activation_covariances, calibrate, encode_pair, prompt_ids, train_stage


EVAL_TOKENS = {"snli": 6, "trec": 6, "C-STANCE": 12, "FOMC": 12, "MeetingBank": 192,
               "Py150": 64, "ScienceQA": 12, "NumGLUE-cm": 24, "NumGLUE-ds": 24, "20Minuten": 128}


@dataclass
class Config:
    manifest: str
    run_dir: str
    order: str
    model: str = "ouro"
    method: str = "looplora"
    train_depth: int = 4
    depths: tuple[int, ...] = (2, 4, 6, 8)
    primary_depths: tuple[int, ...] = (4, 8)
    seed: int = 11
    eval_seed: int = 3417
    rank: int = 8
    max_length: int = 2048
    train_cap: int = 0
    calibration_cap: int = 0
    eval_cap: int = 0
    panel_cap: int = 256
    eval_split: str = "test"
    micro_batch: int = 4
    effective_batch: int = 16
    eval_batch: int = 16
    eval_cache_gib: float = 12.
    calibration_batch: int = 4
    probe_width: int = 8
    epochs: int = 1
    learning_rate: float = 1e-4
    strength: float = 0.01
    half_life: float = 2.
    survival: float = 0.5
    continuation: str = "last"
    max_new_tokens: int = 0
    activation_checkpointing: bool = False
    device: str = "cuda"
    dtype: str = "bfloat16"
    frozen_reference: str | None = None
    toy_checkpoint: str | None = None
    cache_dir: str = str(Path.home() / ".cache/looplora/hf/hub")
    panel_all_stages: bool = False
    keep_stages: bool = False
    stage_limit: int = 0
    auxiliary_depth_weight: float = 0.
    spectral_sigma_lr_scale: float = 20.
    spectral_warmup: float = .10
    spectral_ramp: float = .10
    spectral_history_rank: int = 24
    eval_all_stages: bool = False
    exclude_test_prompt_duplicates: bool = False
    microbatch_tokens: int = 0
    initial_stage_checkpoint: str | None = None
    sd_amplitude_lr: float = 0.
    deferred_evaluation: bool = False

    def validate(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown method: {self.method}")
        if self.eval_split not in {"test", "dev"}:
            raise ValueError("Evaluation must use the test or dev split.")
        if self.train_depth not in self.depths or min(self.depths) < 1:
            raise ValueError("Depths must be positive and include the training depth.")
        if not set(self.primary_depths).issubset(self.depths):
            raise ValueError("Primary depths must be listed among the evaluated depths.")
        if self.eval_batch < 1 or self.eval_cache_gib <= 0 or self.calibration_batch < 1:
            raise ValueError("Evaluation and calibration batch sizes must be positive.")
        if self.max_length < 16:
            raise ValueError("Maximum length must be at least 16 tokens.")
        if self.stage_limit < 0:
            raise ValueError("Stage limit must be nonnegative.")
        if self.microbatch_tokens and self.microbatch_tokens < self.max_length:
            raise ValueError("Microbatch token budget must fit one maximum-length example.")
        if not math.isfinite(self.auxiliary_depth_weight) or self.auxiliary_depth_weight < 0:
            raise ValueError("Auxiliary loss weight must be finite and nonnegative.")
        if self.auxiliary_depth_weight and self.train_depth <= 2 and self.method != "frozen":
            raise ValueError("Auxiliary depth-2 loss requires a deeper terminal readout.")
        if METHODS[self.method].adapter == "spectral":
            if self.model not in {"ouro", "toy"} or self.train_depth != 4 or self.continuation != "zero":
                raise ValueError("Spectral adapters require Ouro, four training loops and zero continuation.")
            if self.rank < 4 or self.rank % 4:
                raise ValueError("Spectral rank must be a positive multiple of four.")
            if not (0 < self.spectral_warmup and 0 <= self.spectral_ramp
                    and self.spectral_warmup + self.spectral_ramp < 1):
                raise ValueError("Spectral warm-up and ramp must leave a positive hard-routing budget.")
            if not math.isfinite(self.spectral_sigma_lr_scale) or self.spectral_sigma_lr_scale <= 0:
                raise ValueError("Spectral amplitude learning-rate scale must be finite and positive.")
            if self.spectral_history_rank < 1 or self.probe_width < 1:
                raise ValueError("Spectral history rank and probe width must be positive.")
        if self.initial_stage_checkpoint and self.method not in {"looplora_spectral", "spectral_diag"}:
            raise ValueError("Stage seeding is for the joint and diagonal spectral protection comparison.")
        if (not math.isfinite(self.sd_amplitude_lr) or self.sd_amplitude_lr < 0
                or (self.sd_amplitude_lr and self.method != "sd_lora")):
            raise ValueError("SD-LoRA amplitude learning rate must be finite and only applies to SD-LoRA.")
        if self.deferred_evaluation and (self.method == "frozen" or not self.frozen_reference):
            raise ValueError("Deferred evaluation requires a trained method and a frozen reference.")


def configuration_settings(config):
    payload = asdict(config)
    # Preserve the persisted configuration of pre-spectral runs when the new options are inactive.
    for key in ("stage_limit", "auxiliary_depth_weight", "spectral_sigma_lr_scale", "spectral_warmup",
                "spectral_ramp", "spectral_history_rank", "eval_all_stages", "exclude_test_prompt_duplicates",
                "microbatch_tokens", "initial_stage_checkpoint", "sd_amplitude_lr", "deferred_evaluation"):
        if payload[key] == Config.__dataclass_fields__[key].default:
            del payload[key]
    return payload


def write_json(path: Path, payload):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        path_temp = Path(f.name)
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    try:
        path_temp.replace(path)
    finally:
        path_temp.unlink(missing_ok=True)


def write_weights(path: Path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.nbytes
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (list, tuple)):
        return 0
    return sum(tensor_bytes(item) for item in value)


def event(name, **fields):
    print(json.dumps({"event": name, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def dataset_hash(path, chunksize=1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunksize):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + bytes.fromhex(dataset_hash(path)))
    return digest.hexdigest()


def load_rows(manifest_path, task, split, cap=0):
    path = manifest_path.parent / task / (split + ".jsonl")
    result = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            result.append(json.loads(line))
            if cap and len(result) == cap:
                break
    if not result:
        raise ValueError(f"Empty data split: {path}")
    return result


def evaluation_records(config, manifest, task, depth):
    rows = load_rows(manifest, task, config.eval_split)
    if config.eval_split == "dev" and config.exclude_test_prompt_duplicates:
        def normalized_prompt(row):
            return " ".join(unicodedata.normalize("NFKC", row["prompt"]).split())

        excluded = {normalized_prompt(row) for row in load_rows(manifest, task, "test")}
        rows = [row for row in rows if normalized_prompt(row) not in excluded]
        if not rows:
            raise ValueError(f"No development prompts remain after duplicate filtering for {task}.")
    cap = config.eval_cap
    if depth not in config.primary_depths and config.panel_cap:
        cap = min(cap, config.panel_cap) if cap else config.panel_cap
    return [rows[i] for i in panel_indices(rows, cap, config.eval_seed)]


def panel_indices(rows, cap, seed):
    if not cap or len(rows) <= cap:
        return list(range(len(rows)))
    return sorted(range(len(rows)), key=lambda i: hashlib.sha256(
        f'{seed}:{rows[i]["id"]}'.encode()).digest())[:cap]


def generate_batched(backend, rows, config, depth, task):
    tokenizer = backend.tokenizer
    maximum = config.max_new_tokens or EVAL_TOKENS.get(task, 24)
    maximum = min(maximum, config.max_length - 1)
    encoded = [prompt_ids(tokenizer, row["prompt"], config.max_length - maximum) for row in rows]
    if backend.supports_padded_generation:
        by_length = [sorted(range(len(encoded)), key=lambda i: len(encoded[i]))]
    else:
        buckets = defaultdict(list)
        for i, tokens in enumerate(encoded):
            buckets[len(tokens)].append(i)
        by_length = list(buckets.values())
    results = [""] * len(rows)
    cache_bytes = backend.cache_bytes_per_token(depth)
    capacity = int(config.eval_cache_gib * 2**30 / cache_bytes) if cache_bytes else 0
    batch_limit = config.eval_batch
    finished = 0
    started = last_update = time.monotonic()

    def generate(indices):
        length = max(len(encoded[i]) for i in indices)
        ids = [[tokenizer.pad_token_id] * (length - len(encoded[i])) + encoded[i] for i in indices]
        mask = [[0] * (length - len(encoded[i])) + [1] * len(encoded[i]) for i in indices]
        ids, mask = [torch.tensor(x, device=config.device) for x in (ids, mask)]
        if config.model != "huginn":
            return backend.generate(ids, mask, depth, maximum)
        seeds = [int.from_bytes(hashlib.sha256(
            f'{config.eval_seed}:{rows[index]["id"]}'.encode()).digest()[:4], "little")
                 for index in indices]
        return backend.generate(ids, mask, depth, maximum, sample_seeds=seeds)

    for bucket in by_length:
        start = 0
        while start < len(bucket):
            candidates = bucket[start:start + batch_limit]
            largest = max(len(encoded[j]) for j in candidates) + maximum
            size = max(1, capacity // largest) if capacity else len(candidates)
            indices = candidates[:size]
            try:
                generated = generate(indices)
            except torch.OutOfMemoryError:
                if len(indices) == 1 or torch.device(config.device).type != "cuda":
                    raise
                batch_limit = len(indices) // 2
                event("reduced_evaluation_batch", depth=depth, task=task, batch=batch_limit)
                generated = None
            if generated is None:
                torch.cuda.empty_cache()
                continue
            start += len(indices)
            for index, tokens in zip(indices, generated.tolist(), strict=True):
                results[index] = backend.tokenizer.decode(tokens, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)
            finished += len(indices)
            now = time.monotonic()
            if finished < len(rows) and now - last_update >= 60:
                event("generating", task=task, depth=depth, rows=finished, total=len(rows),
                      seconds=round(now - started, 1))
                last_update = now
    return results


def measured_score(task, rows, predictions):
    digest = hashlib.sha256(json.dumps([x["id"] for x in rows], separators=(",", ":")).encode())
    return {"score": score_task(task, predictions, rows), "count": len(rows),
            "ids_sha256": digest.hexdigest()}


@torch.inference_mode()
def evaluate(bank, config, manifest, tasks_by_depth, *, fold=True, journal=None):
    bank.backend.model.eval()
    output = json.loads(journal.read_text(encoding="utf-8")) if journal and journal.is_file() else {}
    bank.set_folded(fold)
    try:
        for depth, tasks in tasks_by_depth.items():
            result = output.setdefault(str(depth), {})
            for task in dict.fromkeys(tasks):
                if task in result:
                    continue
                rows = evaluation_records(config, manifest, task, depth)
                start = time.monotonic()
                predictions = generate_batched(bank.backend, rows, config, depth, task)
                result[task] = measured_score(task, rows, predictions)
                if config.panel_cap and len(rows) > config.panel_cap:
                    panel = panel_indices(rows, config.panel_cap, config.eval_seed)
                    result[task]["panel"] = measured_score(task, [rows[j] for j in panel],
                                                           [predictions[j] for j in panel])
                result[task]["seconds"] = time.monotonic() - start
                event("evaluation", depth=depth, task=task, **result[task])
                if journal:
                    write_json(journal, output)
    finally:
        bank.set_folded(False)
        if torch.device(config.device).type == "cuda":
            torch.cuda.empty_cache()
    return output


def encode_split(backend, path, task, split, cap, max_length):
    rows = load_rows(path, task, split, cap)
    examples = [x for row in rows if (x := encode_pair(backend.tokenizer, row, max_length)) is not None]
    event("encoded", task=task, split=split, rows=len(rows), encoded=len(examples),
          too_long_targets=len(rows) - len(examples))
    return examples


def eval_plan(config, order, stage):
    if stage in (0, len(order)):
        return {depth: order for depth in config.depths}
    acquire_and_next = order[stage - 1:stage + 1]
    return {d: order[:stage + 1] if config.eval_all_stages
            or (config.panel_all_stages and d not in config.primary_depths) else acquire_and_next
            for d in config.depths}


def signature_for_evaluation(config, digest):
    keys = ("model", "eval_seed", "eval_split", "max_length", "max_new_tokens",
            "eval_cap", "panel_cap", "primary_depths", "depths", "eval_batch", "eval_cache_gib", "dtype")
    values = {key: getattr(config, key) for key in keys}
    values["model_revision"] = list(MODEL_REVISIONS.get(config.model, (None, None)))
    values["manifest_sha256"] = digest
    if config.stage_limit:
        values["stage_limit"] = config.stage_limit
    if config.exclude_test_prompt_duplicates and config.eval_split == "dev":
        values["exclude_test_prompt_duplicates"] = True
    return json.loads(json.dumps(values))


def read_frozen_reference(path, expected):
    reference_path = Path(path)
    if not reference_path.is_file():
        return None
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference["meta"]["evaluation"] != expected:
        raise ValueError("Frozen reference does not match this evaluation protocol.")
    return reference["scores"]["0"]


def read_pending_stage(path, done, *, config, evaluation):
    if not path.is_file():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != config or checkpoint["evaluation"] != evaluation:
        raise ValueError("Incompatible configuration or manifest in the pending stage.")
    if checkpoint["done"] <= done:
        return None
    if checkpoint["done"] != done + 1:
        raise ValueError("Pending stage must follow the completed stage.")
    return checkpoint


def read_spectral_reference(config, evaluation):
    checkpoint = torch.load(config.initial_stage_checkpoint, map_location="cpu", weights_only=True)
    source = checkpoint["config"]
    if (checkpoint["done"] != 1 or source["method"] not in {"looplora_spectral", "spectral_diag"}
            or "calibration" not in checkpoint["steps"].get("1", {})):
        raise ValueError("Spectral stage seeding requires a calibrated stage-one checkpoint.")
    if ("1" not in checkpoint["scores"]
            or {str(depth) for depth in config.depths} != checkpoint["scores"]["1"].keys()):
        raise ValueError("Spectral stage seeding requires the first stage to be evaluated.")
    differences = {"method", "strength", "run_dir", "initial_stage_checkpoint"}
    expected = json.loads(json.dumps(configuration_settings(config)))
    source = json.loads(json.dumps(source))
    if ({key: value for key, value in source.items() if key not in differences}
            != {key: value for key, value in expected.items() if key not in differences}
            or checkpoint["evaluation"] != evaluation):
        raise ValueError("Incompatible configuration or evaluation protocol for spectral stage seeding.")
    return checkpoint


def finalize_pending_result(rundir: Path):
    path = rundir / "awaiting_reference.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    meta = result["meta"]
    settings = meta["config"]
    reference = read_frozen_reference(settings["frozen_reference"], meta["evaluation"])
    if reference is None:
        return None
    result["scores"]["0"] = reference
    result["summary"] = summarize_run(result["scores"], meta["order"],
                                      settings["depths"], settings["train_depth"])
    write_json(rundir / "results.json", result)
    path.unlink()
    return result


def run(config: Config):
    rundir = Path(config.run_dir)
    rundir.mkdir(parents=True, exist_ok=True)
    with (rundir / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another worker owns {rundir}.") from error
        return run_locked(config, rundir)


def run_locked(config: Config, rundir: Path):
    config.validate()
    path = Path(config.manifest).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    order = data["orders"][config.order]
    if config.stage_limit:
        if config.stage_limit > len(order):
            raise ValueError("Stage limit exceeds the length of the task order.")
        order = order[:config.stage_limit]
    manifest_sha = dataset_hash(path)
    eval_signature = signature_for_evaluation(config, manifest_sha)
    resume_path = rundir / "checkpoint.pt"
    pending_path = rundir / "trained.pt"
    result_path = rundir / "results.json"
    training_path = rundir / "training.json"
    settings = json.loads(json.dumps(configuration_settings(config)))
    meta = {"config": settings, "evaluation": eval_signature, "order": order,
            "train_model_revision": MODEL_REVISIONS.get(config.model),
            "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "source_sha256": source_hash(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": str(torch.__version__)}
    method = METHODS[config.method]
    if method.recipe is not None:
        meta["method_recipe"] = method.recipe
    if config.initial_stage_checkpoint:
        meta["initial_stage_sha256"] = dataset_hash(Path(config.initial_stage_checkpoint))
    started = rundir / "started.json"
    if started.is_file():
        first = json.loads(started.read_text(encoding="utf-8"))
        if first["config"] != settings or first["evaluation"] != eval_signature:
            raise ValueError("Run directory already holds progress for different data or settings.")
        if first.get("method_recipe") != method.recipe:
            raise ValueError("Run directory already uses a different baseline recipe.")
        if first.get("initial_stage_sha256") != meta.get("initial_stage_sha256"):
            raise ValueError("Run directory uses a different initial stage checkpoint.")
        if first.get("source_sha256") != meta["source_sha256"]:
            meta["initial_source_sha256"] = first.get("source_sha256")
    else:
        write_json(started, meta)
    if result_path.is_file():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if previous["meta"]["config"] != settings or previous["meta"]["evaluation"] != eval_signature:
            raise ValueError("Run directory already holds results for different data or settings.")
        event("already_complete", run=str(rundir))
        return previous
    if config.deferred_evaluation and training_path.is_file():
        training = json.loads(training_path.read_text(encoding="utf-8"))
        if training["meta"]["config"] != settings or training["meta"]["evaluation"] != eval_signature:
            raise ValueError("Incompatible configuration for completed training.")
        event("training_already_complete", run=str(rundir), stage=training["done"])
        return training
    if (rundir / "awaiting_reference.json").is_file():
        previous = json.loads((rundir / "awaiting_reference.json").read_text(encoding="utf-8"))
        if previous["meta"]["config"] != settings or previous["meta"]["evaluation"] != eval_signature:
            raise ValueError("Incompatible configuration for deferred result.")
        result = finalize_pending_result(rundir)
        event("complete" if result else "frozen_reference_pending", run=str(rundir))
        return result
    torch.manual_seed(config.seed)
    if torch.device(config.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    backend = load_backend(config.model, config.device, getattr(torch, config.dtype),
                           cache_dir=config.cache_dir, checkpointing=config.activation_checkpointing,
                           toy_checkpoint=config.toy_checkpoint)
    bank = AdapterBank(backend, method, config.train_depth, config.half_life,
                       config.continuation, config.survival)
    event("ready", model=config.model, method=config.method, device=config.device, order=order, seed=config.seed)
    scores, steps, done = {}, {}, 0
    if resume_path.is_file():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != settings or checkpoint["evaluation"] != eval_signature:
            raise ValueError("Incompatible run configuration or manifest on resume.")
        scores, steps, done = checkpoint["scores"], checkpoint["steps"], checkpoint["done"]
        bank.restore(checkpoint["bank"])
        if config.deferred_evaluation and done and not (rundir / f"stage-{done}.pt").is_file():
            write_weights(rundir / f"stage-{done}.pt", checkpoint)
        event("resumed", stage=done)
    elif config.initial_stage_checkpoint:
        checkpoint = read_spectral_reference(config, eval_signature)
        scores, steps, done = checkpoint["scores"], checkpoint["steps"], checkpoint["done"]
        bank.restore(checkpoint["bank"])
        event("seeded_spectral_stage", stage=done, sha256=meta["initial_stage_sha256"])

    def stage_state(stage):
        return dict(config=settings, evaluation=eval_signature, done=stage, bank=bank.export(),
                    scores=scores, steps=steps)

    def commit_stage(stage):
        payload = stage_state(stage)
        write_weights(resume_path, payload)
        if stage and (config.keep_stages or config.deferred_evaluation):
            write_weights(rundir / f"stage-{stage}.pt", payload)
        write_json(rundir / "progress.json", {"meta": meta, "done": stage, "scores": scores, "steps": steps})

    if done and not resume_path.is_file():
        commit_stage(done)
    if "0" not in scores:
        if config.frozen_reference:
            reference = read_frozen_reference(config.frozen_reference, eval_signature)
            if reference is not None:
                scores["0"] = reference
                commit_stage(done)
            else:
                if config.deferred_evaluation:
                    raise FileNotFoundError(f"Missing frozen reference {config.frozen_reference}.")
                event("frozen_reference_pending", reference=config.frozen_reference)
        else:
            scores["0"] = evaluate(bank, config, path, eval_plan(config, order, 0), fold=False,
                                   journal=rundir / "evaluation-0.json")
            commit_stage(done)
    if config.method == "frozen":
        result = {"meta": meta, "scores": scores, "steps": steps}
        write_json(result_path, result)
        event("complete", run=str(rundir))
        return result

    for i, task in enumerate(order[done:], start=done + 1):
        seed = config.seed * 1009 + i
        torch.manual_seed(seed)
        event("stage", stage=i, task=task)
        pending = read_pending_stage(pending_path, i - 1, config=settings, evaluation=eval_signature)
        if pending is None:
            if torch.device(config.device).type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            train = encode_split(backend, path, task, "train", config.train_cap, config.max_length)
            if method.adapter == "inflora":
                calibration = encode_split(backend, path, task, "calibration", config.calibration_cap,
                                           config.max_length)
                start = time.monotonic()
                covariances, count = activation_covariances(
                    bank, calibration, device=config.device, depth=config.train_depth,
                    micro_batch=config.calibration_batch)
                bank.start_task(config.rank, covariances=covariances)
                del covariances
                ranks = [part.branches[0].a.shape[0] if part.branches else 0 for part in bank.parts()]
                inflora = {"tokens_per_projection": count, "initialize_seconds": time.monotonic() - start,
                           "min_rank": min(ranks), "max_rank": max(ranks)}
            else:
                bank.start_task(config.rank)
            details = train_stage(bank, train, device=config.device, depth=config.train_depth,
                                  seed=seed, micro_batch=config.micro_batch, effective_batch=config.effective_batch,
                                  epochs=config.epochs, learning_rate=config.learning_rate, strength=config.strength,
                                  stage=i, report=lambda row: event("training", stage=i, task=task, **row),
                                  auxiliary_depth_weight=config.auxiliary_depth_weight,
                                  spectral_warmup=config.spectral_warmup, spectral_ramp=config.spectral_ramp,
                                  spectral_sigma_lr_scale=config.spectral_sigma_lr_scale,
                                  microbatch_tokens=config.microbatch_tokens, sd_amplitude_lr=config.sd_amplitude_lr)
            bank.finish_task()
            details["task"] = task
            details["relative_transient_norm"] = bank.temporal_ratio()
            if method.adapter == "inflora":
                from looplora.inflora import energy_threshold

                start = time.monotonic()
                covariances, count = activation_covariances(
                    bank, calibration, device=config.device, depth=config.train_depth,
                    micro_batch=config.calibration_batch)
                threshold = energy_threshold(i, len(order))
                bank.update_inflora_memory(covariances, threshold=threshold)
                del covariances
                inflora.update(memory_tokens_per_projection=count, threshold=threshold,
                               memory_seconds=time.monotonic() - start)
                details["inflora"] = inflora
            elif bank.requires_calibration():
                calibration = encode_split(backend, path, task, "calibration", config.calibration_cap,
                                           config.max_length)
                settings_calibration = dict(device=config.device, depth=config.train_depth, seed=seed + 7,
                                            micro_batch=config.calibration_batch, width=config.probe_width)
                if method.adapter == "spectral":
                    from looplora.spectral_fisher import calibrate_spectral

                    details["calibration"] = calibrate_spectral(
                        bank, calibration, sketch_rank=config.spectral_history_rank, **settings_calibration)
                else:
                    details["calibration"] = calibrate(bank, calibration, **settings_calibration)
            steps[str(i)] = details
            if torch.device(config.device).type == "cuda":
                details["peak_bytes"] = torch.cuda.max_memory_allocated()
            trained = stage_state(i)
            details["adapter_state_tensor_bytes"] = tensor_bytes(trained["bank"])
            if not config.deferred_evaluation:
                write_weights(pending_path, trained)
            event("stage_trained", stage=i, **details)
        else:
            bank.restore(pending["bank"])
            steps[str(i)] = pending["steps"][str(i)]
            event("resuming_stage_evaluation", stage=i, task=task)
        if not config.deferred_evaluation:
            scores[str(i)] = evaluate(bank, config, path, eval_plan(config, order, i),
                                      journal=rundir / f"evaluation-{i}.json")
        commit_stage(i)
        pending_path.unlink(missing_ok=True)
        event("stage_committed", stage=i, task=task)

    if config.deferred_evaluation:
        training = {"meta": meta, "scores": scores, "steps": steps, "done": len(order)}
        write_json(training_path, training)
        event("training_complete", run=str(rundir), stage=len(order))
        return training
    if "0" not in scores:
        reference = read_frozen_reference(config.frozen_reference, eval_signature)
        if reference is None:
            pending = {"meta": meta, "scores": scores, "steps": steps}
            write_json(rundir / "awaiting_reference.json", pending)
            event("awaiting_frozen_reference_after_training", reference=config.frozen_reference)
            return pending
        scores["0"] = reference
    summary = summarize_run(scores, order, config.depths, config.train_depth)
    result = {"meta": meta, "scores": scores, "steps": steps, "summary": summary}
    write_json(result_path, result)
    event("complete", run=str(rundir), summary=summary)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate one continual LoopLoRA run.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--config", type=Path)
    action.add_argument("--finalize-dir", type=Path)
    args = parser.parse_args()
    if args.finalize_dir:
        result = finalize_pending_result(args.finalize_dir)
        event("complete" if result else "no_ready_pending_results", run=str(args.finalize_dir))
        return
    config = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    run(config)


if __name__ == "__main__":
    main()

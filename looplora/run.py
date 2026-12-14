import argparse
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
from looplora.crg_scoring import CRG_TASKS, score_crg_example
from looplora.inflora import energy_threshold
from looplora.metrics import summarize_run
from looplora.scoring import score_task
from looplora.shared_fisher import (DEFAULT_SHARED_FISHER_RANK, DEFAULT_SHARED_READOUTS, calibrate_shared,
                                   validate_shared_readouts)
from looplora.spectral_fisher import DEFAULT_READOUT_DEPTHS, calibrate_spectral, validate_readout_depths
from looplora.training import AdapterBank, METHODS, encode_pair, prompt_ids, train_stage


EVAL_TOKENS = {"C-STANCE": 12, "FOMC": 12, "MeetingBank": 192,
               "Py150": 64, "ScienceQA": 12, "NumGLUE-cm": 24, "NumGLUE-ds": 24, "20Minuten": 128}
EVAL_TOKENS.update({
    "base_conversion": 24, "binary_alternation": 12, "binary_matrix": 160, "caesar_cipher": 96,
    "cryptarithm": 160, "isomorphic_strings": 12, "jugs": 192, "rotate_matrix": 192,
    "string_manipulation": 96, "ab": 128,
})

EVALUATOR_SETTINGS = ("eval_backend", "vllm_gpu_memory_utilization",
                      "vllm_max_num_seqs", "vllm_max_num_batched_tokens")


@dataclass
class Config:
    manifest: str
    run_dir: str
    order: str
    model: str = "ouro"
    method: str = "sd_lora"
    train_depth: int = 4
    depths: tuple[int, ...] = (2, 4)
    primary_depths: tuple[int, ...] = (4,)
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
    spectral_fisher_depths: tuple[int, ...] = DEFAULT_READOUT_DEPTHS
    eval_all_stages: bool = False
    exclude_test_prompt_duplicates: bool = False
    microbatch_tokens: int = 0
    initial_stage_checkpoint: str | None = None
    sd_amplitude_lr: float = 0.
    deferred_evaluation: bool = False
    spectral_gamma: float = 1.
    spectral_route_lr: float = 0.
    residual_rank: int = 2
    residual_warmup: float = .20
    residual_learning_rate: float = 0.
    eval_backend: str = "transformers"
    vllm_gpu_memory_utilization: float = .85
    vllm_max_num_seqs: int = 128
    vllm_max_num_batched_tokens: int = 8192
    full_task_grid: bool = False
    response_budget: float = .02
    response_radius: float = 3.5
    response_coefficient_lr: float = .005
    response_sketch_width: int = 16
    depth_gain_lr: float = 0.
    shared_fisher_readouts: tuple[int, ...] = DEFAULT_SHARED_READOUTS
    shared_fisher_rank: int = DEFAULT_SHARED_FISHER_RANK

    def validate(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown method: {self.method}")
        if self.method in {"lora", "o_lora", "inflora", "inflora_residual", "shared_fisher_lora",
                           "depth_gain_lora", "shared_incremental_lora"} and self.rank < 1:
            raise ValueError("Adapter rank must be positive.")
        if self.method == "o_lora" and (not math.isfinite(self.strength) or self.strength < 0):
            raise ValueError("O-LoRA orthogonality strength must be finite and nonnegative.")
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
        method = METHODS[self.method]
        if self.model == "inkling" and (method.adapter not in {
                "lora", "o_lora", "sd_lora", "inflora", "shared_fisher_lora"
        } or (self.train_depth, tuple(self.depths), tuple(self.primary_depths)) != (3, (3,), (3,))):
            raise ValueError("Inkling uses a supported static adapter and its native three-pass protocol.")
        if (not math.isfinite(self.depth_gain_lr) or self.depth_gain_lr < 0
                or bool(self.depth_gain_lr) != method.depth_gain):
            raise ValueError("Set a positive depth gain learning rate only for the learned increment.")
        if method.adapter == "incremental_lora" and max(self.depths) > self.train_depth:
            raise ValueError("Incremental LoRA evaluates within its trained loop depths.")
        spectral = method.adapter == "spectral"
        profile = method.spectral_routing != "fixed"
        if method.uses_spectral_fisher:
            validate_readout_depths(self.spectral_fisher_depths, self.train_depth)
        elif self.spectral_fisher_depths not in (DEFAULT_READOUT_DEPTHS, list(DEFAULT_READOUT_DEPTHS)):
            raise ValueError("Fisher readout depths only apply to spectral methods with Fisher calibration.")
        if method.uses_shared_fisher:
            validate_shared_readouts(self.shared_fisher_readouts, self.train_depth)
            if (not math.isfinite(self.strength) or self.strength < 0
                    or type(self.shared_fisher_rank) is not int or self.shared_fisher_rank < 1
                    or type(self.probe_width) is not int or self.probe_width < 1):
                raise ValueError("Shared Fisher requires a nonnegative strength and positive integer widths.")
        elif (self.shared_fisher_readouts not in (DEFAULT_SHARED_READOUTS, list(DEFAULT_SHARED_READOUTS))
              or self.shared_fisher_rank != DEFAULT_SHARED_FISHER_RANK):
            raise ValueError("Shared Fisher settings require shared_fisher_lora.")
        if not 0 <= self.spectral_gamma <= 1 or (self.spectral_gamma != 1. and (not spectral or profile)):
            raise ValueError("Spectral gamma must lie in [0, 1] and is only configurable for fixed spectral routing.")
        trainable_route = method.spectral_routing in {"gain", "learned"}
        if (not math.isfinite(self.spectral_route_lr) or self.spectral_route_lr < 0
                or bool(self.spectral_route_lr) != trainable_route):
            raise ValueError("Spectral route learning rate must be positive for gain and learned routing and zero otherwise.")
        if spectral:
            if self.model not in {"ouro", "toy"} or self.train_depth != 4 or self.continuation != "zero":
                raise ValueError("Spectral adapters require Ouro, four training loops and zero continuation.")
            if self.rank < 1 or (not profile and self.rank % 4):
                raise ValueError("Spectral rank must be positive and divisible by four for fixed bands.")
            if profile and self.spectral_ramp:
                raise ValueError("Depth profiles use a zero spectral ramp.")
            if not (0 < self.spectral_warmup and 0 <= self.spectral_ramp
                    and self.spectral_warmup + self.spectral_ramp < 1):
                raise ValueError("Spectral warm-up and ramp must leave a positive spectral training budget.")
            if not math.isfinite(self.spectral_sigma_lr_scale) or self.spectral_sigma_lr_scale <= 0:
                raise ValueError("Spectral amplitude learning-rate scale must be finite and positive.")
            if self.spectral_history_rank < 1 or self.probe_width < 1:
                raise ValueError("Spectral history rank and probe width must be positive.")
        if method.adapter == "inflora_residual":
            if self.model not in {"ouro", "toy"} or self.train_depth < 2:
                raise ValueError("Loop corrections require Ouro or toy and at least two training loops.")
            if type(self.residual_rank) is not int or self.residual_rank < 1:
                raise ValueError("Loop correction rank must be a positive integer.")
            if not 0 < self.residual_warmup < 1:
                raise ValueError("Loop correction warm-up fraction must be between zero and one.")
            if not math.isfinite(self.residual_learning_rate) or self.residual_learning_rate < 0:
                raise ValueError("Loop correction learning rate must be finite and nonnegative.")
        elif (self.residual_rank, self.residual_warmup, self.residual_learning_rate) != (2, .20, 0.):
            raise ValueError("Loop correction settings only apply to inflora_residual.")
        response = (self.response_budget, self.response_radius, self.response_coefficient_lr)
        if method.adapter == "loop_response":
            if (self.model not in {"ouro", "toy"} or self.train_depth != 4 or self.continuation != "zero"
                    or set(self.depths) != {2, 4} or self.calibration_batch < 1
                    or type(self.response_sketch_width) is not int
                    or not 1 <= self.rank <= self.response_sketch_width
                    or not math.isfinite(self.strength) or self.strength < 0
                    or any(not math.isfinite(value) or value <= 0 for value in response)):
                raise ValueError("Response schedules require four loops, ranks fitting the sketch, "
                                 "valid history budgets and depths 2 and 4.")
        elif response != (.02, 3.5, .005) or self.response_sketch_width != 16:
            raise ValueError("Response settings require a loop-response method.")
        if self.initial_stage_checkpoint is not None:
            raise ValueError("Start the run from its own checkpoint or the base model.")
        if (not math.isfinite(self.sd_amplitude_lr) or self.sd_amplitude_lr < 0
                or (self.sd_amplitude_lr and self.method != "sd_lora")):
            raise ValueError("SD-LoRA amplitude learning rate must be finite and only applies to SD-LoRA.")
        if self.deferred_evaluation and (self.method == "frozen" or not self.frozen_reference):
            raise ValueError("Deferred evaluation requires a trained method and a frozen reference.")
        if self.eval_backend not in {"transformers", "vllm"}:
            raise ValueError("Evaluation backend must be transformers or vllm.")
        if self.eval_backend == "vllm":
            if self.model not in {"ouro", "inkling"} or self.device not in {"cuda", "cuda:0"} or not self.deferred_evaluation:
                raise ValueError("vLLM evaluation requires a supported recurrent model and deferred CUDA evaluation.")
            if not 0. < self.vllm_gpu_memory_utilization < 1.:
                raise ValueError("vLLM GPU memory utilization must be between zero and one.")
            if (type(self.vllm_max_num_seqs) is not int or self.vllm_max_num_seqs < 1
                    or type(self.vllm_max_num_batched_tokens) is not int
                    or self.vllm_max_num_batched_tokens < self.vllm_max_num_seqs):
                raise ValueError("vLLM batch token budget must accommodate the positive sequence limit.")


def configuration_recipe(config):
    payload = asdict(config)
    if METHODS[config.method].uses_shared_fisher:
        payload = {key: value for key, value in payload.items() if not key.startswith("spectral_")}
    else:
        del payload["shared_fisher_readouts"], payload["shared_fisher_rank"]
    if tuple(config.spectral_fisher_depths) == DEFAULT_READOUT_DEPTHS:
        payload.pop("spectral_fisher_depths", None)
    if config.spectral_gamma == 1.:
        payload.pop("spectral_gamma", None)
    if config.spectral_route_lr == 0.:
        payload.pop("spectral_route_lr", None)
    if not config.depth_gain_lr:
        del payload["depth_gain_lr"]
    if config.method != "inflora_residual":
        for key in ("residual_rank", "residual_warmup", "residual_learning_rate"):
            del payload[key]
    if METHODS[config.method].adapter != "loop_response":
        for key in ("response_budget", "response_radius", "response_coefficient_lr", "response_sketch_width"):
            del payload[key]
    if not config.full_task_grid:
        del payload["full_task_grid"]
    if config.eval_backend == "transformers":
        for key in EVALUATOR_SETTINGS:
            del payload[key]
    return payload


def configuration_settings(config):
    payload = configuration_recipe(config)
    # Match the field layout of the archived stage checkpoints.
    for key in ("stage_limit", "auxiliary_depth_weight", "spectral_sigma_lr_scale", "spectral_warmup",
                "spectral_ramp", "spectral_history_rank", "eval_all_stages", "exclude_test_prompt_duplicates",
                "microbatch_tokens", "initial_stage_checkpoint", "sd_amplitude_lr", "deferred_evaluation"):
        if key in payload and payload[key] == Config.__dataclass_fields__[key].default:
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


def verify_split_hash(manifest_path, manifest, task, split):
    metadata = manifest.get("tasks", {}).get(task, {}).get("splits", {})
    expected = metadata.get(split, {}).get("sha256")
    if expected is not None:
        path = manifest_path.parent / task / f"{split}.jsonl"
        if dataset_hash(path) != expected:
            raise ValueError(f"Split file differs from its manifest: {path}.")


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


def normalized_prompt(row):
    return " ".join(unicodedata.normalize("NFKC", row["prompt"]).split())

def evaluation_records(config, manifest, task, depth):
    rows = load_rows(manifest, task, config.eval_split)
    if config.eval_split == "dev" and config.exclude_test_prompt_duplicates:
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
    by_length = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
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
        return backend.generate(ids, mask, depth, maximum)

    start = 0
    while start < len(by_length):
        candidates = by_length[start:start + batch_limit]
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
            results[index] = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        finished += len(indices)
        now = time.monotonic()
        if finished < len(rows) and now - last_update >= 60:
            event("generating", task=task, depth=depth, rows=finished, total=len(rows),
                  seconds=round(now - started, 1))
            last_update = now
    return results


def measured_score(task, rows, predictions, *, outcomes=None):
    digest = hashlib.sha256(json.dumps([x["id"] for x in rows], separators=(",", ":")).encode())
    if task in CRG_TASKS:
        if outcomes is None:
            outcomes = [score_crg_example(task, pred, row) for pred, row in zip(predictions, rows, strict=True)]
        correct = sum(was_correct for _, was_correct in outcomes)
        return {"score": correct / len(rows), "count": len(rows), "ids_sha256": digest.hexdigest(),
                "correct": correct, "format_valid": sum(valid for valid, _ in outcomes)}
    return {"score": score_task(task, predictions, rows), "count": len(rows),
            "ids_sha256": digest.hexdigest()}


def evaluate_scores(config, manifest, tasks_by_depth, predict, *, journal=None, prediction_dir=None):
    output = json.loads(journal.read_text(encoding="utf-8")) if journal and journal.is_file() else {}
    for depth, tasks in tasks_by_depth.items():
        result = output.setdefault(str(depth), {})
        for task in dict.fromkeys(tasks):
            if task in result:
                continue
            rows = evaluation_records(config, manifest, task, depth)
            start = time.monotonic()
            predictions = predict(rows, depth, task)
            if prediction_dir is not None:
                predictions, reasons = predictions
                details = [{"id": row["id"], "prediction": pred, "finish_reason": reason}
                           for row, pred, reason in zip(rows, predictions, reasons, strict=True)]
                outcomes = None
                if task in CRG_TASKS:
                    outcomes = [score_crg_example(task, pred, row) for pred, row in zip(predictions, rows, strict=True)]
                    for detail, (valid, correct) in zip(details, outcomes, strict=True):
                        detail.update(format_valid=valid, correct=correct)
                prediction_dir.mkdir(parents=True, exist_ok=True)
                path = prediction_dir / f"{task}.json"
                write_json(path, details)
                result[task] = measured_score(task, rows, predictions, outcomes=outcomes)
                result[task]["predictions_sha256"] = dataset_hash(path)
            else:
                result[task] = measured_score(task, rows, predictions)
            if config.panel_cap and len(rows) > config.panel_cap:
                panel = panel_indices(rows, config.panel_cap, config.eval_seed)
                result[task]["panel"] = measured_score(task, [rows[j] for j in panel],
                                                       [predictions[j] for j in panel])
            result[task]["seconds"] = time.monotonic() - start
            event("evaluation", depth=depth, task=task, **result[task])
            if journal:
                write_json(journal, output)
    return output


@torch.inference_mode()
def evaluate(bank, config, manifest, tasks_by_depth, *, fold=True, journal=None):
    bank.backend.model.eval()
    bank.set_folded(fold)
    try:
        def predict(rows, depth, task):
            return generate_batched(bank.backend, rows, config, depth, task)

        return evaluate_scores(config, manifest, tasks_by_depth, predict, journal=journal)
    finally:
        bank.set_folded(False)
        if torch.device(config.device).type == "cuda":
            torch.cuda.empty_cache()


def encode_split(backend, path, task, split, cap, max_length):
    rows = load_rows(path, task, split, cap)
    examples = [x for row in rows if (x := encode_pair(backend.tokenizer, row, max_length)) is not None]
    event("encoded", task=task, split=split, rows=len(rows), encoded=len(examples),
          too_long_targets=len(rows) - len(examples))
    return examples


def eval_plan(config, order, stage):
    if config.full_task_grid or stage in (0, len(order)):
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


def read_frozen_reference(path, expected, *, backend="transformers"):
    reference_path = Path(path)
    if not reference_path.is_file():
        return None
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference["meta"]["evaluation"] != expected:
        raise ValueError("Frozen reference does not match this evaluation protocol.")
    reference_backend = reference["meta"].get("evaluator", {}).get("backend", "transformers")
    if reference_backend != backend:
        raise ValueError(f"Use a frozen reference generated with the {backend} evaluator.")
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
    if (rundir / "replay.json").exists():
        raise ValueError(f"Use a separate output directory for training: {rundir}.")
    config.validate()
    path = Path(config.manifest).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    order = data["orders"][config.order]
    total_tasks = len(order)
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
    started = rundir / "started.json"
    if started.is_file():
        first = json.loads(started.read_text(encoding="utf-8"))
        if first["config"] != settings or first["evaluation"] != eval_signature:
            raise ValueError("Run directory already holds progress for different data or settings.")
        if first.get("method_recipe") != method.recipe:
            raise ValueError("Run directory already uses a different baseline recipe.")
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
        if (config.keep_stages or config.deferred_evaluation) and done and not (rundir / f"stage-{done}.pt").is_file():
            write_weights(rundir / f"stage-{done}.pt", checkpoint)
        event("resumed", stage=done)

    def stage_state(stage):
        return dict(config=settings, evaluation=eval_signature, done=stage, bank=bank.export(),
                    scores=scores, steps=steps)

    def commit_stage(stage):
        payload = stage_state(stage)
        write_weights(resume_path, payload)
        if stage and (config.keep_stages or config.deferred_evaluation):
            write_weights(rundir / f"stage-{stage}.pt", payload)
        write_json(rundir / "progress.json", {"meta": meta, "done": stage, "scores": scores, "steps": steps})

    if "0" not in scores:
        if config.frozen_reference:
            reference = read_frozen_reference(config.frozen_reference, eval_signature, backend=config.eval_backend)
            if reference is None:
                raise FileNotFoundError(f"Missing frozen reference {config.frozen_reference}.")
            scores["0"] = reference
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
            verify_split_hash(path, data, task, "train")
            train = encode_split(backend, path, task, "train", config.train_cap, config.max_length)
            response_calibration = None
            if method.uses_inflora:
                verify_split_hash(path, data, task, "calibration")
                calibration = encode_split(backend, path, task, "calibration", config.calibration_cap,
                                           config.max_length)
                collection = {"device": config.device, "depth": config.train_depth,
                              "micro_batch": config.calibration_batch}
                start = time.monotonic()
                covariances, count = bank.collect_inflora(calibration, **collection)
                bank.start_task(config.rank, covariances=covariances)
                del covariances
                ranks = [part.active_rank for part in bank.inflora_projections.values()]
                inflora = {"initialize_tokens": count, "initialize_seconds": time.monotonic() - start,
                           "min_rank": min(ranks), "max_rank": max(ranks),
                           "zero_rank_projections": ranks.count(0)}
            elif method.adapter == "loop_response":
                from looplora.loop_response_calibration import calibrate_response, initialize_response_atoms

                verify_split_hash(path, data, task, "calibration")
                calibration = encode_split(backend, path, task, "calibration", config.calibration_cap,
                                           config.max_length)
                response_calibration = dict(width=config.response_sketch_width, device=config.device,
                                            depth=config.train_depth, micro_batch=config.calibration_batch,
                                            microbatch_tokens=config.microbatch_tokens)
                directions, initialization = initialize_response_atoms(
                    bank, calibration, rank=config.rank, seed=seed + 1,
                    auxiliary_depth_weight=config.auxiliary_depth_weight, **response_calibration)
                bank.start_task(config.rank, directions=directions)
            else:
                bank.start_task(config.rank)
            residual_options = {}
            if method.adapter == "inflora_residual":
                residual_options = dict(residual_calibration=calibration,
                                        residual_calibration_batch=config.calibration_batch,
                                        residual_rank=config.residual_rank, residual_warmup=config.residual_warmup,
                                        residual_learning_rate=config.residual_learning_rate)
            details = train_stage(bank, train, device=config.device, depth=config.train_depth,
                                  seed=seed, micro_batch=config.micro_batch, effective_batch=config.effective_batch,
                                  epochs=config.epochs, learning_rate=config.learning_rate, strength=config.strength,
                                  stage=i, report=lambda row: event("training", stage=i, task=task, **row),
                                  auxiliary_depth_weight=config.auxiliary_depth_weight,
                                  spectral_warmup=config.spectral_warmup, spectral_ramp=config.spectral_ramp,
                                  spectral_sigma_lr_scale=config.spectral_sigma_lr_scale,
                                  microbatch_tokens=config.microbatch_tokens, sd_amplitude_lr=config.sd_amplitude_lr,
                                  spectral_gamma=config.spectral_gamma, spectral_route_lr=config.spectral_route_lr,
                                  response_budget=config.response_budget, response_radius=config.response_radius,
                                  response_coefficient_lr=config.response_coefficient_lr,
                                  depth_gain_lr=config.depth_gain_lr,
                                  **residual_options)
            bank.finish_task(spectral_gamma=config.spectral_gamma)
            details["task"] = task
            if task in CRG_TASKS:
                details["train_examples"] = len(train)
            if method.uses_inflora:
                start = time.monotonic()
                covariances, count = bank.collect_inflora(calibration, **collection)
                threshold = energy_threshold(i, total_tasks)
                bank.update_inflora_memory(covariances, threshold)
                del covariances
                available = []
                for name, part in bank.inflora_projections.items():
                    memory = part.subspace
                    stored = memory.vectors.shape[1]
                    available.append(stored if memory.mode == "retain" else bank.layers[name].base.in_features - stored)
                inflora.update(memory_tokens=count, memory_seconds=time.monotonic() - start,
                               threshold=threshold, min_available_rank=min(available),
                               max_available_rank=max(available))
                details["inflora"] = inflora
            elif response_calibration is not None:
                memory, calibration_stats = calibrate_response(
                    bank, calibration, seed=seed + 7, **response_calibration)
                for part, sketch in zip(bank.parts(), memory, strict=True):
                    part.history.append(sketch)
                details["response_initialization"] = initialization
                details["response_calibration"] = calibration_stats
            elif bank.requires_calibration() and (config.strength or method.uses_spectral_fisher):
                verify_split_hash(path, data, task, "calibration")
                calibration = encode_split(backend, path, task, "calibration", config.calibration_cap,
                                           config.max_length)
                if method.uses_shared_fisher:
                    calibrate = calibrate_shared
                    sketch_rank, readouts = config.shared_fisher_rank, config.shared_fisher_readouts
                else:
                    calibrate = calibrate_spectral
                    sketch_rank, readouts = config.spectral_history_rank, config.spectral_fisher_depths
                details["calibration"] = calibrate(
                    bank, calibration, device=config.device, depth=config.train_depth, seed=seed + 7,
                    micro_batch=config.calibration_batch, width=config.probe_width,
                    sketch_rank=sketch_rank, readout_depths=readouts)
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
    summary = summarize_run(scores, order, config.depths, config.train_depth)
    result = {"meta": meta, "scores": scores, "steps": steps, "summary": summary}
    write_json(result_path, result)
    event("complete", run=str(rundir), summary=summary)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate one continual LoopLoRA run.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    run(config)


if __name__ == "__main__":
    main()

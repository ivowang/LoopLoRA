"""Replay Inkling training canaries on one GPU and compare both stages byte for byte."""

import argparse
from dataclasses import replace
from pathlib import Path
import random
from time import monotonic
from unittest.mock import patch

import torch

from looplora import prompt_train
from looplora.deferred import _read_json
from looplora.prompt_runtime import PromptConfig
from looplora.reproduce import require_digest, write_if_unset
from looplora.run import dataset_hash, event, load_rows, verify_split_hash, write_json
from looplora.shared_fisher import calibrate_shared
from looplora.training import (AdapterBank, METHODS, batch_groups, encode_pair, microbatches,
                               pack_examples, readout_losses)
from . import inkling, inkling_storage, packed_experts
from .inkling_storage import load_packed, state_digest, tensor_record


BASE, REFERENCE = inkling.BASE, inkling.PREFLIGHT
ROOTS = {"trace": inkling.OUTPUT, "crg": BASE.OUTPUT}
RUNTIME_KEYS = {"seconds", "peak_bytes", "initialize_seconds", "memory_seconds", "calibration_seconds"}


def without_runtime(value):
    if isinstance(value, dict):
        return {k: without_runtime(v) for k, v in value.items() if k not in RUNTIME_KEYS}
    if isinstance(value, list):
        return [without_runtime(v) for v in value]
    return value


def bank_records(value):
    if isinstance(value, torch.Tensor):
        return ["tensor", tensor_record(value)]
    if isinstance(value, dict):
        return ["dict", [[k, bank_records(v)] for k, v in value.items()]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [bank_records(v) for v in value]]
    return value


def checkpoint_digest(checkpoint, directory, stage):
    """Include optimizer diagnostics, step history, routing, memories and every adapter bit."""
    record = dict(checkpoint)
    if record["done"] != stage or set(record["steps"]) != {str(i) for i in range(1, stage + 1)}:
        raise ValueError("Unexpected stage or partial training history.")
    if "identity" in record:
        identity = dict(record["identity"])
        prompt = dict(identity["config"])
        config = dict(prompt["training"])
        record["identity"] = identity | {"config": prompt | {"training": config}}
    else:
        record["config"] = config = dict(record["config"])
    if config.pop("run_dir") != str(directory):
        raise ValueError("Unexpected training directory.")
    record["steps"] = without_runtime(record["steps"])
    record["bank"] = bank_records(record["bank"])
    return state_digest(record)


def provenance():
    files = (Path(__file__), Path(inkling_storage.__file__), Path(packed_experts.__file__))
    studies = {}
    for bench, root in ROOTS.items():
        study = inkling if bench == "trace" else BASE
        receipt = study.prepared(root)
        study.check_preflight(root, receipt)
        studies[bench] = {"preparation": dataset_hash(root / "preparation.json"),
                          "preflight": dataset_hash(root / "preflight/receipt.json"),
                          "source": receipt["source_sha256"]}
    return {"files": {p.name: dataset_hash(p) for p in files}, "studies": studies,
            "official_state": inkling_storage.STATE_SHA256}


def config_for(bench, arm):
    """Derive the two-stage reference from the sealed terminal-CE formal configuration."""
    root = ROOTS[bench]
    setting = inkling.recipe(root, arm) if bench == "trace" else BASE.recipe(root, bench, arm)
    prompt = isinstance(setting, PromptConfig)
    cfg = setting.training if prompt else setting
    path = BASE.config_path(root / "preflight", bench, arm)
    cfg = replace(cfg, run_dir=str(path.parent), frozen_reference=str(path.parent.parent / "frozen-reference.json"),
                  eval_split="dev", eval_cap=2, train_cap=32, calibration_cap=2, stage_limit=2, epochs=1)
    expected = replace(setting, training=cfg, tap_token_cap=512) if prompt else cfg
    expected.validate()
    if (cfg.auxiliary_depth_weight != 0 or cfg.train_depth != 3 or cfg.initial_stage_checkpoint
            or not cfg.activation_checkpointing or not path.is_file()):
        raise ValueError(f"Unexpected Inkling training canary at {path}.")
    write_if_unset(path, BASE.settings_payload(expected))
    return REFERENCE.geometry(root / "preflight", bench, arm)[1]


def restore(backend, original):
    for parent, attribute, weight in original:
        setattr(parent, attribute, weight)
    backend.model.requires_grad_(False).eval()


def gradient_records(named_parameters):
    active = {name: p for name, p in named_parameters if p.requires_grad}
    if not active or any(p.grad is None for p in active.values()):
        raise ValueError("Missing gradients for trainable parameters.")
    REFERENCE.check_gradients(active.values())
    return {name: tensor_record(p.grad) for name, p in active.items()}


def long_sequences(backend, original):
    """The same rank-32 backward, six Fisher probes and 32-token prompt as the original preflight."""
    ours = config_for("trace", "ours-rank32")
    prompt = config_for("trace", "hide-prompt")
    manifest = Path(ours.manifest)
    verify_split_hash(manifest, _read_json(manifest), "MeetingBank", "train")
    pairs = (encode_pair(backend.tokenizer, row, ours.max_length)
             for row in load_rows(manifest, "MeetingBank", "train", 1000))
    item = max((p for p in pairs if p is not None), key=lambda p: (len(p.ids), len(p.target_ids)))
    batch = pack_examples([item], backend.tokenizer.pad_token_id, ours.device)
    torch.cuda.reset_peak_memory_stats()
    try:
        bank = AdapterBank(backend, METHODS[ours.method], BASE.DEPTH, ours.half_life, ours.continuation, ours.survival)
        torch.manual_seed(ours.seed)
        bank.start_task(ours.rank)
        backend.model.train()
        main, auxiliary = readout_losses(backend, batch, BASE.DEPTH, ours.auxiliary_depth_weight)
        if auxiliary is not None:
            raise ValueError("Unexpected auxiliary loss.")
        main.backward()
        detail = {"loss": main.item(), "gradients": gradient_records(backend.model.named_parameters())}
        if len(detail["gradients"]) != 2 * len(original):
            raise ValueError("Each recurrent Q/V projection must have gradients for both factors.")
        bank.finish_task()
        del main
        calibration = calibrate_shared(bank, [item], device=ours.device, depth=BASE.DEPTH, seed=ours.seed,
                                       micro_batch=1, width=ours.probe_width, sketch_rank=ours.shared_fisher_rank,
                                       readout_depths=ours.shared_fisher_readouts)
        detail["sketches"] = [tensor_record(p.history[-1]) for p in bank.parts()]
        del bank
    finally:
        restore(backend, original)
    embedding, head = backend.model.get_input_embeddings(), backend.model.lm_head
    bank = prompt_train.bank_for(prompt, head.in_features, head.out_features, device=ours.device)
    bank.begin_stage(seed=ours.seed, embedding_std=embedding.weight.detach().float().square().mean().sqrt().item())
    backend.model.train()
    main, auxiliary, contrastive = prompt_train.stage_losses(backend, bank, batch, [item], prompt)
    (main + ours.auxiliary_depth_weight * auxiliary + contrastive).backward()
    detail["prompt_loss"] = main.item()
    REFERENCE.check_gradients([bank.current_prompt])
    detail["prompt_gradients"] = gradient_records(bank.named_parameters())
    backend.model.eval()
    actual = {"text_tokens": len(item.ids), "prompt_tokens": len(item.ids) + prompt.length,
              "target_tokens": len(item.target_ids), "fisher": calibration, "peak_bytes": [torch.cuda.max_memory_allocated()]}
    expected = _read_json(ROOTS["trace"] / "preflight/receipt.json")["long_sequences"]
    if state_digest(without_runtime(actual)) != state_digest(without_runtime(expected)):
        raise ValueError(f"Long-sequence Fisher readouts changed on one GPU {actual!r}.")
    return actual, detail


def heaviest_targets(examples, cfg, stage, prefix_length):
    """Replay the training sampler. Peak vocabulary logits depend on the number of labels."""
    rng = random.Random(cfg.seed * 1009 + stage)
    best, info = [], {"target_tokens": 0}
    for epoch in range(1, cfg.epochs + 1):
        for group in batch_groups(examples, cfg.effective_batch, rng):
            args = group, cfg.micro_batch, cfg.microbatch_tokens
            batches = prompt_train.split_prompt_batch(*args, prefix_length) if prefix_length else microbatches(*args)
            for subset in batches:
                targets = sum(len(e.target_ids) for e in subset)
                if targets > info["target_tokens"]:
                    best = subset
                    info = {"epoch": epoch, "target_tokens": targets, "samples": len(subset),
                            "padded_tokens": len(subset) * (max(len(e.ids) for e in subset) + prefix_length),
                            "effective_tokens": sum(len(e.target_ids) for e in group)}
    return best, info


def vocabulary_stress(backend, original, arm):
    """Backward on real target-heavy ScienceQA microbatches, without an optimizer step."""
    setting = inkling.recipe(ROOTS["trace"], arm)
    prompt = isinstance(setting, PromptConfig)
    cfg = setting.training if prompt else setting
    manifest = Path(cfg.manifest)
    stage = list(inkling.ORDER).index("ScienceQA") + 1
    verify_split_hash(manifest, _read_json(manifest), "ScienceQA", "train")
    items = [encode_pair(backend.tokenizer, row, cfg.max_length)
             for row in load_rows(manifest, "ScienceQA", "train", cfg.train_cap)]
    subset, info = heaviest_targets([item for item in items if item is not None], cfg, stage,
                                    setting.length if prompt else 0)
    if info["target_tokens"] != (1707 if prompt else 1781):
        raise ValueError(f"Unexpected target-heavy microbatch at {arm} {info}.")
    seed = cfg.seed * 1009 + stage
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    backend.model.train()
    batch = pack_examples(subset, backend.tokenizer.pad_token_id, cfg.device)
    try:
        if prompt:
            embedding, head = backend.model.get_input_embeddings(), backend.model.lm_head
            bank = prompt_train.bank_for(setting, head.in_features, head.out_features, device=cfg.device)
            bank.begin_stage(seed=seed, embedding_std=embedding.weight.detach().float().square().mean().sqrt().item())
            main, _, contrastive = prompt_train.stage_losses(backend, bank, batch, subset, setting)
            loss = main / info["effective_tokens"] + contrastive * (len(subset) / cfg.effective_batch)
            parameters = bank.named_parameters()
        else:
            bank = AdapterBank(backend, METHODS[cfg.method], cfg.train_depth, cfg.half_life,
                               cfg.continuation, cfg.survival)
            bank.start_task(cfg.rank)
            main, _ = readout_losses(backend, batch, cfg.train_depth, cfg.auxiliary_depth_weight)
            loss = main / info["effective_tokens"]
            parameters = backend.model.named_parameters()
        loss.backward()
        return {**info, "loss": loss.item(), "gradients": state_digest(gradient_records(parameters)),
                "peak_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved()}
    finally:
        restore(backend, original)


def train_with_backend(backend, setting):
    if isinstance(setting, PromptConfig):
        with patch.object(prompt_train, "load_backend", return_value=backend):
            return prompt_train.train_prompt_run(setting)
    with patch.object(REFERENCE.training, "load_backend", return_value=backend):
        return REFERENCE.training.run(setting)


def check_stages(bench, arm, work):
    folder = ROOTS[bench] / "preflight" / bench / arm
    proof = _read_json(ROOTS[bench] / "preflight/receipt.json")["methods"][arm][bench]
    stages = {}
    for stage in (1, 2):
        file = f"stage-{stage}.pt"
        path = require_digest(folder / file, proof["checkpoints"][str(stage)])
        expected = checkpoint_digest(REFERENCE.load(path), folder, stage)
        trial = work / bench / arm
        observed = checkpoint_digest(REFERENCE.load(trial / file), trial, stage)
        if expected != observed:
            raise ValueError(f"Byte mismatch for {bench}/{arm} stage {stage}, {expected} vs {observed}.")
        stages[str(stage)] = {"reference": proof["checkpoints"][str(stage)],
                              "replay": dataset_hash(trial / file), "content": expected}
    return stages


def replay(backend, original, bench, arm, work):
    start = monotonic()
    setting = config_for(bench, arm)
    folder = work / bench / arm
    folder.mkdir(parents=True)
    prompt = isinstance(setting, PromptConfig)
    training = replace(setting.training if prompt else setting, run_dir=str(folder))
    setting = replace(setting, training=training) if prompt else training
    write_if_unset(folder / "config.json", BASE.settings_payload(setting))
    torch.cuda.reset_peak_memory_stats()
    try:
        train_with_backend(backend, setting)
        torch.cuda.synchronize()
    finally:
        restore(backend, original)
    return {"seconds": monotonic() - start, "peak_bytes": torch.cuda.max_memory_allocated(),
            "stages": check_stages(bench, arm, work)}


def run(cache, work):
    receipt = {"provenance": provenance(), "status": "incomplete", "methods": {}}
    work.mkdir(parents=True)
    path = work / "receipt.json"
    write_json(path, receipt)
    backend, receipt["weights"] = load_packed(BASE.MODEL_SNAPSHOT, cache, "cuda", torch.bfloat16, checkpointing=True)
    original = [(t.parent, t.attribute, getattr(t.parent, t.attribute)) for t in backend.targets()]
    receipt["long_sequences"], receipt["single_gpu_diagnostics"] = long_sequences(backend, original)
    receipt["scienceqa"] = {arm: vocabulary_stress(backend, original, arm) for arm in ("ours-rank32", "hide-prompt")}
    write_json(path, receipt)
    for arm in BASE.ARMS:
        for bench in ROOTS:
            key = f"{bench}/{arm}"
            result = replay(backend, original, bench, arm, work)
            receipt["methods"][key] = result
            write_json(path, receipt)
            event("storage_replay_verified", run=key, seconds=result["seconds"], peak=result["peak_bytes"])
    if provenance() != receipt["provenance"]:
        raise ValueError("The study or storage implementation changed during the replay.")
    receipt["status"] = "passed"
    write_json(path, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache.resolve(), args.work.resolve())

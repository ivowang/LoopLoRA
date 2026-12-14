"""Train task-sequential prompt banks with a frozen recurrent backbone."""

from dataclasses import asdict, dataclass
import fcntl
import json
import math
from pathlib import Path
import random
import subprocess
import time

import torch
from torch import Tensor
from torch.nn import functional as F

from looplora.backends import MODEL_REVISIONS, load_backend
from looplora.coda_prompt import CodaPrompt
from looplora.hide_prompt import HiDePrompt
from looplora.prompt_runtime import causal_targets, last_source_indices, prefix_readouts, query_ids, source_queries
from looplora.run import dataset_hash, event, load_rows, source_hash, tensor_bytes, verify_split_hash, write_json, write_weights
from looplora.training import Encoded, batch_groups, encode_pair, pack_examples


@dataclass
class PromptExample(Encoded):
    query: Tensor | None = None


def run_order(config):
    path = Path(config.manifest).resolve()
    manifest = json.loads(path.read_bytes())
    order = manifest["orders"][config.order]
    if config.stage_limit:
        if config.stage_limit > len(order):
            raise ValueError("The shortened prompt stream exceeds the original task count.")
        order = order[:config.stage_limit]
    if not order or len(order) != len(set(order)):
        raise ValueError("The prompt run requires a distinct, nonempty task sequence.")
    return path, manifest, order


def checkpoint_identity(config):
    train = config.training
    return {"config": json.loads(json.dumps(asdict(config))),
            "model_revision": list(MODEL_REVISIONS[train.model]),
            "manifest_sha256": dataset_hash(Path(train.manifest)),
            "source_sha256": source_hash()}


def bank_for(config, width, vocab, *, state=None, device):
    geometry = {"hidden_size": width, "length": config.length}
    if config.method == "hide-prompt":
        kind = HiDePrompt
        geometry.update(vocab_size=vocab, head_rank=config.head_rank, momentum=config.momentum)
    else:
        kind = CodaPrompt
        geometry["components"] = config.components
    return kind(**geometry).to(device) if state is None else kind.from_state(state, **geometry, device=device)


def read_checkpoint(path, stage, identity):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("done") != stage or checkpoint.get("identity") != identity:
        raise ValueError(f"Incompatible prompt stage checkpoint in {path}.")
    return checkpoint


def verify_bank_stage(config, bank, stage):
    restored_stage = bank.stage_count if config.method == "hide-prompt" else bank.stage
    if restored_stage != stage:
        raise ValueError(f"The prompt bank has {restored_stage} stages, expected {stage}.")


def load_prompt_examples(backend, path, manifest, task, split, cap, max_length):
    verify_split_hash(path, manifest, task, split)
    rows = load_rows(path, task, split, cap)
    sources, examples = [], []
    for row in rows:
        item = encode_pair(backend.tokenizer, row, max_length)
        if item is not None:
            sources.append(query_ids(backend.tokenizer, row["prompt"], max_length))
            examples.append(PromptExample(item.ids, item.target_ids))
    if not examples:
        raise ValueError(f"No viable prompt training examples for {task}/{split}.")
    event("encoded", task=task, split=split, rows=len(rows), encoded=len(examples),
          too_long_targets=len(rows) - len(examples))
    return examples, sources


def query_batches(backend, sources, config):
    return source_queries(backend, sources, depth=config.train_depth, micro_batch=config.micro_batch,
                          device=config.device,
                          token_budget=config.microbatch_tokens or config.micro_batch * config.max_length)


def split_prompt_batch(examples, batch_size, token_budget, prefix_length):
    start = 0
    while start < len(examples):
        end, longest = start, 0
        for index in range(start, min(start + batch_size, len(examples))):
            longest = max(longest, len(examples[index].ids) + prefix_length)
            if token_budget and longest * (index - start + 1) > token_budget:
                break
            end = index + 1
        if end == start:
            raise ValueError("Soft prefix and text exceed the microbatch token budget.")
        yield examples[start:end]
        start = end


def project(backend, bank, features):
    if isinstance(bank, HiDePrompt):
        return bank.project(features, backend.model.lm_head, postprocess_logits=backend.postprocess_logits)
    return backend.project(features)


def stage_losses(backend, bank, batch, subset, config):
    train = config.training
    if config.method == "hide-prompt":
        prefix = bank.train_prompt(len(subset))
    else:
        prefix = bank(torch.stack([item.query for item in subset]).to(train.device))
    depths = (train.train_depth, 2) if train.auxiliary_depth_weight else (train.train_depth,)
    states = prefix_readouts(backend, batch, prefix, depths)
    losses = []
    for hidden in states:
        features, gold = causal_targets(hidden, batch.labels, config.length)
        losses.append(F.cross_entropy(project(backend, bank, features).float(), gold, reduction="sum"))
    auxiliary = losses[1] if len(losses) == 2 else losses[0].new_zeros(())
    contrastive = losses[0].new_zeros(())
    if config.method == "hide-prompt" and config.contrastive_weight:
        terminal = states[0]
        rows = torch.arange(len(subset), device=terminal.device)
        reading = terminal[rows, last_source_indices(batch.labels, config.length)]
        contrastive = config.contrastive_weight * bank.contrastive(reading)
    return losses[0], auxiliary, contrastive


def fit_stage(backend, bank, examples, config, stage, task, seed):
    train = config.training
    backend.model.train()
    parameters = [parameter for parameter in bank.parameters() if parameter.requires_grad]
    groups = [{"params": parameters}]
    if config.method == "hide-prompt":
        head = tuple(bank.head_parameters())
        head_ids = {id(parameter) for parameter in head}
        groups = [{"params": [parameter for parameter in parameters if id(parameter) not in head_ids]},
                  {"params": head, "lr": config.head_learning_rate}]
    optimizer = torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=0.,
                                  fused=torch.device(train.device).type == "cuda")
    total_updates = train.epochs * math.ceil(len(examples) / train.effective_batch)
    schedule = None
    if config.method == "coda-prompt":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates)
    rng = random.Random(seed)
    start = time.monotonic()
    sum_main, sum_aux, sum_regularizer = 0., 0., 0.
    updates, tokens, padded_tokens, clipped = 0, 0, 0, 0
    for epoch in range(1, train.epochs + 1):
        for group in batch_groups(examples, train.effective_batch, rng):
            target_tokens = sum(len(item.target_ids) for item in group)
            optimizer.zero_grad(set_to_none=True)
            scalars = torch.zeros(3, device=train.device)
            for subset in split_prompt_batch(group, train.micro_batch, train.microbatch_tokens, config.length):
                batch = pack_examples(subset, backend.tokenizer.pad_token_id, train.device)
                main, auxiliary, contrastive = stage_losses(backend, bank, batch, subset, config)
                regularizer = contrastive * (len(subset) / len(group))
                ((main + train.auxiliary_depth_weight * auxiliary) / target_tokens + regularizer).backward()
                scalars += torch.stack((main.detach(), auxiliary.detach(), regularizer.detach()))
                padded_tokens += batch.ids.numel() + len(subset) * config.length
            if config.method == "coda-prompt" and config.orthogonality:
                penalty = config.orthogonality * bank.penalty()
                penalty.backward()
                scalars[2] += penalty.detach()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True).item()
            optimizer.step()
            if schedule is not None:
                schedule.step()
            main_value, aux_value, regularizer_value = scalars.tolist()
            sum_main += main_value
            sum_aux += aux_value
            sum_regularizer += regularizer_value
            updates += 1
            tokens += target_tokens
            clipped += int(norm > 1.)
            if updates == 1 or updates % 20 == 0 or updates == total_updates:
                event("training", stage=stage, task=task, epoch=epoch, update=updates, loss=sum_main / tokens,
                      batch_loss=main_value / target_tokens, auxiliary_loss=sum_aux / tokens,
                      regularizer=regularizer_value, grad_norm=norm, target_tokens=target_tokens,
                      seconds=time.monotonic() - start)
    if updates != total_updates:
        raise RuntimeError("Prompt training used a different number of effective updates than intended.")
    return {"task": task, "loss": sum_main / tokens, "auxiliary_loss": sum_aux / tokens, "updates": updates,
            "tokens": tokens, "padded_tokens": padded_tokens, "train_examples": len(examples),
            "clip_fraction": clipped / updates, "mean_weighted_regularizer": sum_regularizer / updates,
            "seconds": time.monotonic() - start, "trainable_parameters": sum(p.numel() for p in parameters)}


@torch.no_grad()
def instructed_features(backend, bank, examples, config, seed):
    train = config.training
    backend.model.eval()
    total = sum(len(example.target_ids) for example in examples)
    generator = torch.Generator().manual_seed(seed)
    selected = torch.zeros(total, dtype=torch.bool)
    selected[torch.randperm(total, generator=generator)[:config.tap_token_cap]] = True
    reading, features, labels = [], [], []
    offset = 0
    for subset in split_prompt_batch(examples, train.calibration_batch, train.microbatch_tokens, config.length):
        batch = pack_examples(subset, backend.tokenizer.pad_token_id, train.device)
        terminal, = prefix_readouts(backend, batch, bank.train_prompt(len(subset)), (train.train_depth,))
        rows = torch.arange(len(subset), device=terminal.device)
        reading.append(terminal[rows, last_source_indices(batch.labels, config.length)].cpu())
        target_hidden, target_labels = causal_targets(terminal, batch.labels, config.length)
        keep = selected[offset:offset + len(target_labels)].to(terminal.device)
        features.append(target_hidden[keep].cpu())
        labels.append(target_labels[keep].cpu())
        offset += len(target_labels)
    if offset != total:
        raise RuntimeError("TAP target feature count differs from the encoded calibration tokens.")
    return tuple(torch.cat(items).to(train.device) for items in (reading, features, labels))


def finish_stage(backend, bank, config, data, manifest, task, seed):
    if config.method == "coda-prompt":
        bank.finish_stage()
        return {}
    train = config.training
    examples, sources = load_prompt_examples(backend, data, manifest, task, "calibration",
                                             train.calibration_cap, train.max_length)
    query = query_batches(backend, sources, train).to(train.device)
    reading, features, labels = instructed_features(backend, bank, examples, config, seed)
    result = bank.finish_stage(query, reading, features, labels, backend.model.lm_head, seed=seed,
                               postprocess_logits=backend.postprocess_logits)
    return result | {"calibration_examples": len(examples), "calibration_target_tokens": len(labels)}


def train_prompt_run(config):
    root = Path(config.training.run_dir)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_locked(config, root)


def train_locked(config, root):
    train = config.training
    data, manifest, order = run_order(train)
    identity = checkpoint_identity(config)
    meta = identity | {"order": order, "torch": str(torch.__version__),
                       "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    if (root / "started.json").is_file():
        first = json.loads((root / "started.json").read_bytes())
        if any(first.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Existing prompt progress uses another recipe in {root}.")
    else:
        write_json(root / "started.json", meta)
    complete = root / "training.json"
    if complete.is_file():
        previous = json.loads(complete.read_bytes())
        if previous["done"] != len(order) or any(previous["meta"].get(key) != value for key, value in identity.items()):
            raise ValueError(f"Incompatible completed prompt run in {root}.")
        return
    files = [root / f"stage-{stage}.pt" for stage in range(1, len(order) + 1)]
    committed = [path for path in files if path.is_file()]
    done = len(committed)
    if committed != files[:done]:
        raise ValueError(f"Prompt stages are not contiguous in {root}.")
    checkpoint = read_checkpoint(files[done - 1], done, identity) if done else None
    steps = checkpoint["steps"] if checkpoint else {}
    if done < len(order):
        backend = load_backend(train.model, train.device, getattr(torch, train.dtype), cache_dir=train.cache_dir,
                               checkpointing=train.activation_checkpointing)
        embedding = backend.model.get_input_embeddings().weight
        bank = bank_for(config, embedding.shape[1], backend.model.lm_head.out_features,
                        state=checkpoint["bank"] if checkpoint else None, device=train.device)
        verify_bank_stage(config, bank, done)
        embedding_std = embedding.detach().float().square().mean().sqrt().item()
        del checkpoint
    for stage, task in enumerate(order[done:], start=done + 1):
        seed = train.seed * 1009 + stage
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        event("stage", stage=stage, task=task, method=config.method)
        examples, sources = load_prompt_examples(backend, data, manifest, task, "train",
                                                 train.train_cap, train.max_length)
        if config.method == "coda-prompt":
            start = time.monotonic()
            features = query_batches(backend, sources, train)
            for example, query in zip(examples, features, strict=True):
                example.query = query
            event("prompt_queries", task=task, stage=stage, examples=len(examples), seconds=time.monotonic() - start)
        bank.begin_stage(seed=seed, embedding_std=embedding_std)
        metrics = fit_stage(backend, bank, examples, config, stage, task, seed)
        calibration_start = time.monotonic()
        metrics.update(finish_stage(backend, bank, config, data, manifest, task, seed + 7))
        verify_bank_stage(config, bank, stage)
        metrics["calibration_seconds"] = time.monotonic() - calibration_start
        state = bank.checkpoint() if config.method == "hide-prompt" else bank.state_dict()
        metrics["adapter_state_tensor_bytes"] = tensor_bytes(state)
        metrics["peak_bytes"] = torch.cuda.max_memory_allocated()
        steps[str(stage)] = metrics
        write_weights(files[stage - 1], {"done": stage, "identity": identity, "bank": state, "steps": steps})
        write_json(root / "progress.json", {"meta": meta, "done": stage, "steps": steps})
        event("stage_committed", stage=stage, **metrics)
    write_json(complete, {"meta": meta, "done": len(order), "steps": steps})
    event("training_complete", run=str(root), stage=len(order))

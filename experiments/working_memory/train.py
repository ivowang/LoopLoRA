"""Native terminal CE with a projected controller and an optional unmodified Q/V strategy."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import torch

from looplora import run
from looplora.inflora import activation_covariances, energy_threshold
from looplora.memory.controller import Budget, Controller, History, write_mask
from looplora.memory.runtime import TrainingHooks
from looplora.training import (AdapterBank, METHODS, _autocast, batch_groups, microbatches, pack_examples,
                               readout_losses)
from . import features
from .integrity import training_weights
from .protocol import (LR, MODELS, RADIUS, check_data, device_load, digest, native_backend, order, read,
                       recipe, reference, sources, spec)


@dataclass
class Split:
    examples: list
    keys: torch.Tensor

    def __post_init__(self):
        self.indices = {id(item): i for i, item in enumerate(self.examples)}
        if len(self.examples) != len(self.keys) or len(self.indices) != len(self.keys):
            raise ValueError("Unpaired examples and keys.")


def split(backend, cfg, files, task, name):
    cap = cfg.train_cap if name == "train" else cfg.calibration_cap
    items = run.encode_split(backend, Path(cfg.manifest), task, name, cap, cfg.max_length)
    keys = features.load_keys(cfg, files, task, name, [features.prefix(x) for x in items])
    return Split(items, keys.to(cfg.device))


class Learner:
    def __init__(self, backend, cfg, arm, shape=None):
        self.backend, self.cfg, self.arm = backend, cfg, arm
        self.bank = (None if arm == "wm" else
                     AdapterBank(backend, METHODS[cfg.method], cfg.train_depth, half_life=2.))
        self.controller = Controller(*(shape or MODELS[cfg.model][:2]), cfg.device)
        self.history = History.zeros(self.controller.weight)
        self.hooks = TrainingHooks(cfg.model, backend.model.model, cfg.train_depth)

    def export(self):
        return {"controller": self.controller.weight.detach().cpu().clone(),
                "history": self.history.export(), "bank": self.bank.export() if self.bank else None}

    @torch.no_grad()
    def restore(self, saved):
        if bool(self.bank) != (saved["bank"] is not None):
            raise ValueError("Wrong Q/V state for this treatment.")
        if self.bank:
            self.bank.restore(saved["bank"])
        self.controller.weight.copy_(saved["controller"])
        self.history = History(**{k: v.to(self.cfg.device) for k, v in saved["history"].items()})

    @contextmanager
    def inputs(self, data, items):
        batch = pack_examples(items, self.backend.tokenizer.pad_token_id, self.cfg.device)
        indices = [data.indices[id(x)] for x in items]
        lengths = torch.tensor([len(x.ids) - len(x.target_ids) for x in items], device=self.cfg.device)
        control = self.controller(data.keys[indices])
        with self.hooks.bind(control, write_mask(lengths, batch.attention)):
            yield batch

    def collect(self, data):
        size = self.cfg.calibration_batch

        def batches():
            for i in range(0, len(data.examples), size):
                with self.inputs(data, data.examples[i:i + size]) as batch:
                    yield batch

        return activation_covariances(self.backend, self.bank.layers, batches(), depth=self.cfg.train_depth)

    def stage(self, train, calibration, stage, total, report=None):
        cfg = self.cfg
        seed = cfg.seed * 1009 + stage
        torch.manual_seed(seed)
        start = time.monotonic()
        info = {}
        if self.arm == "wm-inflora":
            cov, count = self.collect(calibration)
            self.bank.start_task(cfg.rank, covariances=cov)
            del cov
            ranks = [p.active_rank for p in self.bank.inflora_projections.values()]
            info["inflora"] = {"initialize_tokens": count, "initialize_seconds": time.monotonic() - start,
                               "min_rank": min(ranks), "max_rank": max(ranks)}
        elif self.bank:
            self.bank.start_task(cfg.rank)
        self.backend.model.train()
        qv = [p for p in self.backend.model.parameters() if p.requires_grad]
        if bool(qv) != bool(self.bank):
            raise ValueError("Unexpected trainable backbone or missing adapter.")
        mat = self.controller.weight
        groups = [{"params": [mat], "lr": LR}]
        if qv:
            groups.append({"params": qv, "lr": cfg.learning_rate})
        opt = torch.optim.AdamW(groups, weight_decay=0., fused=torch.device(cfg.device).type == "cuda")
        params = [mat, *qv]
        budget = Budget(self.history, RADIUS)
        rng = random.Random(seed)
        metrics = []
        loss, tokens, padded, updates, projected, maximum = 0., 0, 0, 0, 0, 0.
        for epoch in range(1, cfg.epochs + 1):
            before, before_tokens = loss, tokens
            for group in batch_groups(train.examples, cfg.effective_batch, rng):
                count = sum(len(item.target_ids) for item in group)
                opt.zero_grad(set_to_none=True)
                accumulated = torch.zeros((), device=cfg.device)
                for items in microbatches(group, cfg.micro_batch, cfg.microbatch_tokens):
                    with self.inputs(train, items) as batch:
                        with _autocast(self, cfg.device):
                            main, _ = readout_losses(self.backend, batch, cfg.train_depth, 0.)
                        (main / count).backward()
                        accumulated.add_(main.detach())
                        padded += batch.ids.numel()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                tau, post = budget.project_(mat)
                projected += int(tau > 0)
                maximum = max(maximum, post)
                batch_loss = float(accumulated)
                if not math.isfinite(batch_loss):
                    raise FloatingPointError("Nonfinite terminal loss.")
                loss += batch_loss
                tokens += count
                updates += 1
                if report and (updates == 1 or updates % 10 == 0):
                    data = dict(stage=stage, epoch=epoch, update=updates, batch_loss=batch_loss / count,
                                grad_norm=float(norm), target_tokens=tokens, loss=loss / tokens, tau=tau,
                                history_rms=post, projected=projected, seconds=round(time.monotonic() - start, 3))
                    report(data)
            metrics.append({"epoch": epoch, "tokens": tokens - before_tokens,
                            "loss": (loss - before) / (tokens - before_tokens)})
        del budget, opt
        if self.bank:
            self.bank.finish_task()
        if self.arm == "wm-inflora":
            then = time.monotonic()
            cov, count = self.collect(calibration)
            threshold = energy_threshold(stage, total)
            self.bank.update_inflora_memory(cov, threshold)
            del cov
            info["inflora"].update(memory_tokens=count, memory_seconds=time.monotonic() - then, threshold=threshold)
        with torch.no_grad():
            control_rms = [float(piece.square().mean().sqrt()) for piece in
                           self.controller(train.keys).chunk(3, dim=-1)]
            if not all(math.isfinite(x) and x > 0 for x in control_rms):
                raise FloatingPointError("Nonfinite or untrained control channel.")
            self.history.add(mat, train.keys)
            risk = float(self.history.risk(mat))
            if not -1e-9 <= risk <= RADIUS**2 + 1e-12:
                raise ArithmeticError("Cumulative historical drift exceeded the budget.")
        info.update(trainable_parameters=sum(p.numel() for p in params), train_examples=len(train.examples),
                    example_exposures=cfg.epochs * len(train.examples), tokens=tokens, padded_tokens=padded,
                    loss=loss / tokens, updates=updates, projected=projected, epochs=metrics, control_rms=control_rms,
                    max_history_rms=maximum, end_history_rms=math.sqrt(max(0., risk)), seconds=time.monotonic() - start)
        return info


def verify_budget(cfg, bench, arm, stage, stats):
    expected = reference(cfg.model, bench, cfg.method)[1]["training"][str(stage)]
    for key in ("task", "train_examples", "example_exposures", "updates", "tokens", "padded_tokens"):
        if stats[key] != expected[key]:
            raise ValueError(f"Budget mismatch at {stage} {key}: {stats[key]} vs {expected[key]}")
    if [e["tokens"] for e in stats["epochs"]] != expected["target_tokens_by_epoch"]:
        raise ValueError("Different answer-token count per epoch.")
    if arm == "wm-inflora":
        for key in ("initialize_tokens", "memory_tokens", "threshold"):
            if stats["inflora"][key] != expected["inflora"][key]:
                raise ValueError(f"Different InfLoRA calibration {key}.")
    params = 3 * math.prod(MODELS[cfg.model][:2])
    if arm != "wm":
        params += expected["trainable_parameters"]
    if (arm == "wm-inflora" and not params >= stats["trainable_parameters"] > 3 * math.prod(MODELS[cfg.model][:2])
            or arm != "wm-inflora" and params != stats["trainable_parameters"]):
        raise ValueError("Unexpected parameter count.")


def checkpoint(directory, stage, signature):
    marker = read(directory / f"stage-{stage}.json")
    path = directory / f"stage-{stage}.pt"
    if (marker["signature"] != signature or marker["stage"] != stage
            or marker["sha256"] != run.dataset_hash(path)):
        raise ValueError("Checkpoint or treatment differs from the committed training stage.")
    return device_load(path), marker


def signature(cfg, bench, arm, files):
    return digest({"config": spec(cfg, bench, arm), "feature_identity": digest(files["signature"]),
                   "training_keys": {k: v for k, v in files["files"].items() if k.endswith("-train.pt")
                                     or arm == "wm-inflora" and k.endswith("-calibration.pt")},
                   "base_sources": run.source_hash(), "training": sources("train", "integrity"),
                   "runtime": run.dataset_hash(Path(__file__).parents[2] / "looplora/memory/runtime.py")})


def finalize(directory, seal, stages, last_marker):
    meta = last_marker["runtime"]
    if "preflight_sha256" in meta:
        from importlib import import_module
        runtime = import_module("experiments.trace-native-ce-seed11.relative_runtime")
        runtime.verify_binding(meta, meta["preflight_sha256"])
    if stages[str(last_marker["stage"])] != last_marker["statistics"]:
        raise ValueError("Uncommitted final stage.")
    run.write_json(directory / "training.json", {"signature": seal, "runtime": meta, "stages": stages})


def repair_updates(path, done):
    """Only committed stages are restored. Archive a failed attempt outside the live journal."""
    if not path.exists():
        return
    original = path.read_bytes()
    valid = b"".join(line for line in original.splitlines(keepends=True)
                     if line.endswith(b"\n") and json.loads(line)["stage"] <= done)
    if valid != original:
        path.with_name(f"interrupted-{time.time_ns()}.jsonl").write_bytes(original)
        temporary = path.with_suffix(".recovered")
        temporary.write_bytes(valid)
        temporary.replace(path)


def train(model, bench, arm, dev):
    cfg = recipe(model, bench, arm, dev=dev)
    check_data(cfg, bench, ["train"] + (["calibration"] if arm == "wm-inflora" else []))
    tasks = order(cfg, bench)
    directory = Path(cfg.run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    files = features.receipt(cfg, bench)
    seal = signature(cfg, bench, arm, files)
    config = spec(cfg, bench, arm) | {"signature": seal}
    config_path = directory / "config.json"
    if config_path.exists() and digest(read(config_path)) != digest(config):
        raise ValueError("Different recipe already in directory.")
    run.write_json(config_path, config)
    stages = {}
    for i in range(1, len(tasks) + 1):
        if not (directory / f"stage-{i}.json").exists():
            break
        _, marker = checkpoint(directory, i, seal)
        stages[str(i)] = marker["statistics"]
    repair_updates(directory / "updates.jsonl", len(stages))
    if len(stages) == len(tasks):
        finalize(directory, seal, stages, marker)
        return
    with native_backend(cfg, training=True) as (backend, meta):
        learner = Learner(backend, cfg, arm)
        if stages:
            learner.restore(checkpoint(directory, len(stages), seal)[0])

        def report(row):
            row["optimizer_update"] = row["update"] + sum(item["updates"] for item in stages.values())
            run.event("training", **row)
            with (directory / "updates.jsonl").open("a") as out:
                print(json.dumps(row, allow_nan=False), file=out)

        for i, task in enumerate(tasks[len(stages):], len(stages) + 1):
            run.event("start_stage", task=task, stage=i, arm=arm)
            torch.cuda.reset_peak_memory_stats()
            train_split = split(backend, cfg, files, task, "train")
            calib = split(backend, cfg, files, task, "calibration") if arm == "wm-inflora" else None
            stats = learner.stage(train_split, calib, i, len(reference(model, bench, cfg.method)[0]["order"]), report)
            stats.update(task=task, peak_bytes=torch.cuda.max_memory_allocated())
            if not dev:
                verify_budget(cfg, bench, arm, i, stats)
            stages[str(i)] = stats
            path = directory / f"stage-{i}.pt"
            run.write_weights(path, learner.export())
            marker = {"signature": seal, "stage": i, "sha256": run.dataset_hash(path), "statistics": stats,
                      "folded_qv": training_weights(learner.bank), "runtime": meta}
            run.write_json(path.with_suffix(".json"), marker)
            run.event("stage_complete", stage=i, **stats)
        learner.hooks.remove()
    finalize(directory, seal, stages, marker)


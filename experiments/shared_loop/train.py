"""Token-normalized terminal CE, optional native host, one history term per effective step."""
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from experiments.working_memory.integrity import training_weights
from experiments.working_memory.protocol import native_backend
from experiments.working_memory.train import checkpoint, finalize, repair_updates
from looplora import run
from looplora.inflora import activation_covariances, energy_threshold
from looplora.shared_loop.penalty import Penalty
from looplora.shared_loop.runtime import Hooks, Moments
from looplora.training import (AdapterBank, METHODS, _autocast, batch_groups, microbatches, pack_examples,
                               readout_losses)
from .protocol import (LR, RANK, check_data, digest, order, read, recipe, reference, signature, spec,
                       treatment, verify_budget)


def _flatten(params, *, grad=False):
    return torch.cat([((p.grad if p.grad is not None else torch.zeros_like(p)) if grad else p.detach()).reshape(-1)
                      for p in params])


@torch.no_grad()
def gradient_probe(groups, ce, before, clipped, norm, update):
    row = {"update": update, "grad_norm": float(norm)}
    h2 = 0.
    for group in groups:
        label = group["name"]
        params = group["params"]
        c = ce[label]
        h = clipped[label] - c
        g = _flatten(params, grad=True)
        delta = _flatten(params) - before[label]
        nc, nh = c.norm(), h.norm()
        h2 += float(nh)**2
        row[label] = {"ce": float(nc), "history": float(nh),
                      "cosine": float((h @ c) / (nh*nc)) if nh*nc > 0 else None,
                      "before_clip": float(clipped[label].norm()), "after_clip": float(g.norm()),
                      "step": float(delta.norm())}
    row["history_norm"] = math.sqrt(h2)
    return row


class Learner:
    def __init__(self, backend, cfg, arm):
        self.backend, self.cfg, self.t = backend, cfg, treatment(arm)
        if self.t.host and self.t.host != cfg.method:
            raise ValueError("Different Q/V host.")
        self.bank = (AdapterBank(backend, METHODS[cfg.method], cfg.train_depth, half_life=cfg.half_life)
                     if self.t.host else None)
        self.hooks = Hooks(backend, cfg.model, cfg.train_depth, self.t.kind, seed=cfg.seed, rank=RANK)

    def export(self):
        return {"shared": self.hooks.export(), "bank": self.bank.export() if self.bank else None}

    @torch.no_grad()
    def restore(self, saved):
        if bool(self.bank) != (saved["bank"] is not None):
            raise ValueError("Host checkpoint mismatch.")
        if self.bank:
            self.bank.restore(saved["bank"])
        self.hooks.restore(saved["shared"])

    def groups(self):
        groups = []
        if self.hooks.layers:
            for key in ("a", "b0", "b1"):
                params = [getattr(layer, key) for layer in self.hooks.layers.values()]
                groups.append({"params": params, "name": key, "lr": LR})
        host = [p for p in self.backend.model.parameters() if p.requires_grad]
        if bool(host) != bool(self.bank):
            raise ValueError("Trainable backbone or missing native host.")
        if self.t.host == "sd_lora":
            amps = [branch.c for branch in self.bank.parts()[0].branches if branch.c.requires_grad]
            host = [p for p in host if id(p) not in {id(a) for a in amps}]
            groups.append({"params": amps, "name": "amplitudes", "lr": self.cfg.sd_amplitude_lr})
        if host:
            groups.append({"params": host, "name": "host", "lr": self.cfg.learning_rate})
        params = [p for g in groups for p in g["params"]]
        if len(set(map(id, params))) != len(params) or any(p.dtype != torch.float32 for p in params):
            raise ValueError("Duplicate optimizer tensors or non-FP32 factors.")
        return groups, params

    def _batches(self, examples, collector=None):
        size = self.cfg.calibration_batch
        for i in range(0, len(examples), size):
            batch = pack_examples(examples[i:i + size], self.backend.tokenizer.pad_token_id, self.cfg.device)
            with self.hooks.bind(batch.attention, collector):
                yield batch

    @torch.no_grad()
    def calibrate(self, examples, *, native=False, shared=False):
        cfg = self.cfg
        collector = Moments(cfg.train_depth) if shared else None
        batches = self._batches(examples, collector)
        self.backend.model.eval()
        if native:
            # Every host calibration traverses the *current* full model. After
            # commit the same pass suffices for the new three-number summary.
            cov, count = activation_covariances(self.backend, self.bank.layers, batches, depth=cfg.train_depth)
        else:
            cov, count = None, 0
            for batch in batches:
                self.backend.hidden(batch.ids, batch.attention, cfg.train_depth)
        if shared:
            self.hooks.commit(collector.finish())
        return cov, count

    def begin(self, calibration, stage, info):
        if stage != self.hooks.count + 1:
            raise ValueError("Non-consecutive training stage.")
        torch.manual_seed(self.cfg.seed * 1009 + stage)
        if self.t.host == "inflora":
            then = time.monotonic()
            cov, count = self.calibrate(calibration, native=True)
            self.bank.start_task(self.cfg.rank, covariances=cov)
            ranks = [p.active_rank for p in self.bank.inflora_projections.values()]
            info["inflora"] = dict(initialize_tokens=count, min_rank=min(ranks), max_rank=max(ranks),
                                    zero_rank_projections=ranks.count(0), initialize_seconds=time.monotonic()-then)
        elif self.bank:
            self.bank.start_task(self.cfg.rank)
        self.backend.model.train()
        return Penalty(self.hooks.layers, self.bank, self.hooks.moments, self.t.mode)

    def finish(self, calibration, stage, total, info):
        if self.bank:
            self.bank.finish_task()
        then = time.monotonic()
        native = self.t.host == "inflora"
        cov, count = self.calibrate(calibration, native=native, shared=True)
        if native:
            threshold = energy_threshold(stage, total)
            self.bank.update_inflora_memory(cov, threshold)
            info["inflora"].update(memory_tokens=count, threshold=threshold, memory_seconds=time.monotonic()-then)
        if self.t.host == "sd_lora":
            info["amplitudes"] = [float(p.c) for p in self.bank.parts()[0].branches]
        g = torch.stack(list(self.hooks.moments.values()))
        rho = g[:, 1] / (g[:, 0]*g[:, 2]).sqrt().clamp_min(1.e-20)
        info.update(count=self.hooks.count, calibration_examples=len(calibration),
                    calibration_tokens=self.cfg.train_depth * sum(len(x.ids) for x in calibration),
                    calibration_seconds=time.monotonic()-then, correlation=float(rho.mean()),
                    correlation_min=float(rho.min()), correlation_max=float(rho.max()))

    def stage(self, train, calibration, stage, total, report=None):
        cfg = self.cfg
        start = time.monotonic()
        info = {}
        cost = self.begin(calibration, stage, info)
        groups, params = self.groups()
        opt = torch.optim.AdamW(groups, weight_decay=0., fused=torch.device(cfg.device).type == "cuda")
        if stage > 1 and self.t.strength and not cost.active:
            raise ValueError("All previous projections have zero energy.")
        epochs, probes = [], []
        rng = random.Random(cfg.seed*1009 + stage)
        loss, penalized, tokens, padded, updates, clipped = 0., 0., 0, 0, 0, 0
        positions = {id(x): i for i, x in enumerate(train)}
        if len(positions) != len(train) or not train or not calibration:
            raise ValueError("Missing data or ambiguous example identity.")
        sha = hashlib.sha256()
        expected = cfg.epochs * math.ceil(len(train)/cfg.effective_batch)
        for epoch in range(1, cfg.epochs+1):
            prev, prev_tokens = loss, tokens
            for group in batch_groups(train, cfg.effective_batch, rng):
                indices = [positions[id(x)] for x in group]
                sha.update(json.dumps(indices, separators=(",", ":")).encode())
                count = sum(len(x.target_ids) for x in group)
                opt.zero_grad(set_to_none=True)
                accumulated = torch.zeros((), device=cfg.device)
                for items in microbatches(group, cfg.micro_batch, cfg.microbatch_tokens):
                    batch = pack_examples(items, self.backend.tokenizer.pad_token_id, cfg.device)
                    with self.hooks.bind(batch.attention), _autocast(self, cfg.device):
                        main, _ = readout_losses(self.backend, batch, cfg.train_depth, 0.)
                    (main/count).backward()
                    accumulated.add_(main.detach())
                    padded += batch.ids.numel()
                probe = (updates+1) in {1, 2, math.ceil(.75*expected), math.ceil(.875*expected), expected}
                if probe:
                    ce = {g["name"]: _flatten(g["params"], grad=True) for g in groups}
                    before = {g["name"]: _flatten(g["params"]) for g in groups}
                penalty = cost() * self.t.strength
                if penalty.requires_grad:
                    penalty.backward()
                if probe:
                    combined = {g["name"]: _flatten(g["params"], grad=True) for g in groups}
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                updates += 1
                if probe:
                    point = gradient_probe(groups, ce, before, combined, norm, updates)
                    if updates == 1 and (point["history_norm"] > 1e-6 or abs(float(penalty.detach())) > 1e-8):
                        raise ArithmeticError("Nonzero history effect at stage entry.")
                    probes.append(point)
                    del ce, before, combined
                batch_loss, history, norm = torch.stack((accumulated, penalty.detach(), norm)).tolist()
                if not math.isfinite(batch_loss+history+norm) or history < -1.e-6:
                    raise FloatingPointError("Non-finite loss, gradient or invalid history cost.")
                loss += batch_loss
                penalized += history
                tokens += count
                clipped += int(norm > 1.)
                if report:
                    report(dict(stage=stage, epoch=epoch, update=updates, batch_loss=batch_loss/count,
                                target_tokens=tokens, batch_tokens=count, loss=loss/tokens, penalty=history,
                                grad_norm=norm, clipped=clipped, batch_sha256=digest(indices),
                                seconds=round(time.monotonic()-start, 4)))
            epochs.append(dict(epoch=epoch, tokens=tokens-prev_tokens, loss=(loss-prev)/(tokens-prev_tokens)))
        if updates != expected or tokens != cfg.epochs*sum(len(x.target_ids) for x in train):
            raise ValueError("Incomplete epochs.")
        info.update(history=cost.diagnostics(), gradient_probes=probes, penalty=penalized/updates,
                    shared_parameters=sum(p.numel() for p in self.hooks.parameters()),
                    trainable_parameters=sum(p.numel() for p in params), train_examples=len(train),
                    example_exposures=cfg.epochs*len(train), tokens=tokens, padded_tokens=padded, loss=loss/tokens,
                    updates=updates, epochs=epochs, clipped=clipped, batches_sha256=sha.hexdigest())
        del opt, cost
        self.finish(calibration, stage, total, info)
        info["seconds"] = time.monotonic()-start
        return info


def splits(backend, cfg, task):
    return tuple(run.encode_split(backend, Path(cfg.manifest), task, name, cap, cfg.max_length)
                 for name, cap in (("train", cfg.train_cap), ("calibration", cfg.calibration_cap)))


def replay_boundary(learner, arm, previous, train, calibration, stage, total, reference_stats):
    """Compare an uninterrupted stage to a new learner restored from the previous seal."""
    from torch.utils._pytree import tree_flatten
    expected = learner.export()
    backend, cfg = learner.backend, learner.cfg
    learner.hooks.remove()
    if learner.bank:
        for t in backend.targets():
            setattr(t.parent, t.attribute, learner.bank.layers[t.name].base)
    fresh = Learner(backend, cfg, arm)
    fresh.restore(previous)
    actual = fresh.stage(train, calibration, stage, total)
    for key in ("batches_sha256", "updates", "padded_tokens", "tokens", "count", "loss"):
        if reference_stats[key] != actual[key]:
            raise ValueError(f"Different resume trajectory at {stage}/{key}.")
    a, structure = tree_flatten(expected)
    b, result = tree_flatten(fresh.export())
    if structure != result:
        raise ValueError("Different checkpoint structure on resume.")
    tensors = 0
    for x, y in zip(a, b, strict=True):
        if torch.is_tensor(x):
            tensors += 1
            if x.dtype != y.dtype or not torch.equal(x, y):
                raise ValueError(f"Non-identical tensor {tensors} after stage {stage} resume.")
        elif x != y:
            raise ValueError("Different non-tensor state after resume.")
    return fresh, dict(bitwise=True, tensors=tensors, batches_sha256=actual["batches_sha256"])


def train(model, bench, arm, dev=False):
    cfg = recipe(model, bench, arm, dev=dev)
    check_data(cfg, bench, ["train", "calibration"])
    tasks = order(cfg, bench)
    directory = Path(cfg.run_dir)
    if dev and (directory / "config.json").exists() and not (directory / "training.json").exists():
        # Both sides of an interrupted boundary test must not start from a reload.
        attempts = directory.parent / "interrupted"
        attempts.mkdir(exist_ok=True)
        directory.rename(attempts / f"{arm}-{time.time_ns()}")
    directory.mkdir(exist_ok=True, parents=True)
    seal = signature(cfg, bench, arm)
    config = spec(cfg, bench, arm) | {"signature": seal}
    path = directory / "config.json"
    if path.exists() and digest(read(path)) != digest(config):
        raise ValueError("Different training recipe in directory.")
    run.write_json(path, config)
    stages = {}
    for i in range(1, len(tasks)+1):
        receipt = directory / f"stage-{i}.json"
        if not receipt.exists():
            break
        # Earlier receipts recover counters only. Deserialize the latest bank
        # once below and leave old model files to the independent evaluator.
        marker = read(receipt)
        if (marker["signature"] != seal or marker["stage"] != i
                or marker["statistics"]["task"] != tasks[i-1]):
            raise ValueError("Unexpected prefix receipt.")
        stages[str(i)] = marker["statistics"]
    if any((directory / f"stage-{j}.json").exists() for j in range(len(stages)+1, len(tasks)+1)):
        raise ValueError("Non-contiguous stage receipts.")
    journal = directory / "updates.jsonl"
    repair_updates(journal, len(stages))
    if len(stages) == len(tasks):
        finalize(directory, seal, stages, marker)
        return
    with native_backend(cfg, training=True) as (backend, meta):
        learner = Learner(backend, cfg, arm)
        if stages:
            learner.restore(checkpoint(directory, len(stages), seal)[0])

        def report(row):
            row["optimizer_update"] = row["update"] + sum(item["updates"] for item in stages.values())
            with journal.open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            if row["update"] == 1 or row["update"] % 10 == 0:
                run.event("training", **row)

        for i, task in enumerate(tasks[len(stages):], len(stages)+1):
            run.event("start_stage", task=task, stage=i, arm=arm)
            torch.cuda.reset_peak_memory_stats()
            examples, calibration = splits(backend, cfg, task)
            total = len(reference(model, bench, cfg.method)[0]["order"])
            stats = learner.stage(examples, calibration, i, total, report)
            if dev and i > 1:
                previous = checkpoint(directory, i-1, seal)[0]
                learner, stats["replay"] = replay_boundary(learner, arm, previous, examples, calibration,
                                                           i, total, stats)
                del previous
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

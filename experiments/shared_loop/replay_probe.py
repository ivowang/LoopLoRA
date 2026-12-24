"""Identify gradient drift without applying any updates to a saved stage."""
from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import random

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.working_memory.integrity import tensor_hash
from experiments.working_memory.protocol import native_backend
from experiments.working_memory.train import checkpoint
from looplora import run
from looplora.training import _autocast, batch_groups, microbatches, pack_examples, readout_losses
from .protocol import ROOT, order, recipe, signature, sources
from .train import Learner, _flatten, splits


def changes(left, right):
    if set(left["grad"]) != set(right["grad"]):
        raise ValueError("Different trainable groups.")
    out = {"loss_delta":right["loss"]-left["loss"]}
    out["equal"] = out["loss_delta"] == 0
    for name, a in left["grad"].items():
        b = right["grad"][name]
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Inconsistent group tensors.")
        d = b-a
        n = int((a != b).sum())
        out["equal"] &= not n
        out[name] = dict(changed=n, size=a.numel(), max_abs=float(d.abs().max()),
                         norm_delta=float(d.norm()), reference_norm=float(a.norm()),
                         reference=tensor_hash(a), repeat=tensor_hash(b))
    return out


class AttentionOps(TorchDispatchMode):
    def __init__(self):
        self.names = Counter()

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        name = str(fn)
        if "attention" in name or "scaled_dot" in name:
            self.names[name] += 1
        return fn(*args, **(kwargs or {}))


def measure(learner, items, count, groups, *, trace=False):
    backend, cfg = learner.backend, learner.cfg
    batch = pack_examples(items, backend.tokenizer.pad_token_id, cfg.device)
    for group in groups:
        for p in group["params"]:
            p.grad = None
    torch.manual_seed(13000)
    ops = AttentionOps()
    with ops if trace else nullcontext():
        with learner.hooks.bind(batch.attention), _autocast(learner, cfg.device):
            main, _ = readout_losses(backend, batch, cfg.train_depth, 0.)
        (main/count).backward()
    return dict(grad={g["name"]:_flatten(g["params"], grad=True).detach().cpu() for g in groups},
                loss=float(main.detach()), kernels=dict(ops.names))


def inspect():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Start with a controlled cuBLAS workspace.")
    model, bench, arm, i = "ouro", "trace", "lag-sd-lora", 3
    cfg = recipe(model, bench, arm, dev=True)
    seal = signature(cfg, bench, arm)
    state, receipt = checkpoint(Path(cfg.run_dir), i-1, seal)
    results = []
    with native_backend(cfg, training=True) as (backend, meta):
        learner = Learner(backend, cfg, arm)
        learner.restore(state)
        examples, calibration = splits(backend, cfg, order(cfg,bench)[i-1])
        learner.begin(calibration, i, {})
        groups, _ = learner.groups()
        group = next(iter(batch_groups(examples, cfg.effective_batch, random.Random(cfg.seed*1009 + i))))
        count = sum(len(t.target_ids) for t in group)
        for batch, items in enumerate(microbatches(group, cfg.micro_batch, cfg.microbatch_tokens), 1):
            lengths = [len(t.ids) for t in items]
            for strict in (False, True):
                torch.use_deterministic_algorithms(strict)
                a = measure(learner, items, count, groups)
                b = measure(learner, items, count, groups)
                c = measure(learner, items, count, groups, trace=True)
                result = dict(microbatch=batch, deterministic=strict, lengths=lengths, loss=a["loss"],
                              difference=changes(a,b), kernels=c["kernels"], traced=changes(a,c))
                results.append(result)
                run.event("replay_diagnosis", batch=batch, deterministic=strict, lengths=lengths,
                          kernels=c["kernels"], equal=result["difference"]["equal"],
                          traced_equal=result["traced"]["equal"])
                run.write_json(ROOT / "preflight/replay-partial.json", results)
        learner.hooks.remove()
    run.write_json(ROOT / "preflight/replay-diagnosis.json",
                   dict(sources=sources("experiments/shared_loop/replay_probe.py"), torch=torch.__version__,
                        stage=i, binding=seal, checkpoint=receipt["sha256"], groups=results))

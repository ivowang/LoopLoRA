"""Fold task updates into the native eager Ouro QKV weights for each call."""
from contextlib import contextmanager

import torch
from torch import nn

from experiments.depth_mix.generate import idle, matrix_hash
from experiments.long_training_retention.catalog import require


@torch.inference_mode()
def fold(weight, record):
    """Accumulate chronological FP32 products, add W0 once and round once."""
    require(set(record) == {"updates", "subspace"} and record["subspace"] is None,
            "Expected only inference factors")
    updates = []
    for a, b in record["updates"]:
        require(a.ndim in (2, 3) and (a.ndim == 2 or len(a) == 4) and
                a.shape[-1] == weight.shape[1] and a.shape[-2] > 0 and
                b.shape == (weight.shape[0], a.shape[-2]) and
                a.dtype == b.dtype == torch.float32 and a.device.type == b.device.type == "cpu" and
                torch.isfinite(a).all() and torch.isfinite(b).all(), "Invalid Q/V factors")
        updates.append((a.to(weight.device), b.to(weight.device)))
    layers = []
    count = 4 if any(a.ndim == 3 for a, _ in updates) else 1
    for d in range(count):
        delta = torch.zeros_like(weight, dtype=torch.float32)
        for a, b in updates:
            delta.addmm_(b, a[d] if a.ndim == 3 else a)
        layers.append((weight.float() + delta).to(weight.dtype))
    return layers if count == 4 else layers * 4


@torch.inference_mode()
def load(worker, state):
    names = [name for lay in worker.layouts for name in lay.name]
    require(worker.depth == 4 and names and len(names) == len(state) and set(names) == state.keys(),
            "Mismatched Ouro Q/V targets or depth")
    for lay in worker.layouts:
        require(lay.count == 0 and lay.slots == (0, 2), "Unsafe Q/V swap")
        lay.module.weight = lay.base
        q, _, v = lay.base.split(lay.widths)
        qs, vs = (fold(base, state[name]) for base, name in zip((q, v), lay.name, strict=True))
        count = 1 if qs[0] is qs[-1] and vs[0] is vs[-1] else 4
        lay.layers = []
        for d in range(count):
            layer = nn.Parameter(lay.base.detach().clone(), requires_grad=False)
            query, _, value = layer.split(lay.widths)
            query.copy_(qs[d])
            value.copy_(vs[d])
            lay.layers.append(layer)
        if count == 1:
            lay.layers *= 4
    return matrix_hash(worker.layouts)


@contextmanager
def installed(engine, worker, state):
    """Keep the reference worker's hook and pass counter, including on resumed rows."""
    idle(engine)
    try:
        key = load(worker, state)
        yield key
        idle(engine)
        require(all(lay.count == 0 for lay in worker.layouts) and matrix_hash(worker.layouts) == key,
                "Incomplete calls or changed Q/V weights")
    finally:
        for lay in worker.layouts:
            lay.module.weight = lay.base
            lay.layers = [lay.base] * 4

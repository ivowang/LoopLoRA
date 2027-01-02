"""Route resident Q/V modules using the native decoder's actual current_ut."""
from contextlib import contextmanager
from functools import partial

import torch

from experiments.peft_replication.protocol import check
from . import MASKS
from .examples import score


def modules(backend):
    return tuple(getattr(t.parent, t.attribute) for t in backend.targets())


@contextmanager
def installed(backend, weights):
    """Rebind modules, leaving the base tensors and all original hooks intact."""
    targets, original = tuple(backend.targets()), modules(backend)
    try:
        for target, module in zip(targets, weights, strict=True):
            setattr(target.parent, target.attribute, module)
        yield
    finally:
        for target, module in zip(targets, original, strict=True):
            setattr(target.parent, target.attribute, module)


@contextmanager
def switched(backend, before, after, mask, width):
    check(mask in MASKS, "Unknown switch mask")
    layers = backend.model.model.layers
    check(len(before) == len(after) == 2 * len(layers), "Missing Q/V modules")
    route = [(before, after)[int(bit)] for bit in mask]
    calls, positions = 0, None

    def select(index, layer, args, kwargs):
        nonlocal calls, positions
        ut = kwargs["current_ut"]
        check((ut, index) == divmod(calls, len(layers)) and ut < 4 and backend.step == ut + 1,
              "Unexpected physical layer or recurrence order")
        if calls == 0:
            positions = kwargs["position_ids"]
        check(kwargs["position_ids"] is positions, "Changed position tensor inside forward")
        attn = layer.self_attn
        attn.q_proj, attn.v_proj = route[ut][2 * index:2 * index + 2]
        calls += 1

    handles = []
    with installed(backend, before):
        try:
            for index, layer in enumerate(layers):
                handles.append(layer.register_forward_pre_hook(partial(select, index), with_kwargs=True))
            yield
            check(calls == 4 * len(layers), "Switch trace incomplete")
            check(torch.equal(positions, torch.arange(width, device=positions.device)[None, :]),
                  "Wrong position IDs for right padding")
        finally:
            for handle in handles:
                handle.remove()


@torch.inference_mode()
def probe(backend, batch, before, after, duplicate):
    """Compute 16 interventions and check two native endpoints and one null."""
    def logits():
        hidden, = backend.hidden_at_depths(batch.ids, batch.attention, (4,))
        return backend.project(hidden[batch.row, batch.pos])

    width = batch.ids.shape[1]
    values = []
    for mask in MASKS:
        with switched(backend, before, after, mask, width):
            active = logits()
        if mask in ("0000", "1111"):
            with installed(backend, before if mask == "0000" else after):
                check(torch.equal(active, logits()), f"Native endpoint {mask} differs")
        if mask == "0000":
            with switched(backend, before, duplicate, "1010", width):
                check(torch.equal(active, logits()), "Same-weights switch null differs")
        values.append(score(batch, active))
        del active
    return {**batch.counts, **{k: torch.stack([v[k] for v in values], 1).cpu().numpy()
                               for k in values[0]}}

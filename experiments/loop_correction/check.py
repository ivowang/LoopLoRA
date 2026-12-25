"""Real-network, train-only checks. None of the probe updates enters a trajectory."""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy

import torch

from .learn import Trainer, grads, restore_vector


def check_replays(calls, depth):
    target = [*range(1, depth+1), *range(depth, 0, -1)]
    if not calls or any(row != target for row in calls.values()):
        raise ValueError(f"Forward/backward physical pass mismatch: {dict(calls)}")


@contextmanager
def direct_layers(e):
    # Disabling all MoE checkpoints would keep all expanded experts in memory.
    # Exercise a non-initial layer in all three passes, trace calls everywhere.
    layers = e.backend.model.model.layers
    ids = [e.backend.core_start+1] if e.model == 'inkling' else list(range(len(layers)))
    try:
        for i in ids:
            if not layers[i].gradient_checkpointing:
                raise ValueError("Expected checkpointed blocks")
            layers[i].gradient_checkpointing = False
        yield ids
    finally:
        for i in ids:
            layers[i].gradient_checkpointing = True


def load(tag, backend, native, extra=None, mode="ours"):
    from experiments.inflora_scaling.engine import Learner
    # Reconstruct the original AdamW parameter identities before attaching c.
    e = Learner(tag, backend, mixed=True)
    e.restore(native)
    return Trainer(e, extra, mode=mode)


def detach(e):
    for target in e.backend.targets():
        setattr(target.parent, target.attribute, e.layers[target.name].base)


def probe(tag, backend, native, plan, data):
    from experiments.inflora_scaling.engine import Learner
    from experiments.inflora_scaling.preflight import same, copy_state
    from experiments.ouro_crg_full_sft.common import log

    def snapshot(e):
        return copy_state(e.snapshot())

    first = next(iter(plan.ends))
    batch = [data[t][j] for t, j in plan.batches[first]]
    selected = [min(batch, key=lambda item: len(item.ids))]
    plain = Learner(tag, backend, mixed=True)
    plain.restore(deepcopy(native))
    ref = plain.step(batch)
    expected = snapshot(plain)
    detach(plain)
    del plain

    t = load(tag, backend, deepcopy(native))
    e = t.e
    test = t.step(batch)
    plain_equal = all(test[k] == v for k, v in ref.items()) and same(expected, snapshot(e))
    if not plain_equal:
        raise ValueError("Opening update differs from native LoRA")
    log("plain_equal", tag=tag, ce=ref["ce"])
    ramp = torch.linspace(-.125, .125, e.depth, device=t.device)
    with torch.no_grad():
        for c in t.cs:
            c.copy_(ramp[:, None].expand_as(c))

    calls, handles = defaultdict(list), []
    for name, layer in e.layers.items():
        def before(_, args, key=name):
            calls[key].append(args[1])
        handles.append(layer.parts["all"].register_forward_pre_hook(before))
    try:
        loss = t.differentiate(selected)["ce"]
    finally:
        for h in handles:
            h.remove()
    if set(calls) != set(e.layers):
        raise ValueError("Missing Q/V calls")
    check_replays(calls, e.depth)
    ref_grad = grads(e.params + t.cs)
    c_norm = float(grads(t.cs).norm())
    with direct_layers(e) as ids:
        other = t.differentiate(selected)["ce"]
    delta = grads(e.params + t.cs) - ref_grad
    rel = float(delta.norm()/ref_grad.norm().clamp_min(1e-12))
    detach(e)
    del t, e, delta, ref_grad, expected
    torch.cuda.empty_cache()

    t = load(tag, backend, deepcopy(native))
    records = t.calibrate([data[0][j] for j in plan.cal[0][:8]], groups=2)
    if not len(t.history.b):
        raise ArithmeticError("Calibration found no strict wins")
    before = snapshot(t.e), deepcopy(t.state())
    stats = t.step(batch)
    after = snapshot(t.e), t.state()
    detach(t.e)
    del t
    t = load(tag, backend, *before)
    replay = t.step(batch)
    replay_exact = (stats == replay and same(after, (snapshot(t.e), t.state())))
    # Force an old-row conflict independently of the first sampled batch.
    x, c = t.theta(), t.coefficients()
    true = t.history
    true.b[:] = 0.
    u = -true.g[0]/true.g[0].norm().clamp_min(1e-12)*.05
    _, _, test = true.apply(x, x+u, c, -u, torch.zeros_like(c))
    if test["conflicts"] == 0 or test["gain_joint"] + 1e-9 < test["gain_shared"]:
        raise ArithmeticError("Expected a conflict on the signed training row")
    detach(t.e)
    return dict(plain_equal=plain_equal, calls_ok=True, calls=dict(calls), direct_layers=ids,
                direct_ce_error=abs(loss-other), gradient_relative=rel, nonzero_c_grad=c_norm > 0,
                c_grad_norm=c_norm, replay_exact=replay_exact, actual=stats, forced=test,
                sample_calibration=records)

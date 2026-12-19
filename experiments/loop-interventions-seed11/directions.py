"""Re-estimate input directions on ONE frozen, deployment-folded Wi.

The temporary zero-valued probe is an independent leaf for each invocation,
example and projection. Only those leaves and the readout VJPs are differentiated.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from looplora.inkling import InklingBackend

KINDS = ("activation", "local", "multi-local", "diag", "tied", "joint", "prediction")
DRAWS, WIDTH, Q = 6, 8, 8


def linears(be):
    layers = {t.name: getattr(t.parent, t.attribute) for t in be.targets()}
    if not layers or not all(isinstance(layer, torch.nn.Linear) for layer in layers.values()):
        raise ValueError("Expected bare frozen projections with no bypass path.")
    return layers


@contextmanager
def replay_steps(be):
    """Recover the call index from *each* replayed block, even during checkpoint replay."""
    handles = []
    if isinstance(be, InklingBackend):
        def assign(module, args, kwargs):
            offset = kwargs.get("cache_offset", 0)
            be.step = {0: 1, 18: 2, 30: 3}[offset]

        for layer in be.model.model.layers[be.core_start:be.core_end]:
            handles.append(layer.self_attn.register_forward_pre_hook(assign, with_kwargs=True))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def positions(be, batch, d):
    h = be.hidden(batch.ids, batch.attention, d)
    return h[:, :-1][batch.labels[:, 1:] != -100]


def draw_signs(be, size, width, generator):
    return [torch.randint(0, 2, (size, width, x.out_features), device=generator.device,
                          generator=generator).float().mul_(2).sub_(1) for x in linears(be).values()]


def vjp(be, batch, d, reference, cotangent, signs):
    """Output [Q/V projection, example, call, probe, input]. No cross-example sum."""
    leaves, handles = [], []
    calls = []
    layers = linears(be)

    def attach(module, sign):
        slots = [sign.new_zeros((*sign.shape[:2], module.in_features), requires_grad=True) for _ in range(d)]
        leaves.extend(slots)
        path = []
        calls.append(path)

        def hook(_, xs, y):
            step = be.step
            path.append(step)
            if not 1 <= step <= d:
                raise ValueError("Bad projection call index.")
            x, = xs
            probe = torch.bmm(x.float(), slots[step - 1].mT)
            return y + torch.bmm(probe, sign).to(y.dtype)

        handles.append(module.register_forward_hook(hook))

    try:
        for layer, sign in zip(layers.values(), signs, strict=True):
            attach(layer, sign)
        with torch.enable_grad(), be.calibration_context(), replay_steps(be):
            actual = positions(be, batch, d)
            if any(path != list(range(1, d + 1)) for path in calls) or not torch.equal(reference, actual):
                raise ValueError("Replayed states changed or a recurrent invocation was missed.")
            grad = torch.autograd.grad(actual, leaves, grad_outputs=cotangent)
        if any(path[d:] not in ([], list(range(d, 0, -1))) for path in calls):
            raise ValueError("Bad per-layer step during checkpoint recomputation.")
        return torch.stack(grad).unflatten(0, (len(layers), d)).transpose(1, 2)
    finally:
        for h in handles:
            h.remove()


@dataclass
class Targets:
    single: dict
    mix: dict
    ids: dict
    mix_ids: torch.Tensor


def targets(be, states, generator, chunk=96):
    """Chunked full-head VJPs of log p_d and log mean(p_d), with native softcap."""
    ds = tuple(states)
    outputs, mixture, draws = ({d: [] for d in ds} for _ in range(3))
    ys = []
    for offset in range(0, len(states[ds[0]]), chunk):
        block = {d: h[offset:offset+chunk].detach().requires_grad_(True) for d, h in states.items()}
        with torch.enable_grad():
            lp = {d: be.project(h).float().log_softmax(-1) for d, h in block.items()}
            probs = {d: x.detach().exp() for d, x in lp.items()}
            total = sum(probs.values())
            y = torch.multinomial(total, DRAWS, replacement=True, generator=generator)
            ys.append(y)
            denominator = total.gather(1, y)
            for d in ds:
                z = torch.multinomial(probs[d], DRAWS, replacement=True, generator=generator)
                draws[d].append(z)
                posterior = probs[d].gather(1, y) / denominator
                single = lp[d].gather(1, z).sum(0)
                marginal = (lp[d].gather(1, y) * posterior).sum(0)
                # Every readout contributes to the mixture. Native D also
                # provides six draws for the local, diagonal and tied arms.
                outputs[d].append(torch.stack([
                    torch.autograd.grad(s, block[d], retain_graph=True)[0] for s in single.unbind()]))
                mixture[d].append(torch.stack([
                    torch.autograd.grad(s, block[d], retain_graph=j+1 < DRAWS)[0]
                    for j, s in enumerate(marginal.unbind())]))
            del lp, probs, total
    return Targets({d: torch.cat(v, 1) for d, v in outputs.items()},
                   {d: torch.cat(v, 1) for d, v in mixture.items()},
                   {d: torch.cat(v) for d, v in draws.items()}, torch.cat(ys))


def add(grams, key, rows):
    x = rows.flatten(1, -2)
    if key in grams:
        grams[key].baddbmm_(x.mT, x)
    else:
        grams[key] = torch.bmm(x.mT, x)


def path_moments(rows, out=None):
    grams = {} if out is None else out
    add(grams, "local", rows[:, :, -1])
    add(grams, "diag", rows)
    add(grams, "tied", rows.sum(2))
    return grams


def leading(batch, k):
    """Direct eigensolve on each empirical Gram. No sequential rank truncation."""
    basis, eigenvalues, traces = [], [], []
    for gram in batch:
        a = gram.double()
        trace = a.trace()
        vals, vecs = torch.linalg.eigh((a + a.T) * 0.5)
        if not (torch.isfinite(trace) and vals[-k] > trace * 1.e-10):
            raise ValueError("Insufficient numerical support for the requested directions.")
        basis.append(vecs[:, -k:].flip(1).contiguous())
        eigenvalues.append(vals[-k:].flip(0))
        traces.append(trace)
    return torch.stack(basis), torch.stack(eigenvalues), torch.stack(traces)


@torch.no_grad()
def observe(be, batch, depth, grams):
    layers = list(linears(be).values())
    valid = batch.attention.flatten().nonzero().flatten()
    if "activation" not in grams:
        n = layers[0].in_features
        grams["activation"] = torch.zeros(len(layers), n, n, device=valid.device, dtype=torch.float32)
    count = [0] * len(layers)
    handles = []

    def capture(i):
        def hook(_, args):
            x = args[0].flatten(0, 1).index_select(0, valid).float()
            grams["activation"][i].addmm_(x.T, x)
            count[i] += x.size(0)
        return hook
    try:
        handles.extend(layer.register_forward_pre_hook(capture(i)) for i, layer in enumerate(layers))
        final = positions(be, batch, depth)
    finally:
        for h in handles:
            h.remove()
    if not all(n == depth * len(valid) for n in count):
        raise ValueError("Activation mask or call count changed.")
    return final, count[0]


@torch.no_grad()
def calibration_batch(be, batch, depth, seed, grams=None):
    if depth not in (3, 4) or any(p.requires_grad for p in be.model.parameters()):
        raise ValueError("Use a frozen model at native depth.")
    grams = {} if grams is None else grams
    generator = torch.Generator(device=batch.ids.device).manual_seed(seed)
    ds = tuple(range(2, depth+1))
    schedule = [d for d in ds for _ in range(DRAWS // len(ds))]
    states = {d: positions(be, batch, d) for d in ds[:-1]}
    states[depth], tokens = observe(be, batch, depth, grams)
    trg = targets(be, states, generator)
    for j, readout in enumerate(schedule):
        signs = draw_signs(be, len(batch.ids), WIDTH, generator)
        full = vjp(be, batch, depth, states[depth], trg.single[depth][j], signs)
        path_moments(full, grams)
        if readout != depth:
            del full
            full = vjp(be, batch, readout, states[readout], trg.single[readout][j], signs)
        add(grams, "joint", full.sum(2))
        add(grams, "multi-local", full[:, :, -1])
        del full
        marginal = None
        for d in ds:
            partial = vjp(be, batch, d, states[d], trg.mix[d][j], signs).sum(2)
            marginal = partial if marginal is None else marginal.add_(partial)
        add(grams, "prediction", marginal)
        del marginal, partial
    return grams, (len(states[depth]), tokens)

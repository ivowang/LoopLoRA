"""Frozen displacements and equal-energy conditional rotations, calculated in FP64."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256

import torch

from . import inputs as inp
from . import calibrate as cal

DIRECTIONS = ("own", *cal.KINDS)
REPEATS = 4
Q = cal.Q


def rotate(a, directions, seed):
    """Apply one Haar rotation fixing row(a) to *all* frames, including duplicates."""
    if (a.ndim != 2 or directions.ndim != 2 or a.shape[1] != directions.shape[0]
            or a.shape[0] + directions.shape[1] > a.shape[1]):
        raise ValueError("The complement must hold all supplied columns.")
    v, r = torch.linalg.qr(a.T, mode="reduced")
    if torch.linalg.svdvals(r).min() < 1e-9:
        raise ValueError("Expected independent rows in the update input factor.")
    fixed = v @ (v.T @ directions)
    # Even for dependent columns, R^T R is the exact residual Gram.
    factor = torch.linalg.qr(directions - fixed, mode="reduced").R
    generator = torch.Generator(device=directions.device).manual_seed(seed)
    g = torch.randn(directions.shape, dtype=directions.dtype, device=directions.device, generator=generator)
    y, rr = torch.linalg.qr(g - v @ (v.T @ g), mode="reduced")
    # A QR decomposition without this sign correction need not be Haar.
    y = y * rr.diagonal().sign()
    rotated = fixed + y @ factor
    if (not torch.allclose(a @ rotated, a @ directions, atol=1.e-10, rtol=1.e-10)
            or not torch.allclose(rotated.T @ rotated, directions.T @ directions, atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Conditional rotation changed the joint Gram or the preserved row space.")
    return rotated


def energy(a, b):
    return ((a @ a.T) * (b.T @ b)).sum().item()


def excise(a, b, q):
    initial = energy(a, b)
    cut = energy(a @ q, b) / initial
    if not 0 <= cut < 1:
        raise ValueError("Degenerate or unsupported excision.")
    scale = (1 - cut) ** -0.5
    x = (a - (a @ q) @ q.T) * scale
    if abs(energy(x, b)/initial - 1) > 1e-10:
        raise ValueError("The intervention did not preserve the original norm.")
    return x, cut, scale


def factors(arm, payload):
    if arm == "inflora":
        return [(a, b, 1.) for a, b in payload["updates"]]
    if arm not in inp.ARMS:
        raise ValueError(arm)
    pairs = []
    for branch in payload["all"]["branches"]:
        scale = 1.
        if arm == "o-lora":
            scale = 32. / branch["a"].size(0)
        elif arm == "sd-lora":
            scale = float(branch["c"])
        pairs.append((branch["a"], branch["b"], scale))
    return pairs


def displacement(arm, old, new):
    """E = B A before the final BF16 deployment fold, including historical scale changes."""
    before, after = factors(arm, old), factors(arm, new)
    if arm == "lora":
        (a, b, _), = before
        (x, y, _), = after
        return torch.cat((x, a)).double(), torch.cat((y, -b), 1).double()
    if len(after) < len(before):
        raise ValueError("Missing historical factors.")
    updates = []
    for j, (a, b, scale) in enumerate(after):
        if j < len(before):
            x, y, init = before[j]
            if not torch.equal(a, x) or not torch.equal(b, y):
                raise ValueError("Changed historical factors.")
            scale -= init
        if scale:
            updates.append((a.double(), b.double() * scale))
    if not updates:
        a, b, _ = before[0]
        return a.double(), torch.zeros_like(b, dtype=torch.float64)
    return torch.cat([a for a, b in updates]), torch.cat([b for a, b in updates], 1)


def rewrite(old, new, changed):
    """Make a fresh state consumable by both standard vLLM checkpoint restorers."""
    if not (old.keys() == new.keys() == changed.keys()):
        raise ValueError("Unexpected intervention manifest.")
    result = {}
    for key, value in changed.items():
        prior = old[key]["all"]["branches"]
        later = new[key]["all"]["branches"][len(prior):]
        xs = value.split([p["a"].size(0) for p in later])
        updated = [{"a": x.to(p["a"]).contiguous(), "b": p["b"]} for x, p in zip(xs, later, strict=True)]
        result[key] = {"all": {"branches": prior + updated, "history": []}}
    return result


def check_match(a, proposed, control):
    """Both retained and removed left Grams before/after rounding the A factor to FP32."""
    x, cut, scale = proposed
    y, matched, other_scale = control
    if abs(cut - matched) + abs(scale - other_scale) > 1.e-10:
        raise ValueError("Mismatched energies.")
    errors = []
    for removed in (False, True):
        for cast in (False, True):
            u, v = (x.float().double(), y.float().double()) if cast else (x, y)
            if removed:
                u, v = a - u / scale, a - v / scale
            gram = u @ u.T
            e = float(torch.linalg.norm(gram - v @ v.T) / torch.linalg.norm(gram))
            if not 0 <= e < (1.e-5 if cast else 1.e-9):
                raise ValueError(f"Left Gram mismatch {e}.")
            errors.append(e)
    return errors


@dataclass
class Pair:
    model: str
    bench: str
    i: int
    k: int
    arm: str = inp.BASE

    def __post_init__(self):
        self.order = inp.order(self.model, self.bench)
        if not (1 <= self.i < self.k <= len(self.order)) or self.arm not in inp.ARMS:
            raise ValueError("Invalid pair.")
        self.tasks = self.order[self.i-1], self.order[self.k-1]
        self.depth = inp.depth[self.model]
        self.old = inp.bank(self.model, self.bench, self.arm, self.i)
        self.end = inp.bank(self.model, self.bench, self.arm, self.k)
        self.keys = list(self.old)
        if self.keys != list(self.end):
            raise ValueError("Inconsistent projection order.")
        self.delta = {key: displacement(self.arm, self.old[key], self.end[key]) for key in self.keys}

    @cached_property
    def frames(self):
        if self.arm != inp.BASE:
            raise ValueError("Directional interventions require the unregularized branch trajectory.")
        qs = cal.load(self.model, self.bench, self.i, self.keys)
        own = torch.stack([b["all"]["branches"][-1]["a"].T.double() for b in self.old.values()])
        q, r = torch.linalg.qr(own)
        if (q.shape[2] != Q or torch.linalg.svdvals(r).min() < 1.e-9
                or any(len(v["all"]["branches"]) != self.i for v in self.old.values())
                or any(len(v["all"]["branches"]) != self.k for v in self.end.values())):
            raise ValueError("Invalid unregularized branch structure.")
        return torch.cat([q, *(qs[k] for k in cal.KINDS)], dim=2)

    @cached_property
    def actual(self):
        return {key: [excise(*self.delta[key], q) for q in self.frames[j].split(Q, dim=1)]
                for j, key in enumerate(self.keys)}

    def rotations(self, repeat, shared=False):
        if not 0 <= repeat < REPEATS:
            raise ValueError("Rotation outside fixed replicates.")
        if shared and self.model != "ouro":
            raise ValueError("Only Ouro shares the input of Q and V on every call.")
        stride = 2 if shared else 1
        for j in range(0, len(self.keys), stride):
            names = self.keys[j:j+stride]
            if shared and (names[0].replace("q_proj", "v_proj") != names[1]):
                raise ValueError("Expected consecutive Q and V projections of one layer.")
            a = torch.cat([self.delta[key][0] for key in names])
            directions = torch.cat(list(self.frames[j:j+stride]), 1)
            ident = ["rotations-v1", self.model, self.bench, self.i, self.k, names, repeat]
            seed = int(inp.digest(ident)[:15], 16)
            result = rotate(a, directions, seed)
            for key, table in zip(names, result.chunk(stride, dim=1), strict=True):
                yield key, table

    def edits(self, repeat=None, shared=False):
        candidates = {label: {} for label in DIRECTIONS}
        errors, removed, initial, post = [], {}, 0., {}
        if repeat is None:
            frames = zip(self.keys, self.frames, strict=True)
        else:
            frames = self.rotations(repeat, shared)
        for key, table in frames:
            a, b = self.delta[key]
            norm = energy(a, b)
            initial += norm
            for label, basis, proposal in zip(DIRECTIONS, table.split(Q, dim=1), self.actual[key], strict=True):
                current = proposal if repeat is None else excise(a, b, basis)
                if repeat is not None:
                    errors.append(check_match(a, proposal, current))
                x, cut, _ = current
                candidates[label][key] = x.float()
                removed[label] = removed.get(label, 0.) + norm * cut
                post[label] = post.get(label, 0.) + energy(x.float().double(), b)
        if any(abs(u/initial - 1.) > 1e-6 for u in post.values()):
            raise ValueError("FP32 factor rounding changed update energy.")
        control = torch.tensor(errors, dtype=torch.float64).amax(0).tolist() if errors else []
        return candidates, dict(energy=initial, removed={k: v/initial for k, v in removed.items()},
                                fp32=post, errors=control)

    def state(self, edits, label, alpha=1.):
        if self.arm != inp.BASE:
            raise ValueError("Only the unregularized trajectory is edited.")
        if alpha == 0:
            return self.old
        if label == "raw" and alpha == 1:
            return self.end
        inputs = {k: a.float() for k, (a, b) in self.delta.items()} if label == "raw" else edits[label]
        return rewrite(self.old, self.end, {k: v * alpha for k, v in inputs.items()})

    def signature(self):
        record = [inp.checkpoint(self.model, self.bench, self.arm, n)[1] for n in (self.i, self.k)]
        return dict(model=self.model, bench=self.bench, arm=self.arm, i=self.i, k=self.k, tasks=list(self.tasks),
                    checkpoints=record, panel=inp.sha(inp.ROOT / f"panel-{self.bench}.json"),
                    depth=self.depth, code=inp.sha(inp.HERE / "updates.py"))


def factor_hash(bank):
    h = sha256()
    for name, part in bank.items():
        h.update(name.encode())
        for branch in part["all"]["branches"]:
            for k in ("a", "b"):
                h.update(branch[k].contiguous().numpy().tobytes())
    return h.hexdigest()

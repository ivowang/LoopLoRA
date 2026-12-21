"""Transition predictors for frozen probes. Matrices map column vectors; activations are rows."""

from hashlib import sha256

import numpy as np
import torch

PRIMARY = ("all", "state", "diff", "shuffle", "paired", "current")
EXTRA = ("exact", "shuffle2", "shuffle3", "shuffle4")
GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 0.25, 0.5, 1.0, 2.0)
TARGET = 0.01


def compress(mm, pm, q=12):
    """Previous-state PCA and projected cross moment, separately for each projection."""
    if mm.ndim != 3 or mm.shape != pm.shape or not 0 < q < mm.size(-1):
        raise ValueError("Expected [projection,input,input] with a nonempty spectral tail.")

    def pcs(c):
        vals, vecs = torch.linalg.eigh(((c + c.T) * 0.5).double())
        return vecs[:, -q:], vals[-q:], vals[:-q].mean().clamp_min(0)

    v, e, nu = (torch.stack(xs).to(mm) for xs in zip(*(pcs(c) for c in mm)))
    return {"v": v, "e": e, "nu": nu, "g": pm @ v}


def reduced(a, summary, name="g"):
    v, e, nu = (summary[k] for k in ("v", "e", "nu"))
    av = a @ v
    mm = (av * (e - nu[:, None])[:, None, :]) @ av.mT + nu[:, None, None] * (a @ a.mT)
    pm = (a @ summary[name]) @ av.mT
    return mm, pm


def solve(mm, pm, ridge=1e-3):
    """pm = E[(A x_d)(A x_{d-1})^T], mm = E[(A x_{d-1})(A x_{d-1})^T]."""
    if not ridge:
        return pm @ torch.linalg.pinv(mm, hermitian=True)
    scale = mm.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    eye = torch.eye(mm.shape[-1], device=mm.device, dtype=mm.dtype)
    return torch.linalg.solve(mm + eye * (ridge * scale)[..., None, None], pm, left=False)


def derangements(rows, transitions, label):
    """rows in the exact flattened order, each (id, prompt length, answer length)."""
    ids = np.repeat(np.arange(len(rows)), [u + v for _, u, v in rows])
    offsets = np.concatenate([np.r_[np.arange(u), np.arange(v)] for _, u, v in rows])
    prompt = np.concatenate([np.arange(u + v) < u for _, u, v in rows])
    buckets = np.floor(np.log2(offsets.clip(min=1))).astype(int) + (offsets > 0)
    groups = []
    for side in (False, True):
        groups_side = [
            np.flatnonzero((prompt == side) & (buckets == b)) for b in sorted(set(buckets[prompt == side]))
        ]
        while len(groups_side) > 1 and any(len(g) == 1 for g in groups_side):
            j = next(j for j, g in enumerate(groups_side) if len(g) == 1)
            k = j - 1 if j else 1
            groups_side[k] = np.concatenate([groups_side[k], groups_side[j]])
            groups_side.pop(j)
        order = np.argsort(np.argsort([str(r[0]) for r in rows]))
        for idx in groups_side:
            groups.append(idx[np.lexsort((offsets[idx], order[ids[idx]]))])
    n = len(ids)
    pos = np.arange(n)
    maps = np.empty((transitions, 4, n), dtype=np.int64)
    audit = []
    for d in range(transitions):
        for j in range(4):
            seed = int(sha256(f"11:{label}:{d}:{j}".encode()).hexdigest()[:16], 16)
            rng = np.random.default_rng(seed)
            p = maps[d, j]
            for idx in groups:
                other = rng.permutation(idx)
                while len(idx) > 1 and (other == idx).any():
                    other = rng.permutation(idx)
                p[idx] = other
            if not np.array_equal(np.bincount(p, minlength=n), np.ones(n)) or (prompt[p] != prompt).any():
                raise ArithmeticError("Permutation altered marginal observations or regions.")
            audit.append(
                dict(
                    d=d + 2,
                    repeat=j + 1,
                    n=n,
                    fixed=int((p == pos).sum()),
                    same_sequence=float(np.mean(ids[p] == ids)),
                    same_offset=float(np.mean(offsets[p] == offsets)),
                    sha256=sha256(p.tobytes()).hexdigest(),
                )
            )
    return maps, audit


def action(x, out, probe, last, alpha):
    a, b, r, first = probe
    z = x.to(a.dtype) @ a.T
    if last is None and not first:
        return out, z
    e = z if last is None else z - last @ r.T
    return (out.to(a.dtype) + alpha * (e @ b.T)).to(out.dtype), z

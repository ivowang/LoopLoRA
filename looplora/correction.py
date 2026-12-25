"""Shared LoRA with conflict-triggered zero-mean corrections across repeated calls."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .correction_solve import constrained_pair


def center(c):
    """Remove the depth mean within each projection and rank component."""
    return c - c.mean(dim=-2, keepdim=True)


def delta_weights(a, b, c):
    """FP32 delta of each physical call. Never sum the different calls together."""
    with torch.autocast(device_type=a.device.type, enabled=False):
        return (b.float()[None, :, :] * (1. + c.float()[:, None, :])) @ a.float()


class DepthLoRA(nn.Module):
    """Keep the optimizer's original A and B tensors. c has no Adam state."""
    def __init__(self, plain, depth):
        super().__init__()
        self.branches = plain.branches
        branch, = self.branches
        self.c = nn.Parameter(branch.a.new_zeros((depth, branch.a.shape[0])))

    def forward(self, x, step):
        if not 1 <= step <= len(self.c):
            raise ValueError("Unexpected physical call")
        branch, = self.branches
        low = F.linear(x, branch.a.to(x.dtype))
        y = (low.float() * (1. + self.c[step - 1])).to(low.dtype)
        return F.linear(y, branch.b.to(x.dtype))


def margins(logits, gold, lengths, eos):
    """Sum of per-answer mean margins on strictly won teacher-forced positions.

    Return the count of covered answers separately so microbatches need not
    have equal lengths or coverage. Gradients only pass through the chosen pair.
    """
    if logits.ndim != 2 or logits.size(0) != sum(lengths) or gold.shape != (sum(lengths),):
        raise ValueError("Misaligned answer targets")
    with torch.no_grad():
        scores, ids = logits.detach().topk(2, dim=-1)
        tie = scores[:, 0] == scores[:, 1]
        keep = (ids[:, 0] == gold) & ~tie
        eos_keep = keep & (gold == eos)
        per = torch.stack([x.sum() for x in keep.split(lengths)])
        n_eos = torch.stack([x.sum() for x in eos_keep.split(lengths)])
        counts = (per > 0).sum()
        only = ((per > 0) & (per == n_eos)).sum()
        n, hits, hits_eos, all_eos, tied = torch.stack(
            [counts, per.sum(), n_eos.sum(), only, tie.sum()]).tolist()
        stats = dict(selected=hits, tokens=gold.numel(), answers=len(lengths), covered=n,
                     selected_eos=hits_eos, only_eos=all_eos, ties=tied)
    top = logits.gather(1, ids).float()
    gap = (top[:, 0] - top[:, 1]) * keep
    value = (torch.stack([x.sum() for x in gap.split(lengths)]) / per.clamp_min(1)).sum()
    return value, n, stats


class History:
    """G on the training device, small centered H and scalar slack on the host.

    The identity metric makes the large Gram constant between task boundaries.
    Reductions, the solver and b are double precision. Only the stored LoRA
    factors, coefficient tensors and original gradient rows use FP32.
    """
    def __init__(self, rho=None):
        if rho is not None and (not np.isfinite(rho) or rho <= 0):
            raise ValueError("Expected a positive coefficient cost")
        self.rho = rho
        self.g = None
        self.h = None
        self.b = np.zeros(0)
        self.origin = np.zeros(0)

    def _rebuild(self):
        # Use a single cast per boundary. Step-time GEMV can use the same copy.
        self.g64 = self.g.double()
        self.gram = (self.g64 @ self.g64.T).cpu().numpy()

    @torch.no_grad()
    def append(self, g, h, x, c, lr=3e-4, rms_limit=.10):
        if g.ndim != 2 or not len(g) or g.shape[1] != x.numel() or h.shape != (len(g), *c.shape):
            raise ValueError("Invalid calibration dimensions")
        gh = g.detach().float().contiguous()
        hh = center(h.detach().double()).reshape(len(h), -1).cpu().numpy()
        if not torch.isfinite(gh).all() or not np.isfinite(hh).all():
            raise ValueError("Nonfinite calibration")
        if self.rho is None:
            ratio = np.linalg.norm(hh, axis=1)/gh.double().norm(dim=1).cpu().numpy().clip(1e-30)
            # Equalize the median signed row sensitivity unless it would allow
            # RMS > rms_limit in c for the reference lr*sqrt(n_theta) radius.
            self.rho = max(float(np.median(ratio ** 2)), lr**2 * x.numel()/(rms_limit**2*c.numel()))
        offset = (gh.double() @ x.double()).cpu().numpy() + hh @ c.double().flatten().cpu().numpy()
        self.g = torch.cat([self.g, gh]) if self.g is not None else gh.clone()
        self.h = np.concatenate([self.h, hh]) if self.h is not None else hh.copy()
        self.b = np.concatenate([self.b, np.zeros(len(g))])
        self.origin = np.concatenate([self.origin, offset])
        self._rebuild()

    @torch.no_grad()
    def audit(self, x, c):
        if self.g is None:
            return 0.
        now = (self.g64 @ x.double()).cpu().numpy() + self.h @ c.double().flatten().cpu().numpy()
        return float(np.max(np.abs(now - self.origin - self.b)))

    def state(self):
        return dict(rho=self.rho, g=self.g.cpu() if self.g is not None else None,
                    h=torch.tensor(self.h) if self.h is not None else None,
                    b=torch.tensor(self.b), origin=torch.tensor(self.origin))

    @classmethod
    def load(cls, state, device):
        self = cls(state["rho"])
        if state["g"] is not None:
            self.g = state["g"].to(device)
            self.h = state["h"].cpu().numpy().copy()
            self.b = state["b"].cpu().numpy().copy()
            self.origin = state["origin"].cpu().numpy().copy()
            if len(self.g) != len(self.h) or self.b.shape != self.origin.shape or len(self.b) != len(self.h):
                raise ValueError("Incomplete history")
            self._rebuild()
        return self

    @torch.no_grad()
    def apply(self, x, proposal, c, grad, gc, *, mode="ours"):
        """Re-solve only on predicted conflict, charging the actual stored step.

        x, proposal, grad use the fixed concatenation of the original theta.
        c and gc have axes projection, call, rank. The Adam state has already
        advanced ONCE. An accepted proposal must not be re-added to x.
        """
        if mode not in ("ours", "shared", "plain"):
            raise ValueError(mode)
        u = proposal.double() - x.double()
        radius = float(torch.linalg.vector_norm(u))
        info = dict(radius=radius, conflicts=0, span=0, gain_joint=0., gain_shared=0.,
                    gain_fraction=0., iterations=0, z_norm=0., budget_used=0.,
                    violation=0., slack_min=0., proposal_damage=0., local_error=0.)
        if self.g is None:
            return proposal, c, info
        predicted = (self.g64 @ u).cpu().numpy()
        slack = np.maximum(0., self.b)
        conflicts = predicted + slack < 0.
        info.update(conflicts=int(conflicts.sum()), proposal_damage=float(max(0., -(predicted+slack).min())))
        if not conflicts.any() or mode == "plain":
            self.b += predicted
            info.update(budget_used=1. if radius else 0., slack_min=float(self.b.min()))
            return proposal, c, info
        s = -grad.double()
        t = -center(gc.double()).flatten().cpu().numpy()
        dot = (self.g64 @ s).cpu().numpy()
        sqnorm = float(s @ s)
        pair = constrained_pair(self.gram, dot, sqnorm, self.h, t, conflicts, self.b, radius, self.rho)
        chosen = pair.joint if mode == "ours" else pair.shared
        z = torch.as_tensor(pair.z, device=c.device).view_as(c) if mode == "ours" else torch.zeros_like(c)
        v = s * chosen.scale + torch.as_tensor(chosen.coef, device=x.device) @ self.g64
        y = (x.double() + v).to(x.dtype)
        new_c = center(c.double() + z).to(c.dtype) if np.any(pair.z) and mode == "ours" else c
        actual = y.double() - x.double()
        z_real = (new_c.double() - c.double()).flatten().cpu().numpy()
        change = (self.g64 @ actual).cpu().numpy() + self.h @ z_real
        self.b += change
        used = math.sqrt(float(actual @ actual) + self.rho * (z_real @ z_real))
        floor = np.minimum(0., pair.shared.change)
        violation = float(max(0., (floor - change).max()))
        gain = float(float(actual @ s) + t @ z_real)
        scale = max(1e-30, radius*math.sqrt(sqnorm+(t@t)/self.rho))
        info.update(gain_shared=pair.shared.gain, gain_joint=pair.joint.gain,
                    gain_fraction=(pair.joint.gain-pair.shared.gain)/scale,
                    gain_written=gain, local_error=float(np.max(np.abs(chosen.change-change))),
                    violation=violation, slack_min=float(self.b.min()), z_norm=float(np.linalg.norm(z_real)),
                    span=pair.span, budget_used=used/max(1e-30, radius),
                    iterations=pair.shared.iterations + pair.joint.iterations)
        # Allow storage rounding only. Include absolute bounds near zero-radius
        # steps, for which a relative comparison alone is ill-conditioned.
        dx = float((actual-v).norm())
        dz = float(np.linalg.norm(z_real-z.flatten().cpu().numpy()))
        tol = np.sqrt(self.gram.diagonal())*dx + np.linalg.norm(self.h, axis=1)*dz
        if (not np.isfinite(self.b).all() or not math.isfinite(gain)
                or np.any(floor - change > tol+1e-7*(1.+np.abs(floor)))
                or used > radius + dx + math.sqrt(self.rho)*dz + 1e-8
                or gain + 1e-8*(1+scale) + math.sqrt(sqnorm)*dx + np.linalg.norm(t)*dz < pair.shared.gain):
            raise ArithmeticError("Invalid realized step")
        return y, new_c, info

"""Protected-space low-rank updates, with tied or untied loop occurrences."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .inflora_layer import InfLoRALinear


@dataclass(frozen=True)
class Proposal:
    directions: torch.Tensor
    step: torch.Tensor
    gain: float
    metrics: dict


def protected_basis(memory, like):
    n = like.shape[-1]
    if memory is None:
        return like.new_empty(n, 0)
    v = memory.vectors.to(like)
    if v.shape[0] != n:
        raise ValueError("Memory width differs from projection")
    if memory.mode == 'remove':
        return v
    if not v.shape[1]:
        return torch.eye(n, device=v.device, dtype=v.dtype)
    return torch.linalg.qr(v, mode='complete').Q[:, v.shape[1]:]


@torch.no_grad()
def solve(gradient, history, memory, mode, *, rank=2, relative_ridge=0.01):
    """Solve one projection. Returned step times directions has unit true regularized cost.

    We eigendecompose the output Gram matrix instead of materializing a full
    SVD of the wide concatenation. All contractions and solves use FP64.
    """
    if mode not in ('ours', 'pooled', 'tied') or rank < 1 or relative_ridge < 0:
        raise ValueError('Invalid direction selection')
    g = gradient.double()
    d, height, width = g.shape
    if history.shape != (d, width, width) or not torch.isfinite(g).all():
        raise ValueError('Bad calibration inputs')
    u = protected_basis(memory, g)
    n = u.size(1)
    stats = dict(protected_dim=n, ridge=0., response=0., blocked_fraction=0.,
                 depth_dispersion=0., coherence=0., effective_rank=0)
    def empty():
        return Proposal(gradient.new_empty(d, 0, width), gradient.new_empty(height, 0), 0., stats)
    if not n:
        return empty()
    h = g @ u
    s = u.mT @ history.to(g) @ u
    s = 0.5 * (s + s.mT)
    if not torch.isfinite(s).all():
        raise ValueError('Nonfinite historical moment')
    energy = h.square().sum()
    stats.update(blocked_fraction=float(energy / g.square().sum().clamp_min(1e-30)),
                 depth_dispersion=float((s-s.mean(0)).square().sum() / s.square().sum().clamp_min(1e-30)),
                 coherence=float(h.sum(0).square().sum() / (d*energy).clamp_min(1e-30)))
    ridge = max(1e-10, relative_ridge * float(s.diagonal(dim1=1, dim2=2).mean())) if relative_ridge else 0.
    stats['ridge'] = ridge
    cost = s.clone()
    cost.diagonal(dim1=1, dim2=2).add_(ridge)
    if mode == 'tied':
        grad, metric = h.sum(0, keepdim=True), cost.sum(0, keepdim=True)
    elif mode == 'pooled':
        grad, metric = h, cost.mean(0, keepdim=True)
    else:
        grad, metric = h, cost
    # Do not turn roundoff from an orthogonal projection into a unit row.
    resolution = 8 * max(torch.finfo(gradient.dtype).eps, width * torch.finfo(g.dtype).eps)
    if grad.square().sum() <= (d if mode == 'tied' else 1) * resolution**2 * g.square().sum():
        return empty()
    # K^-1 H^T. The pooled Cholesky is broadcast across all occurrences.
    inverse_grad = torch.cholesky_solve(grad.mT, torch.linalg.cholesky(metric))
    gram = (grad @ inverse_grad).sum(0)
    values, vectors = torch.linalg.eigh(0.5 * (gram + gram.mT))
    take = min(rank, int((values > values[-1].clamp_min(0) * 1e-12).sum()))
    if take == 0:
        return empty()
    # Each unnormalized right factor already contains the singular value.
    left = vectors[:, -take:].flip(1)
    r = (inverse_grad @ left).mT
    if mode == 'tied':
        r = r.expand(d, -1, -1)
    scales = r.square().sum(-1).mean(0).sqrt()
    r = r / scales[None, :, None]
    rows = r @ u.mT
    b = -left * scales
    # Re-evaluate all proposals in the true, unpooled historical metric.
    # Orthogonal output columns make this a weighted sum of row energies.
    def value(m):
        return (((r @ m) * r).sum((0, 2)) * scales.square()).sum()
    budget = value(cost)
    b = b / budget.sqrt()
    gain = -((h @ r.mT) * b).sum()
    if not torch.isfinite(gain) or gain <= 0:
        raise ValueError('No finite descent under historical metric')
    stats.update(response=float(value(s) / budget), effective_rank=take)
    return Proposal(rows.to(gradient).contiguous(), b.to(gradient).contiguous(), float(gain), stats)


class ReuseLinear(InfLoRALinear):
    """One trainable output matrix. Committed weights folded in FP32 per depth."""
    def __init__(self, base, current_step):
        super().__init__(base)
        self.current_step = current_step

    @property
    def active_rank(self):
        return 0 if self.input_factor is None else self.input_factor.shape[-2]

    @torch.no_grad()
    def start_task(self, directions):
        if directions.ndim == 2:
            return super().start_task(directions)
        if (self.input_factor is not None or directions.ndim != 3 or directions.size(0) != 4
                or directions.size(2) != self.base.in_features or not directions.is_floating_point()):
            raise ValueError('Invalid per-occurrence input factor')
        self.input_factor = directions.detach().to(self.base.weight.device, dtype=torch.float32, copy=True)
        if self.active_rank:
            self.output_factor = nn.Parameter(self.input_factor.new_zeros(self.base.out_features, self.active_rank))

    @torch.no_grad()
    def _rebuild_merged_weight(self):
        if not any(a.ndim == 3 for a, _ in self.updates):
            return super()._rebuild_merged_weight()
        w = self.base.weight
        self.merged_weight = w.new_empty(4, *w.shape)
        with torch.autocast(device_type=w.device.type, enabled=False):
            for i in range(4):
                delta = torch.zeros_like(w, dtype=torch.float32)
                for a, b in self.updates:
                    ai = a[i] if a.ndim == 3 else a
                    delta.addmm_(b.to(delta), ai.to(delta))
                self.merged_weight[i].copy_(delta.add_(w))

    def forward(self, x):
        i = self.current_step() - 1
        weight = self.merged_weight
        if weight is None:
            weight = self.base.weight
        result = F.linear(x, weight[i] if weight.ndim == 3 else weight, self.base.bias)
        if self.output_factor is not None:
            a = self.input_factor
            result = result + F.linear(F.linear(x, (a[i] if a.ndim == 3 else a).to(x.dtype)),
                                       self.output_factor.to(x.dtype))
        return result

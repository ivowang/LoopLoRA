"""Prompt-conditioned cross-loop working memory and its continual-learning constraint."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def rms(x: Tensor) -> Tensor:
    return x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def prompt_matrix(hidden: int, width: int, seed=11) -> Tensor:
    return torch.randn(width, hidden, generator=torch.Generator(device="cpu").manual_seed(seed),
                       device="cpu", dtype=torch.float32)


def make_keys(states: Tensor, attention: Tensor, matrix: Tensor) -> Tensor:
    """Use only the frozen first loop of the prompt. No fitted statistics."""
    with torch.autocast(states.device.type, enabled=False):
        x = states.float()
        masked = (x / rms(x)).tanh().masked_fill(~attention.bool().unsqueeze(-1), 0.)
        pooled = masked.sum(1) / attention.sum(1, keepdim=True)
        return F.normalize(F.linear(pooled, matrix), dim=1)


class Controller(nn.Module):
    def __init__(self, hidden, width, device):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3 * hidden, width, device=device, dtype=torch.float32))

    def forward(self, keys):
        with torch.autocast(keys.device.type, enabled=False):
            return F.linear(keys.float(), self.weight)


def write_mask(prefix_lengths: Tensor, attention: Tensor) -> Tensor:
    positions = torch.arange(attention.size(1), device=attention.device)
    return attention.bool() & (positions >= prefix_lengths[:, None] - 1)


class LoopMemory:
    """Lives for one forward, never across batches or decoding steps."""

    def __init__(self, control, valid, writes):
        self.b, self.a, logits = control.chunk(3, dim=-1)
        self.rho = logits.sigmoid()
        self.valid = valid.unsqueeze(-1)
        self.left = writes
        self.state = 0.

    def write(self, hidden):
        if self.left <= 0:
            raise RuntimeError("Unexpected extra loop write.")
        self.left -= 1
        x = hidden.float()
        s = rms(x)
        self.state = self.rho * self.state + (1. - self.rho) * (x / s)
        value = x + s * (self.b + self.a * self.state)
        return torch.where(self.valid, value.to(hidden.dtype), hidden)

    def check(self):
        if self.left:
            raise RuntimeError(f"Missing {self.left} recurrent writes.")


@dataclass
class History:
    C: Tensor
    S: Tensor
    c: Tensor

    @classmethod
    def zeros(cls, matrix):
        width = matrix.size(1)
        return cls(*(matrix.new_zeros(shape, dtype=torch.float64)
                     for shape in ((width, width), matrix.shape, ())))

    @torch.no_grad()
    def add(self, matrix: Tensor, keys: Tensor):
        if keys.ndim != 2 or not len(keys):
            raise ValueError("Empty or invalid training keys.")
        keys = keys.double()
        moment = (keys.T @ keys) / len(keys)
        center = matrix.double()
        weighted = center @ moment
        self.C.add_(moment)
        self.S.add_(weighted)
        self.c.add_(torch.sum(weighted * center))

    def risk(self, matrix):
        x = matrix.double()
        return (((x @ self.C - 2 * self.S) * x).sum() + self.c) / len(x)

    def export(self):
        return {k: value.detach().cpu().clone() for k, value in vars(self).items()}


class Budget:
    """Euclidean projection in controller coordinates. Eigensystem is fixed within a task."""

    @torch.no_grad()
    def __init__(self, history: History, radius: float):
        if not radius > 0:
            raise ValueError("A positive drift budget is required.")
        self.history, self.radius = history, radius
        self.limit = radius**2 * len(history.S)
        values, vectors = torch.linalg.eigh(history.C)
        keep = values > (1e-13 * values[-1])
        self.val = values[keep]
        self.V = vectors[:, keep]
        self.A = history.S @ self.V
        self.floor = history.c - (self.A.square().sum(0) / self.val).sum()
        if self.floor > self.limit + 1e-9 or self.floor < -1e-8 or not torch.isfinite(self.floor):
            raise ValueError("Invalid history or no feasible controller.")
        self.brackets = 2. ** torch.arange(-48, 81, dtype=torch.float64, device=values.device)
        self.grid = torch.arange(1, 65, dtype=torch.float64, device=values.device) / 64.

    def _multiplier(self, energy, allowance):
        # Logarithmic bracketing then parallel bisection. One GPU synchronization at the end.
        def bracket(points, start):
            residual = (energy / (1. + points[:, None] * self.val).square()).sum(1)
            index = (residual > allowance).sum().clamp_max(len(points) - 1).view(1)
            lo = torch.where(index > 0, points.gather(0, (index - 1).clamp_min(0)), start)
            return lo, points.gather(0, index)

        low, high = bracket(self.brackets, 0.)
        for _ in range(7):
            low, high = bracket(low + (high - low) * self.grid, low)
        return high

    @torch.no_grad()
    def project_(self, matrix):
        if not self.val.numel():
            return 0., 0.
        x = matrix.double()
        normal = (x @ self.V) * self.val - self.A
        energy = normal.square().sum(0) / self.val
        risk = float((self.floor + energy.sum()).clamp_min(0.))
        if risk <= self.limit:
            return 0., (risk / len(matrix)) ** .5
        # Reserve a small margin for converting the projected point back to FP32.
        allowance = (self.limit - self.floor).clamp_min(0.)
        for margin in (1e-6, 1e-5, 1e-4, 1e-3):
            tau = self._multiplier(energy, allowance * (1. - margin))
            proposal = x - (normal * (tau / (1 + tau * self.val))) @ self.V.T
            matrix.copy_(proposal)
            post = float(self.history.risk(matrix).clamp_min(0.))
            if post <= self.radius**2:
                return float(tau), post ** .5
        raise FloatingPointError("Controller outside cumulative budget after projection.")


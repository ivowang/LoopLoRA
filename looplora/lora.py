"""Plain sequential LoRA with a fixed rank shared across stages."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import Basis


class _LoRAFactors(nn.Module):
    def __init__(self, a: Tensor, b: Tensor):
        super().__init__()
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)


class LoRAAdapter(nn.Module):
    """Train the same low-rank update at every stage and every loop step."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device):
        super().__init__()
        if basis.kind != "static":
            raise ValueError("Plain LoRA uses a static basis.")
        self.in_features = in_features
        self.out_features = out_features
        self.branches = nn.ModuleList()
        self.register_buffer("_anchor", torch.empty(0, device=device, dtype=torch.float32), persistent=False)
        self._folded = None

    def start_task(self, rank: int) -> None:
        if rank < 1 or (self.branches and rank != self.branches[0].a.shape[0]):
            raise ValueError("Plain LoRA requires a positive rank fixed across tasks.")
        if not self.branches:
            a = self._anchor.new_empty((rank, self.in_features))
            b = self._anchor.new_zeros((self.out_features, rank))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.branches.append(_LoRAFactors(a, b))
        self.branches.requires_grad_(True)
        self._folded = None

    def finish_task(self) -> None:
        self.branches.requires_grad_(False)
        for parameter in self.branches.parameters():
            parameter.grad = None

    def dense_update(self) -> Tensor:
        if not self.branches:
            return self._anchor.new_zeros((self.out_features, self.in_features))
        branch, = self.branches
        # Alpha equals the rank, giving unit scaling in both inference paths.
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            return branch.b @ branch.a

    @torch.no_grad()
    def set_folded(self, enabled: bool) -> None:
        self._folded = self.dense_update() if enabled else None

    def forward(self, x: Tensor, step: int) -> Tensor:
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if self._folded is not None:
            return F.linear(x, self._folded.to(x.dtype))
        if not self.branches:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        branch, = self.branches
        return F.linear(F.linear(x, branch.a.to(x.dtype)), branch.b.to(x.dtype))

    def export(self) -> dict:
        return {"branches": [{name: parameter.detach().cpu().clone()
                              for name, parameter in branch.named_parameters()}
                             for branch in self.branches]}

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        records = payload["branches"]
        if len(records) > 1:
            raise ValueError("Plain LoRA can only restore one factor pair per projection.")
        branches = nn.ModuleList()
        if records:
            a, b = records[0]["a"], records[0]["b"]
            if (a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != self.in_features
                    or b.shape != (self.out_features, a.shape[0])):
                raise ValueError("Plain LoRA checkpoint has incompatible factor shapes.")
            branch = _LoRAFactors(a.to(self._anchor).clone(), b.to(self._anchor).clone())
            branches.append(branch.requires_grad_(False))
        self.branches = branches
        self._folded = None

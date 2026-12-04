"""O-LoRA's released Q/V adapter with an input-factor orthogonality penalty."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import Basis


_ALPHA = 32
_DROPOUT = 0.1


class _OLoRABranch(nn.Module):
    def __init__(self, a: Tensor, b: Tensor):
        super().__init__()
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)


class OLoRAAdapter(nn.Module):
    """Use a fixed-rank branch per task and retain the frozen input factors."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device):
        super().__init__()
        if basis.kind != "static":
            raise ValueError("O-LoRA uses a static basis.")
        self.in_features = in_features
        self.out_features = out_features
        self.branches = nn.ModuleList()
        self.register_buffer("_anchor", torch.empty(0, device=device, dtype=torch.float32), persistent=False)
        self._active = False
        self._folded = None

    def start_task(self, rank: int) -> None:
        if self._active:
            raise RuntimeError("Finish the active O-LoRA task before starting another.")
        if rank < 1 or (self.branches and rank != self.branches[0].a.shape[0]):
            raise ValueError("O-LoRA requires a positive rank fixed across tasks.")
        a = self._anchor.new_empty((rank, self.in_features))
        b = self._anchor.new_zeros((self.out_features, rank))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.branches.append(_OLoRABranch(a, b))
        self._active = True
        self._folded = None

    def finish_task(self) -> None:
        if self._active:
            branch = self.branches[-1].requires_grad_(False)
            for parameter in branch.parameters():
                parameter.grad = None
            self._active = False

    def orthogonality_penalty(self) -> Tensor:
        if not self._active or len(self.branches) < 2:
            return self._anchor.new_zeros(())
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            history = torch.cat([branch.a for branch in list(self.branches)[:-1]], dim=0)
            # The released trainer sums absolute entries of the cross-task Gram matrix.
            return (history @ self.branches[-1].a.T).abs().sum()

    def dense_update(self) -> Tensor:
        delta = self._anchor.new_zeros((self.out_features, self.in_features))
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            for branch in self.branches:
                delta = delta + (_ALPHA / branch.a.shape[0]) * (branch.b @ branch.a)
        return delta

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

        # Both paths use the same dropout draw, as in the released LoRA layer.
        inputs = F.dropout(x.to(self._anchor.dtype), p=_DROPOUT, training=self.training)
        scale = _ALPHA / self.branches[0].a.shape[0]
        branches = list(self.branches)
        history = branches[:-1] if self._active else branches
        updates = []
        if history:
            a = torch.cat([branch.a for branch in history], dim=0)
            b = torch.cat([branch.b for branch in history], dim=1)
            updates.append(scale * F.linear(F.linear(inputs, a), b))
        if self._active:
            fresh = branches[-1]
            updates.append(scale * F.linear(F.linear(inputs, fresh.a), fresh.b))
        return sum(updates).to(x.dtype)

    def export(self) -> dict:
        return {
            "branches": [{name: parameter.detach().cpu().clone()
                          for name, parameter in branch.named_parameters()}
                         for branch in self.branches],
        }

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        branches = nn.ModuleList()
        for record in payload["branches"]:
            a, b = record["a"], record["b"]
            if a.ndim != 2 or a.shape[1] != self.in_features or b.shape != (self.out_features, a.shape[0]):
                raise ValueError("O-LoRA checkpoint has incompatible factor shapes.")
            if a.shape[0] < 1 or (branches and a.shape[0] != branches[0].a.shape[0]):
                raise ValueError("O-LoRA checkpoint has inconsistent ranks.")
            branch = _OLoRABranch(a.to(self._anchor).clone(), b.to(self._anchor).clone())
            branches.append(branch.requires_grad_(False))
        self.branches = branches
        self._active = False
        self._folded = None

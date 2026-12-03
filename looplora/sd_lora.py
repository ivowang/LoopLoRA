"""SD-LoRA with Frobenius-normalized directions and shared task amplitudes."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import Basis, LowRankBranch, ProjectionAdapter


def _direction_norm(branch: LowRankBranch) -> Tensor:
    with torch.autocast(device_type=branch.a.device.type, enabled=False):
        a, b = branch.a.double(), branch.b.double()
        norm_squared = ((b.T @ b) * (a @ a.T)).sum()
        return norm_squared.clamp_min(torch.finfo(branch.a.dtype).tiny).sqrt().to(branch.a)


class SDLoRAAdapter(ProjectionAdapter):
    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device):
        if basis.kind != "static":
            raise ValueError("SD-LoRA uses a static basis.")
        super().__init__(in_features, out_features, basis, device=device)

    def start_task(self, rank: int, *, amplitude: nn.Parameter) -> None:
        if amplitude.shape != (1,) or amplitude.dtype != torch.float32 or amplitude.device != self.history.device:
            raise ValueError("SD-LoRA requires a shared FP32 scalar amplitude on the projection's device.")
        super().start_task(rank)
        branch = self.branches[-1]
        # Zero shared amplitude keeps the stage-start function unchanged.
        nn.init.kaiming_uniform_(branch.b, a=math.sqrt(5))
        branch.c = amplitude

    @torch.no_grad()
    def finish_task(self) -> None:
        if self._new_from < len(self.branches):
            branch = self.branches[-1]
            branch.b.div_(_direction_norm(branch))
        self._new_from = len(self.branches)
        for branch in self.branches:
            branch.requires_grad_(False)

    def _scaled_output_factor(self, branch: LowRankBranch) -> Tensor:
        scale = branch.c
        if self._new_from < len(self.branches) and branch is self.branches[-1]:
            scale = scale / _direction_norm(branch)
        return branch.b * scale

    def _apply_branches(self, x, _psi, branches):
        a = torch.cat([branch.a for branch in branches], dim=0)
        b = torch.cat([self._scaled_output_factor(branch) for branch in branches], dim=1)
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    def dense_endpoints(self) -> Tensor:
        delta = self.history.new_zeros((self.out_features, self.in_features), dtype=torch.float32)
        with torch.autocast(device_type=delta.device.type, enabled=False):
            for branch in self.branches:
                delta = delta + self._scaled_output_factor(branch) @ branch.a
        return delta.unsqueeze(0)

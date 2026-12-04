"""SD-LoRA with Frobenius-normalized directions and shared task amplitudes."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import Basis


class _SDLoRABranch(nn.Module):
    def __init__(self, in_features, out_features, rank, amplitudes, device, *, learn_amplitude):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        self.c = nn.Parameter(torch.tensor(amplitudes, device=device, dtype=torch.float32),
                              requires_grad=learn_amplitude)
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))


def _direction_norm(branch: _SDLoRABranch) -> Tensor:
    with torch.autocast(device_type=branch.a.device.type, enabled=False):
        a, b = branch.a.double(), branch.b.double()
        norm_squared = ((b.T @ b) * (a @ a.T)).sum()
        return norm_squared.clamp_min(torch.finfo(branch.a.dtype).tiny).sqrt().to(branch.a)


class SDLoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device):
        super().__init__()
        if basis.kind != "static":
            raise ValueError("SD-LoRA uses a static basis.")
        self.in_features = in_features
        self.out_features = out_features
        self.basis = basis
        self.branches = nn.ModuleList()
        # Keep the statistics layout used by existing SD-LoRA stage archives.
        options = {"device": device, "dtype": torch.float64}
        self.register_buffer("history", torch.zeros(1, 1, **options))
        self.register_buffer("moment", torch.empty(0, 1, **options))
        self.register_buffer("constant", torch.zeros((), **options))
        self.register_buffer("latest", torch.empty(0, 1, **options))
        self.register_buffer("own_grams", torch.empty(0, 1, 1, **options))
        self.register_buffer("own_refs", torch.empty(0, 1, **options))
        self._new_from = 0
        self._calibrations = 0
        self._folded = None

    def start_task(self, rank: int, *, amplitude: nn.Parameter) -> None:
        if amplitude.shape != (1,) or amplitude.dtype != torch.float32 or amplitude.device != self.history.device:
            raise ValueError("SD-LoRA requires a shared FP32 scalar amplitude on the projection's device.")
        if rank < 1:
            raise ValueError("Adapter rank must be positive.")
        self._folded = None
        self._new_from = len(self.branches)
        for branch in self.branches:
            branch.a.requires_grad_(False)
            branch.b.requires_grad_(False)
            branch.c.requires_grad_(True)
        branch = _SDLoRABranch(self.in_features, self.out_features, rank, [1.], self.history.device,
                               learn_amplitude=True)
        self.branches.append(branch)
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

    def _scaled_output_factor(self, branch: _SDLoRABranch) -> Tensor:
        scale = branch.c
        if self._new_from < len(self.branches) and branch is self.branches[-1]:
            scale = scale / _direction_norm(branch)
        return branch.b * scale

    def dense_update(self) -> Tensor:
        delta = self.history.new_zeros((self.out_features, self.in_features), dtype=torch.float32)
        with torch.autocast(device_type=delta.device.type, enabled=False):
            for branch in self.branches:
                delta = delta + self._scaled_output_factor(branch) @ branch.a
        return delta

    @torch.no_grad()
    def set_folded(self, enabled: bool) -> None:
        self._folded = self.dense_update().detach() if enabled else None

    def forward(self, x: Tensor, step: int) -> Tensor:
        if step < 1 and (self._folded is not None or self.branches):
            raise ValueError("Loop steps are one-based.")
        if self._folded is not None:
            return F.linear(x, self._folded.to(x.dtype))
        if not self.branches:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        a = torch.cat([branch.a for branch in self.branches], dim=0)
        b = torch.cat([self._scaled_output_factor(branch) for branch in self.branches], dim=1)
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    def export(self) -> dict:
        return {
            "branches": [{name: parameter.detach().cpu().clone()
                          for name, parameter in branch.named_parameters()}
                         for branch in self.branches],
            "statistics": {name: value.detach().cpu().clone() for name, value in self.named_buffers()},
            "calibrations": self._calibrations,
        }

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        self.branches = nn.ModuleList()
        self._folded = None
        for record in payload["branches"]:
            branch = _SDLoRABranch(self.in_features, self.out_features, record["a"].shape[0],
                                   record["c"].tolist(), self.history.device, learn_amplitude=False)
            self.branches.append(branch)
            branch.load_state_dict(record)
            branch.requires_grad_(False)
        for name, value in payload["statistics"].items():
            if name not in self._buffers:
                raise ValueError(f"Unknown adapter statistic: {name}")
            setattr(self, name, value.to(getattr(self, name)).clone())
        self._new_from = len(self.branches)
        self._calibrations = payload.get("calibrations", len(self.own_refs))

"""Static InfLoRA updates and recurrent input statistics."""

import torch
from torch import nn
from torch.nn import functional as F

from looplora.inflora import Subspace


class InfLoRALinear(nn.Module):
    """Frozen linear weight with committed InfLoRA updates and one active branch."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.register_buffer("merged_weight", None, persistent=False)
        self.register_buffer("input_factor", None, persistent=False)
        self.register_parameter("output_factor", None)
        self.subspace = None
        self.updates = []

    @property
    def active_rank(self):
        return 0 if self.input_factor is None else self.input_factor.shape[0]

    @torch.no_grad()
    def start_task(self, directions):
        if self.input_factor is not None:
            raise RuntimeError("Finish the active InfLoRA task before starting another.")
        if (directions.ndim != 2 or directions.shape[1] != self.base.in_features
                or directions.shape[0] > directions.shape[1] or not directions.is_floating_point()):
            raise ValueError("InfLoRA directions must be a rank-by-input-width floating-point matrix.")
        self.input_factor = directions.detach().to(device=self.base.weight.device, dtype=torch.float32, copy=True)
        if self.active_rank:
            self.output_factor = nn.Parameter(self.input_factor.new_zeros(self.base.out_features, self.active_rank))

    @torch.no_grad()
    def _rebuild_merged_weight(self):
        if not self.updates:
            self.merged_weight = None
            return
        weight = self.base.weight
        with torch.autocast(device_type=weight.device.type, enabled=False):
            delta = torch.zeros_like(weight, dtype=torch.float32)
            for a, b in self.updates:
                delta.addmm_(b.to(delta), a.to(delta))
            self.merged_weight = delta.add_(weight).to(weight.dtype)

    @torch.no_grad()
    def finish_task(self):
        if self.output_factor is not None:
            self.updates.append((self.input_factor.to("cpu", copy=True),
                                 self.output_factor.detach().to("cpu", copy=True)))
            self._rebuild_merged_weight()
        self.input_factor = None
        self.output_factor = None

    def set_folded(self, enabled):
        if enabled and self.output_factor is not None:
            raise RuntimeError("Commit the InfLoRA training update before folded evaluation.")

    def forward(self, x):
        weight = self.base.weight if self.merged_weight is None else self.merged_weight
        result = F.linear(x, weight, self.base.bias)
        if self.output_factor is not None:
            projected = F.linear(x, self.input_factor.to(x.dtype))
            result = result + F.linear(projected, self.output_factor.to(x.dtype))
        return result

    def export(self):
        if self.input_factor is not None:
            raise RuntimeError("InfLoRA checkpoints require a finished task.")
        memory = self.subspace
        return {
            "updates": [(a.clone(), b.clone()) for a, b in self.updates],
            "subspace": None if memory is None else {
                "vectors": memory.vectors.detach().to("cpu", copy=True),
                "mode": memory.mode,
            },
        }

    @torch.no_grad()
    def restore(self, state):
        self.input_factor = None
        self.output_factor = None
        self.updates = [(a.detach().to("cpu", copy=True), b.detach().to("cpu", copy=True))
                        for a, b in state["updates"]]
        self._rebuild_merged_weight()
        memory = state["subspace"]
        self.subspace = None if memory is None else Subspace(memory["vectors"].to(self.base.weight.device, copy=True),
                                                             memory["mode"])

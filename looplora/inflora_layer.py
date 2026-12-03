"""One merged InfLoRA weight and a trainable branch for the current task."""

import torch
from torch import nn
from torch.nn import functional as F

from looplora.adapters import AdaptedLinear
from looplora.inflora import Subspace


class InfLoRALinear(AdaptedLinear):
    def __init__(self, base, basis, read_step, slices=()):
        if slices or basis.kind != "static":
            raise ValueError("InfLoRA expects an individual static Q or V projection.")
        super().__init__(base, basis, read_step)
        self.register_buffer("merged_weight", None, persistent=False)
        self.subspace = None
        # Small CPU factors reconstruct the sequence of merges on resume.
        self.updates = []

    @property
    def part(self):
        return self.parts["all"]

    @torch.no_grad()
    def start_task(self, directions):
        if self.part.branches:
            raise RuntimeError("Merge the active InfLoRA branch before starting another task.")
        if directions.shape[0]:
            self.part.start_task(directions.shape[0], learn_amplitude=False)
            branch = self.part.branches[0]
            branch.a.copy_(directions)
            branch.a.requires_grad_(False)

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
            # Round only after adding the accumulated update to the immutable base.
            self.merged_weight = delta.add_(weight).to(weight.dtype)

    @torch.no_grad()
    def finish_task(self):
        if self.part.branches:
            branch = self.part.branches[0]
            self.updates.append((branch.a.detach().to("cpu", copy=True), branch.b.detach().to("cpu", copy=True)))
            self._rebuild_merged_weight()
            self.part.branches = nn.ModuleList()

    def set_folded(self, enabled):
        if enabled and self.part.branches:
            raise RuntimeError("Commit the InfLoRA training update before folded evaluation.")

    def forward(self, x):
        weight = self.base.weight if self.merged_weight is None else self.merged_weight
        base = F.linear(x, weight, self.base.bias)
        return base + self.part(x, 1) if self.part.branches else base

    def export(self):
        if self.part.branches:
            raise RuntimeError("InfLoRA checkpoints require a committed merged weight.")
        memory = self.subspace
        return {
            "updates": list(self.updates),
            "subspace": None if memory is None else {
                "vectors": memory.vectors.detach().to("cpu", copy=True),
                "mode": memory.mode,
            },
        }

    def restore(self, state):
        self.part.branches = nn.ModuleList()
        self.updates = [(a.detach().to("cpu", copy=True), b.detach().to("cpu", copy=True))
                        for a, b in state["updates"]]
        self._rebuild_merged_weight()
        memory = state["subspace"]
        self.subspace = None if memory is None else Subspace(memory["vectors"].to(self.base.weight.device),
                                                            memory["mode"])

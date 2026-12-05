from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Basis:
    kind: str
    train_depth: int
    half_life: float = 2.0
    continuation: str = "last"

    def __post_init__(self):
        if self.kind not in {"static", "independent"}:
            raise ValueError(f"Invalid basis: {self.kind}")
        if self.train_depth < 1 or self.half_life <= 0:
            raise ValueError("Depth and half-life must be positive.")
        if self.continuation not in {"last", "zero"}:
            raise ValueError(f"Invalid continuation: {self.continuation}")


class AdaptedLinear(nn.Module):
    """Adapt all or selected contiguous output rows of a frozen projection."""

    def __init__(self, base: nn.Linear, basis: Basis, read_step: Callable[[], int],
                 slices: tuple[tuple[str, int, int], ...] = (), *, part_type: Callable[..., nn.Module]):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.basis = basis
        self.read_step = read_step
        self.slices = slices or (("all", 0, base.out_features),)
        if any(not 0 <= start < end <= base.out_features for _, start, end in self.slices):
            raise ValueError("Adapter slice is outside the projection.")
        if any(a[2] > b[1] for a, b in zip(self.slices, self.slices[1:])):
            raise ValueError("Adapter slices must be ordered and disjoint.")
        self.parts = nn.ModuleDict({name: part_type(base.in_features, end - start, basis, device=base.weight.device)
                                    for name, start, end in self.slices})
        self._merged_base = None

    def start_task(self, rank: int, **kwargs):
        self.set_folded(False)
        for part in self.parts.values():
            part.start_task(rank, **kwargs)

    def finish_task(self, **kwargs):
        for part in self.parts.values():
            part.finish_task(**kwargs)

    @torch.no_grad()
    def set_folded(self, enabled: bool):
        self._merged_base = None
        static = self.basis.kind == "static"
        for part in self.parts.values():
            part.set_folded(enabled and not static)
        if enabled and static:
            base = self.base.weight.detach().clone()
            for name, start, end in self.slices:
                delta = self.parts[name].dense_update()
                base[start:end] = (base[start:end].float() + delta).to(base.dtype)
            self._merged_base = base

    def forward(self, x):
        step = self.read_step()
        if self._merged_base is not None:
            return F.linear(x, self._merged_base, self.base.bias)
        base = self.base(x)
        if all(not part.branches and getattr(part, "probe", None) is None and part._folded is None
               for part in self.parts.values()):
            return base
        pieces = []
        cursor = 0
        for name, start, end in self.slices:
            if start > cursor:
                pieces.append(base[..., cursor:start])
            pieces.append(base[..., start:end] + self.parts[name](x, step))
            cursor = end
        if cursor < self.base.out_features:
            pieces.append(base[..., cursor:])
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)

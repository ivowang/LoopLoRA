from collections.abc import Callable
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Basis:
    kind: str
    train_depth: int
    half_life: float = 2.0
    continuation: str = "last"

    def __post_init__(self):
        if self.kind not in {"static", "exponential", "bins", "independent", "three"}:
            raise ValueError(f"Invalid basis: {self.kind}")
        if self.train_depth < 1 or self.half_life <= 0:
            raise ValueError("Depth and half-life must be positive.")
        if self.continuation not in {"last", "zero"}:
            raise ValueError(f"Invalid continuation: {self.continuation}")

    @property
    def size(self):
        return {"static": 1, "exponential": 2, "bins": 2,
                "independent": self.train_depth, "three": 3}[self.kind]

    def weights(self, step: int) -> tuple[float, ...]:
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if self.kind == "static":
            return (1.0,)
        if self.kind == "bins":
            early = float(step <= self.train_depth // 2)
            return early, 1.0 - early
        if self.kind == "independent":
            index = min(step, self.train_depth) if self.continuation == "last" else step
            return tuple(float(i == index) for i in range(1, self.size + 1))
        q = 2 ** (-(step - 1) / self.half_life)
        if self.kind == "three":
            return 1.0, q, q ** 0.5
        return q, 1.0 - q


def uniform_gram(gram: Tensor, basis: Basis, *, source: Tensor | None = None) -> Tensor:
    design = gram.new_tensor([basis.weights(t) for t in range(1, basis.train_depth + 1)]).double()
    q = design.T @ design / basis.train_depth
    inverse = torch.linalg.pinv(q, hermitian=True)
    strength = (inverse * gram.double()).sum()
    visible_rank = (inverse * q).sum()
    if source is None:
        return (q * (strength / visible_rank)).to(gram.dtype)
    source_strength = (inverse * source.double()).sum()
    if source_strength <= 0:
        return (q * (strength / visible_rank)).to(gram.dtype)
    return (source * (strength / source_strength)).to(gram.dtype)


class LowRankBranch(nn.Module):
    def __init__(self, in_features, out_features, rank, amplitudes, device, *, learn_amplitude):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))
        self.c = nn.Parameter(torch.tensor(amplitudes, device=device, dtype=torch.float32),
                              requires_grad=learn_amplitude)
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    @torch.no_grad()
    def normalize(self) -> bool:
        with torch.autocast(device_type=self.a.device.type, enabled=False):
            a, b = self.a.double(), self.b.double()
            norm = ((b.T @ b) * (a @ a.T)).sum().clamp_min(0).sqrt()
        if norm == 0:
            return False
        self.b.div_(norm)
        self.c.mul_(norm)
        return True


class ProjectionAdapter(nn.Module):
    """Low-rank branches and history moments for one adapted output slice."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.basis = basis
        self.branches = nn.ModuleList()
        options = {"device": device, "dtype": torch.float64}
        self.register_buffer("history", torch.zeros(basis.size, basis.size, **options))
        self.register_buffer("moment", torch.empty(0, basis.size, **options))
        self.register_buffer("constant", torch.zeros((), **options))
        self.register_buffer("latest", torch.empty(0, basis.size, **options))
        self.register_buffer("own_grams", torch.empty(0, basis.size, basis.size, **options))
        self.register_buffer("own_refs", torch.empty(0, basis.size, **options))
        self._new_from = 0
        self._reused = False
        self._calibrations = 0
        self._step_weights = {}
        self.probe = None
        self.probe_inputs = None
        self._probe_per_step = False
        self._folded = None

    def start_task(self, rank: int, *, train_old: bool = True, reuse: bool = False,
                   learn_amplitude: bool = True, equal_step_rank: bool = False) -> None:
        if rank < 1 or (self.basis.kind == "independent" and not equal_step_rank and rank < self.basis.size):
            raise ValueError("Adapter rank must be positive and cover each independent step.")
        self._folded = None
        self._new_from = len(self.branches)
        self._reused = reuse
        if reuse and self.branches:
            branch = self.branches[0]
            with torch.no_grad():
                branch.b.mul_(branch.c[0])
                branch.c.fill_(1)
            branch.a.requires_grad_(True)
            branch.b.requires_grad_(True)
            branch.c.requires_grad_(False)
            self._new_from = 0
            return
        for branch in self.branches:
            branch.a.requires_grad_(False)
            branch.b.requires_grad_(False)
            branch.c.requires_grad_(train_old and self.basis.kind != "independent")
        if self.basis.kind == "independent":
            quotient, remainder = divmod(rank, self.basis.size)
            for index in range(self.basis.size):
                amplitudes = [float(i == index) for i in range(self.basis.size)]
                size = rank if equal_step_rank else quotient + int(index < remainder)
                self._append(size, amplitudes, learn_amplitude=False)
        else:
            self._append(rank, [1.] * self.basis.size, learn_amplitude=learn_amplitude and not reuse)

    def _append(self, rank, amplitudes, *, learn_amplitude):
        self.branches.append(LowRankBranch(self.in_features, self.out_features, rank, amplitudes,
                                           self.history.device, learn_amplitude=learn_amplitude))

    @torch.no_grad()
    def finish_task(self, *, normalize: bool = True) -> None:
        if normalize and not self._reused:
            for index in reversed(range(self._new_from, len(self.branches))):
                branch = self.branches[index]
                if not branch.normalize():
                    del self.branches[index]
        for branch in self.branches:
            branch.requires_grad_(False)

    def coefficients(self) -> Tensor:
        if not self.branches:
            return self.history.new_empty((0, self.basis.size), dtype=torch.float32)
        return torch.stack([branch.c for branch in self.branches])

    def dense_endpoints(self) -> Tensor:
        delta = self.history.new_zeros((self.basis.size, self.out_features, self.in_features), dtype=torch.float32)
        for branch in self.branches:
            direction = branch.b @ branch.a
            delta = delta + branch.c[:, None, None] * direction[None]
        return delta

    def direction_gram(self) -> Tensor:
        if not self.branches:
            return self.history.new_empty((0, 0))
        max_rank = max(branch.a.shape[0] for branch in self.branches)
        a = torch.stack([F.pad(branch.a, (0, 0, 0, max_rank - branch.a.shape[0]))
                         for branch in self.branches]).double()
        b = torch.stack([F.pad(branch.b, (0, max_rank - branch.b.shape[1]))
                         for branch in self.branches]).double()
        left = torch.einsum("jor,kos->jkrs", b, b)
        right = torch.einsum("jri,ksi->jkrs", a, a)
        return (left * right).sum(dim=(-2, -1))

    def penalty(self, anchor: str = "history") -> Tensor:
        if not self._calibrations:
            return self.history.new_zeros((), dtype=torch.float32)
        with torch.autocast(device_type=self.history.device.type, enabled=False):
            c = self.coefficients().double()
            if anchor == "own":
                n = len(self.own_refs)
                error = c[:n] - self.own_refs
                return torch.einsum("im,imn,in->", error, self.own_grams, error).float()
            direction_gram = self.direction_gram()
            if anchor == "latest":
                error = c - F.pad(self.latest, (0, 0, 0, len(c) - len(self.latest)))
                return (self.history * (error.T @ direction_gram @ error)).sum().float()
            if anchor != "history":
                raise ValueError(f"Invalid anchor: {anchor}")
            current = (self.history * (c.T @ direction_gram @ c)).sum()
            moment = F.pad(self.moment, (0, 0, 0, len(c) - len(self.moment)))
            linear = (moment * (direction_gram @ c)).sum()
            return (current - 2 * linear + self.constant).float()

    @torch.no_grad()
    def observe(self, gram: Tensor) -> None:
        gram = gram.to(self.history)
        c = self.coefficients().detach().double()
        self._calibrations += 1
        self.moment = F.pad(self.moment, (0, 0, 0, len(c) - len(self.moment))) + c @ gram
        self.history.add_(gram)
        self.constant.add_((gram * (c.T @ self.direction_gram() @ c)).sum())
        self.latest = c.clone()
        fresh = c[self._new_from:]
        if fresh.numel():
            self.own_refs = torch.cat((self.own_refs, fresh))
            self.own_grams = torch.cat((self.own_grams, gram.expand(len(fresh), -1, -1)))

    def prepare_probe(self, width: int, *, per_step=False, generator=None) -> None:
        if width < 1:
            raise ValueError("Probe width must be positive.")
        count = self.basis.train_depth if per_step else self.basis.size
        signs = torch.randint(0, 2, (width, self.in_features),
                              device=self.history.device, generator=generator)
        self.probe_inputs = signs.float().mul_(2).sub_(1)
        self.probe = self.history.new_zeros((count, self.out_features, width),
                                           dtype=torch.float32, requires_grad=True)
        self._probe_per_step = per_step

    def clear_probe(self) -> None:
        self.probe = self.probe_inputs = None

    @torch.no_grad()
    def set_folded(self, enabled: bool) -> None:
        self._folded = self.dense_endpoints().detach() if enabled else None

    def forward(self, x: Tensor, step: int, newest_mask: Tensor | None = None) -> Tensor | None:
        delta = None
        if self._folded is not None:
            weights = self._folded.new_tensor(self.basis.weights(step))
            delta = F.linear(x, torch.einsum("m,moi->oi", weights, self._folded).to(x.dtype))
        elif self.branches:
            weights = self.step_weights(step)
            if newest_mask is None:
                delta = self._apply_branches(x, weights, self.branches)
            else:
                previous = list(self.branches[:self._new_from])
                fresh = list(self.branches[self._new_from:])
                delta = self._apply_branches(x, weights, fresh)
                delta = delta * newest_mask.to(delta.dtype).view(-1, *([1] * (delta.ndim - 1)))
                if previous:
                    delta = delta + self._apply_branches(x, weights, previous)
        if self.probe is not None:
            if self._probe_per_step:
                probe_b = self.probe[step - 1]
            else:
                weights = self.step_weights(step)
                probe_b = torch.einsum("m,mop->op", weights, self.probe)
            probe_x = F.linear(x, self.probe_inputs.to(x.dtype))
            probe_delta = F.linear(probe_x, probe_b.to(x.dtype))
            delta = probe_delta if delta is None else delta + probe_delta
        if delta is None:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        return delta

    def step_weights(self, step: int) -> Tensor:
        weights = self._step_weights.get(step)
        if weights is None or weights.device != self.history.device:
            with torch.inference_mode(False):
                weights = self.history.new_tensor(self.basis.weights(step), dtype=torch.float32)
            self._step_weights[step] = weights
        return weights

    @staticmethod
    def _apply_branches(x, psi, branches):
        a = torch.cat([branch.a for branch in branches], dim=0)
        b = torch.cat([branch.b * (branch.c @ psi) for branch in branches], dim=1)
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
        self.clear_probe()
        for record in payload["branches"]:
            self._append(record["a"].shape[0], record["c"].tolist(), learn_amplitude=False)
            self.branches[-1].load_state_dict(record)
            self.branches[-1].requires_grad_(False)
        for name, value in payload["statistics"].items():
            if name not in self._buffers:
                raise ValueError(f"Unknown adapter statistic: {name}")
            setattr(self, name, value.to(getattr(self, name)).clone())
        self._new_from = len(self.branches)
        self._calibrations = payload.get("calibrations", len(self.own_refs))


class AdaptedLinear(nn.Module):
    """Adapt all or selected contiguous output rows of a frozen projection."""

    def __init__(self, base: nn.Linear, basis: Basis, read_step: Callable[[], int],
                 slices: tuple[tuple[str, int, int], ...] = (),
                 read_mask: Callable[[], Tensor | None] | None = None, *,
                 part_type: type[ProjectionAdapter] = ProjectionAdapter):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.read_step = read_step
        self.read_mask = read_mask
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

    def finish_task(self):
        for part in self.parts.values():
            part.finish_task()

    @torch.no_grad()
    def set_folded(self, enabled: bool):
        self._merged_base = None
        for part in self.parts.values():
            part.set_folded(enabled)
        if enabled and all(part.basis.kind in {"static", "exponential"} for part in self.parts.values()):
            base = self.base.weight.detach().clone()
            for name, start, end in self.slices:
                part = self.parts[name]
                endpoints = part._folded
                base[start:end] = (base[start:end].float() + endpoints[-1]).to(base.dtype)
                part._folded = ((endpoints[0] - endpoints[1]).to(base.dtype).unsqueeze(0)
                                if part.basis.kind == "exponential" else None)
            self._merged_base = base

    def forward(self, x):
        step = self.read_step()
        if self._merged_base is None and all(not part.branches and part.probe is None and part._folded is None
                                             for part in self.parts.values()):
            return self.base(x)
        if self._merged_base is None:
            base = self.base(x)
        else:
            base = F.linear(x, self._merged_base, self.base.bias)
        mask = self.read_mask() if self.read_mask is not None and self.training else None
        pieces = []
        cursor = 0
        for name, start, end in self.slices:
            if start > cursor:
                pieces.append(base[..., cursor:start])
            part = self.parts[name]
            if self._merged_base is not None:
                if part._folded is None:
                    pieces.append(base[..., start:end])
                    cursor = end
                    continue
                transient = part.basis.weights(step)[0]
                delta = transient * F.linear(x, part._folded[0].to(x.dtype))
            else:
                delta = part(x, step, mask)
            pieces.append(base[..., start:end] + delta)
            cursor = end
        if cursor < self.base.out_features:
            pieces.append(base[..., cursor:])
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)

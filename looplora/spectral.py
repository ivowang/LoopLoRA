import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adapters import Basis


def _signed_qr(matrix: Tensor) -> Tensor:
    q, r = torch.linalg.qr(matrix, mode="reduced")
    signs = torch.where(r.diagonal() < 0, -1., 1.)
    return q * signs


def _nonnegative_isotonic(values: Tensor, *, descending: bool) -> Tensor:
    if descending:
        values = values.flip(0)
    # The increasing fit at i is max over a <= i of min over b >= i
    # of the average on [a, b]. A suffix minimum handles all b at once.
    prefix = F.pad(values.double().cumsum(0), (1, 0))
    starts = torch.arange(values.numel(), device=values.device)[:, None]
    lengths = starts.T - starts + 1
    averages = (prefix[1:][None, :] - prefix[:-1, None]) / lengths.clamp_min(1)
    suffix_minimum = averages.flip(1).cummin(1).values.flip(1)
    projected = suffix_minimum.masked_fill(lengths <= 0, -torch.inf).amax(0).clamp_min(0)
    return (projected.flip(0) if descending else projected).to(values.dtype)


class _SpectralBranch(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, *, device, initialize: bool):
        super().__init__()
        options = {"device": device, "dtype": torch.float32}
        self.a = nn.Parameter(torch.empty(rank, in_features, **options))
        self.b = nn.Parameter(torch.zeros(out_features, rank, **options))
        self.sigma = nn.Parameter(torch.zeros(rank, **options))
        if initialize:
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.spectral = False
        self.gamma = 0.


class SpectralAdapter(nn.Module):
    """A task's shared warm LoRA becomes contiguous, per-loop spectral bands."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *,
                 device, order: str = "descending"):
        super().__init__()
        if basis.kind != "independent" or basis.continuation != "zero":
            raise ValueError("Spectral routing requires an independent basis with zero continuation.")
        if order not in {"descending", "ascending", "free"}:
            raise ValueError(f"Unknown spectral order: {order}")
        self.in_features = in_features
        self.out_features = out_features
        self.basis = basis
        self.train_depth = basis.train_depth
        self.order = order
        self.branches = nn.ModuleList()
        self.history = []
        self.register_buffer("_anchor", torch.zeros((), device=device, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("probe", None, persistent=False)
        self.register_buffer("probe_outputs", None, persistent=False)
        self._active = False
        self._folded = None

    @property
    def active(self) -> _SpectralBranch | None:
        return self.branches[-1] if self._active else None

    def _make_branch(self, rank: int, *, initialize: bool) -> _SpectralBranch:
        if rank < 1 or rank % self.train_depth or rank > min(self.in_features, self.out_features):
            raise ValueError("Spectral rank must be a positive multiple of depth and fit both dimensions.")
        return _SpectralBranch(self.in_features, self.out_features, rank,
                               device=self._anchor.device, initialize=initialize)

    def start_task(self, rank: int) -> None:
        if self._active:
            raise RuntimeError("Finish the active spectral task before starting another.")
        self.branches.append(self._make_branch(rank, initialize=True))
        self._active = True
        self._folded = None

    @torch.no_grad()
    def begin_spectral(self) -> None:
        branch = self.active
        if branch is None:
            raise RuntimeError("Start a task before switching to spectral routing.")
        if branch.spectral:
            return
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            qb, rb = torch.linalg.qr(branch.b.float(), mode="reduced")
            qa, ra = torch.linalg.qr(branch.a.T.float(), mode="reduced")
            u, sigma, v_t = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            a, b = v_t @ qa.T, qb @ u
        if self.order == "ascending":
            a, b, sigma = a.flip(0), b.flip(1), sigma.flip(0)
        branch.a.copy_(a)
        branch.b.copy_(b)
        branch.sigma.copy_(self.train_depth * sigma)
        branch.spectral = True
        self._folded = None

    def set_transition(self, gamma: float) -> None:
        if not 0 <= gamma <= 1:
            raise ValueError("Spectral transition must be in [0, 1].")
        branch = self.active
        if branch is None or not branch.spectral:
            raise RuntimeError("Switch to spectral routing before setting its transition.")
        branch.gamma = float(gamma)
        self._folded = None

    @torch.no_grad()
    def project_parameters(self) -> None:
        branch = self.active
        if branch is None or not branch.spectral or self.order == "free":
            return
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            branch.a.copy_(_signed_qr(branch.a.T.float()).T)
            branch.b.copy_(_signed_qr(branch.b.float()))
            branch.sigma.copy_(_nonnegative_isotonic(branch.sigma,
                                                     descending=self.order == "descending"))
        self._folded = None

    @torch.no_grad()
    def finish_task(self) -> None:
        branch = self.active
        if branch is None:
            return
        self.begin_spectral()
        self.set_transition(1.)
        branch.requires_grad_(False)
        for parameter in branch.parameters():
            parameter.grad = None
        self._active = False

    def _factors(self, branch: _SpectralBranch, step: int) -> tuple[Tensor, Tensor]:
        if not branch.spectral:
            return branch.a, branch.b
        size = branch.sigma.numel() // self.train_depth
        band = slice((step - 1) * size, step * size)
        if branch.gamma == 1.:
            return branch.a[band], branch.b[:, band] * branch.sigma[band]
        coefficients = torch.full_like(branch.sigma, (1. - branch.gamma) / self.train_depth)
        coefficients[band].add_(branch.gamma)
        return branch.a, branch.b * (branch.sigma * coefficients)

    def _joined(self, step: int, after: int = 0) -> tuple[Tensor, Tensor, int]:
        factors = [self._factors(self.branches[i], step) for i in range(after, len(self.branches))]
        if len(factors) == 1:
            a, b = factors[0]
            return a, b, 0
        a, b = zip(*factors)
        return torch.cat(a), torch.cat(b, dim=1), sum(value.shape[0] for value in a[:-1])

    @torch.no_grad()
    def set_folded(self, enabled: bool) -> None:
        self._folded = None
        if enabled and self.branches:
            self._folded = tuple(
                (a.detach(), b.detach(), newest)
                for a, b, newest in (self._joined(step) for step in range(1, self.train_depth + 1))
            )

    @staticmethod
    def _linear(x: Tensor, a: Tensor, b: Tensor, newest: int,
                newest_mask: Tensor | None) -> Tensor:
        code = F.linear(x, a.to(x.dtype))
        if newest_mask is not None:
            shape = (-1,) + (1,) * (code.ndim - 1)
            current = code[..., newest:] * newest_mask.to(code.dtype).reshape(shape)
            code = torch.cat((code[..., :newest], current), dim=-1) if newest else current
        return F.linear(code, b.to(x.dtype))

    def forward(self, x: Tensor, step: int, newest_mask: Tensor | None = None) -> Tensor:
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if step <= self.train_depth:
            delta = None
            if self.branches:
                a, b, newest = self._joined(step) if self._folded is None else self._folded[step - 1]
                delta = self._linear(x, a, b, newest, newest_mask)
            if self.probe is not None:
                probe_delta = self._linear(x, self.probe[step - 1], self.probe_outputs, 0, None)
                delta = probe_delta if delta is None else delta + probe_delta
            if delta is not None:
                return delta
        dtype = x.dtype
        if dtype != torch.float64 and torch.is_autocast_enabled(x.device.type):
            dtype = torch.get_autocast_dtype(x.device.type)
        return x.new_zeros((*x.shape[:-1], self.out_features), dtype=dtype)

    def prepare_output_probe(self, width: int, *, generator=None) -> None:
        if width < 1:
            raise ValueError("Probe width must be positive.")
        device = self._anchor.device if generator is None else generator.device
        signs = torch.randint(0, 2, (self.out_features, width), device=device, generator=generator)
        self.probe_outputs = signs.to(device=self._anchor.device, dtype=torch.float32).mul_(2).sub_(1)
        self.probe = self._anchor.new_zeros((self.train_depth, width, self.in_features),
                                           dtype=torch.float32, requires_grad=True)

    def clear_probe(self) -> None:
        self.probe = None
        self.probe_outputs = None

    def update_on(self, columns: Tensor, step: int, after: int) -> Tensor:
        """Apply the sum of branches recorded after a historical anchor."""
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if not 0 <= after <= len(self.branches):
            raise ValueError("Branch offset is outside the recorded history.")
        if step > self.train_depth or after == len(self.branches):
            return columns.new_zeros((self.out_features, columns.shape[1]), dtype=torch.float32)
        with torch.autocast(device_type=columns.device.type, enabled=False):
            a, b, _ = self._joined(step, after)
            return b.float() @ (a.float() @ columns.float())

    @torch.no_grad()
    def phase_norms(self) -> list[float]:
        if not self.branches:
            return [0.] * self.train_depth
        norms = []
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            for step in range(1, self.train_depth + 1):
                a, b = self._factors(self.branches[-1], step)
                a, b = a.double(), b.double()
                norms.append(((b.T @ b) * (a @ a.T)).sum().clamp_min(0).sqrt())
        return torch.stack(norms).tolist()

    def export(self) -> dict:
        return {
            "order": self.order,
            "depth": self.train_depth,
            "active": self._active,
            "branches": [{
                "factors": {name: parameter.detach().cpu().clone()
                            for name, parameter in branch.named_parameters()},
                "spectral": branch.spectral,
                "gamma": branch.gamma,
            } for branch in self.branches],
            "history": [{
                "basis": record["basis"].detach().cpu().clone(),
                "values": record["values"].detach().cpu().clone(),
                "trace": float(record["trace"]),
            } for record in self.history],
        }

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        if payload["order"] != self.order or payload["depth"] != self.train_depth:
            raise ValueError("Checkpoint uses different spectral routing.")
        active = payload["active"]
        branches = nn.ModuleList()
        for index, record in enumerate(payload["branches"]):
            factors = record["factors"]
            branch = self._make_branch(factors["a"].shape[0], initialize=False)
            branch.load_state_dict(factors)
            branch.spectral = record["spectral"]
            branch.gamma = float(record["gamma"])
            trainable = active and index == len(payload["branches"]) - 1
            if not trainable and (not branch.spectral or branch.gamma != 1.):
                raise ValueError("A frozen branch must use hard spectral routing.")
            branch.requires_grad_(trainable)
            branches.append(branch)
        history = [{
            "basis": record["basis"].detach().to(self._anchor.device).clone(),
            "values": record["values"].detach().to(self._anchor.device).clone(),
            "trace": float(record["trace"]),
        } for record in payload["history"]]
        self.branches = branches
        self.history = history
        self._active = active
        self._folded = None
        self.clear_probe()

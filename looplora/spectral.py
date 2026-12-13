import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adapters import Basis
from .inflora import Subspace


def _signed_qr(matrix: Tensor) -> Tensor:
    q, r = torch.linalg.qr(matrix, mode="reduced")
    signs = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1., 1.)
    return q * signs.unsqueeze(-2)


def _bandwise_qr(matrix: Tensor, bands: int) -> Tensor:
    grouped = matrix.T.reshape(bands, -1, matrix.shape[0]).transpose(-1, -2)
    return _signed_qr(grouped).transpose(-1, -2).reshape_as(matrix.T).T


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
    def __init__(self, in_features: int, out_features: int, rank: int, rank_budget: int, *,
                 device, initialize: bool, directions: Tensor | None, routing: str, depth: int):
        super().__init__()
        options = {"device": device, "dtype": torch.float32}
        fixed = None if directions is None else directions.detach().to(**options, copy=True)
        self.register_buffer("input_basis", fixed, persistent=False)
        self.rank_budget = rank_budget
        if fixed is None:
            self.a = nn.Parameter(torch.empty(rank, in_features, **options))
            if initialize:
                nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        else:
            self.a = nn.Parameter(torch.eye(rank, **options))
        self.b = nn.Parameter(torch.zeros(out_features, rank, **options))
        self.sigma = nn.Parameter(torch.zeros(rank, **options))
        width = {"gain": 1, "learned": rank}.get(routing)
        self.route_logits = None if width is None else nn.Parameter(torch.zeros(depth, width, **options))
        self.spectral = False
        self.gamma = 0.

    def input_factor(self, band: slice = slice(None)) -> Tensor:
        factor = self.a[band]
        if self.input_basis is None:
            return factor
        with torch.autocast(device_type=factor.device.type, enabled=False):
            return factor @ self.input_basis


class SpectralAdapter(nn.Module):
    """Use a shared low-rank basis with a fixed or trainable depth profile."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *,
                 device, order: str | None = None, routing: str = "fixed",
                 reverse_bands: bool = False, bandwise_qr: bool = False):
        super().__init__()
        if basis.kind != "independent" or basis.continuation != "zero":
            raise ValueError("Spectral routing requires an independent basis with zero continuation.")
        if routing not in {"fixed", "shared", "gain", "learned"}:
            raise ValueError(f"Unknown spectral routing: {routing}")
        if order is None:
            order = "descending" if routing == "fixed" else "free"
        if order not in {"descending", "ascending", "free"}:
            raise ValueError(f"Unknown spectral order: {order}")
        if routing != "fixed" and order != "free":
            raise ValueError("Trainable depth profiles use unsorted spectral directions.")
        if (reverse_bands or bandwise_qr) and (routing != "fixed" or order != "descending"):
            raise ValueError("Band ablations require fixed routing in descending spectral coordinates.")
        self.in_features = in_features
        self.out_features = out_features
        self.basis = basis
        self.train_depth = basis.train_depth
        self.order = order
        self.routing = routing
        self.reverse_bands = reverse_bands
        self.bandwise_qr = bandwise_qr
        self.branches = nn.ModuleList()
        self.history = []
        self.subspace = None
        self.register_buffer("_anchor", torch.zeros((), device=device, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("probe", None, persistent=False)
        self.register_buffer("probe_outputs", None, persistent=False)
        self._active = False
        self._folded = None

    @property
    def active(self) -> _SpectralBranch | None:
        return self.branches[-1] if self._active else None

    @property
    def active_rank(self) -> int:
        return 0 if self.active is None else self.active.sigma.numel()

    def _make_branch(self, budget: int, rank: int, *, initialize: bool,
                     directions: Tensor | None = None) -> _SpectralBranch:
        if not 1 <= budget <= min(self.in_features, self.out_features):
            raise ValueError("Spectral rank must be positive and fit both dimensions.")
        if self.routing == "fixed" and budget % self.train_depth:
            raise ValueError("Fixed spectral bands require a rank divisible by depth.")
        if not 0 <= rank <= budget:
            raise ValueError("Available spectral rank must fit the rank budget.")
        if directions is not None and (directions.shape != (rank, self.in_features)
                                       or not directions.is_floating_point()):
            raise ValueError("Spectral InfLoRA directions must be a rank-by-input-width real matrix.")
        return _SpectralBranch(self.in_features, self.out_features, rank,
                               budget, device=self._anchor.device, initialize=initialize,
                               directions=directions, routing=self.routing, depth=self.train_depth)

    def start_task(self, rank: int, *, directions: Tensor | None = None) -> None:
        if self._active:
            raise RuntimeError("Finish the active spectral task before starting another.")
        available = rank if directions is None else directions.shape[0]
        self.branches.append(self._make_branch(rank, available, initialize=True, directions=directions))
        self._active = True
        self._folded = None

    @torch.no_grad()
    def begin_spectral(self) -> None:
        branch = self.active
        if branch is None:
            raise RuntimeError("Start a task before switching to spectral routing.")
        if branch.spectral:
            return
        if not branch.sigma.numel():
            branch.spectral = True
            return
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            qb, rb = torch.linalg.qr(branch.b.float(), mode="reduced")
            if branch.input_basis is None:
                qa, ra = torch.linalg.qr(branch.a.T.float(), mode="reduced")
                u, sigma, v_t = torch.linalg.svd(rb @ ra.T, full_matrices=False)
                a = v_t @ qa.T
            else:
                # The fixed InfLoRA input basis has orthonormal rows.
                u, sigma, a = torch.linalg.svd(rb, full_matrices=False)
            b = qb @ u
        if self.order == "ascending":
            a, b, sigma = a.flip(0), b.flip(1), sigma.flip(0)
        branch.a.copy_(a)
        branch.b.copy_(b)
        scale = self.train_depth if self.routing == "fixed" else math.sqrt(self.train_depth)
        branch.sigma.copy_(scale * sigma)
        branch.spectral = True
        self._folded = None

    def set_transition(self, gamma: float) -> None:
        if self.routing != "fixed":
            raise ValueError("The gamma transition applies to fixed spectral routing.")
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
        if branch is None or not branch.spectral or not branch.sigma.numel():
            return
        if self.routing == "fixed" and self.order == "free":
            return
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            if self.bandwise_qr and branch.gamma == 1.:
                branch.a.copy_(_bandwise_qr(branch.a.T.float(), self.train_depth).T)
                branch.b.copy_(_bandwise_qr(branch.b.float(), self.train_depth))
            else:
                branch.a.copy_(_signed_qr(branch.a.T.float()).T)
                branch.b.copy_(_signed_qr(branch.b.float()))
            if self.routing == "fixed":
                branch.sigma.copy_(_nonnegative_isotonic(branch.sigma,
                                                         descending=self.order == "descending"))
            else:
                branch.sigma.clamp_min_(0.)
        self._folded = None

    @torch.no_grad()
    def finish_task(self, *, gamma: float = 1.) -> None:
        branch = self.active
        if branch is None:
            return
        self.begin_spectral()
        if self.routing == "fixed":
            self.set_transition(gamma)
        if branch.input_basis is not None:
            branch.a = nn.Parameter(branch.input_factor(), requires_grad=False)
            branch.input_basis = None
        branch.requires_grad_(False)
        for parameter in branch.parameters():
            parameter.grad = None
        self._active = False

    def _factors(self, branch: _SpectralBranch, step: int) -> tuple[Tensor, Tensor]:
        if not branch.spectral:
            a = branch.a if branch.input_basis is None else branch.input_basis
            return a, branch.b
        if self.routing != "fixed":
            if branch.route_logits is None:
                amplitudes = branch.sigma / math.sqrt(self.train_depth)
            else:
                log_share = branch.route_logits.log_softmax(dim=0)
                amplitudes = branch.sigma * (0.5 * log_share[step - 1]).exp()
            return branch.input_factor(), branch.b * amplitudes
        size = branch.rank_budget // self.train_depth
        if self.reverse_bands:
            step = self.train_depth + 1 - step
        band = slice((step - 1) * size, step * size)
        if branch.gamma == 1.:
            return branch.input_factor(band), branch.b[:, band] * branch.sigma[band]
        coefficients = torch.full_like(branch.sigma, (1. - branch.gamma) / self.train_depth)
        coefficients[band].add_(branch.gamma)
        return branch.input_factor(), branch.b * (branch.sigma * coefficients)

    def band_gradient_norms(self) -> Tensor:
        branch = self.active
        if branch.b.grad is None:
            return branch.b.new_zeros(self.train_depth)
        rows = F.pad(branch.b.grad.T, (0, 0, 0, branch.rank_budget - self.active_rank))
        return rows.reshape(self.train_depth, -1).norm(dim=1)

    def _joined(self, step: int, after: int = 0) -> tuple[Tensor, Tensor]:
        factors = [self._factors(self.branches[i], step) for i in range(after, len(self.branches))]
        if len(factors) == 1:
            return factors[0]
        a, b = zip(*factors)
        return torch.cat(a), torch.cat(b, dim=1)

    @torch.no_grad()
    def set_folded(self, enabled: bool) -> None:
        self._folded = None
        if enabled and self.branches:
            self._folded = tuple(
                (a.detach(), b.detach())
                for a, b in (self._joined(step) for step in range(1, self.train_depth + 1))
            )

    @staticmethod
    def _linear(x: Tensor, a: Tensor, b: Tensor) -> Tensor:
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    def forward(self, x: Tensor, step: int) -> Tensor:
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if step <= self.train_depth:
            delta = None
            if self.branches:
                a, b = self._joined(step) if self._folded is None else self._folded[step - 1]
                delta = self._linear(x, a, b)
            if self.probe is not None:
                probe_delta = self._linear(x, self.probe[step - 1], self.probe_outputs)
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
            a, b = self._joined(step, after)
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
        payload = {
            "order": self.order,
            "depth": self.train_depth,
            "active": self._active,
            "branches": [{
                "factors": {name: parameter.detach().cpu().clone()
                            for name, parameter in branch.named_parameters()},
                "spectral": branch.spectral,
                **({"gamma": branch.gamma} if self.routing == "fixed" else {}),
                **({"rank_budget": branch.rank_budget} if branch.rank_budget != branch.sigma.numel() else {}),
                **({"input_basis": branch.input_basis.detach().cpu().clone()}
                   if branch.input_basis is not None else {}),
            } for branch in self.branches],
            "history": [{
                "basis": record["basis"].detach().cpu().clone(),
                "values": record["values"].detach().cpu().clone(),
                "trace": float(record["trace"]),
            } for record in self.history],
        }
        if self.routing != "fixed":
            payload["routing"] = self.routing
        if self.reverse_bands:
            payload["reverse_bands"] = True
        if self.bandwise_qr:
            payload["bandwise_qr"] = True
        if self.subspace is not None:
            payload["subspace"] = self.subspace.export()
        return payload

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        if (payload["order"] != self.order or payload["depth"] != self.train_depth
                or payload.get("routing", "fixed") != self.routing
                or payload.get("reverse_bands", False) != self.reverse_bands
                or payload.get("bandwise_qr", False) != self.bandwise_qr):
            raise ValueError("Checkpoint uses different spectral routing.")
        active = payload["active"]
        branches = nn.ModuleList()
        for index, record in enumerate(payload["branches"]):
            factors = record["factors"]
            rank = factors["a"].shape[0]
            branch = self._make_branch(record.get("rank_budget", rank), rank, initialize=False,
                                       directions=record.get("input_basis"))
            branch.load_state_dict(factors)
            branch.spectral = record["spectral"]
            if self.routing == "fixed":
                branch.gamma = float(record["gamma"])
            trainable = active and index == len(payload["branches"]) - 1
            if not 0 <= branch.gamma <= 1 or (not trainable and not branch.spectral):
                raise ValueError("Invalid routing in a checkpoint spectral branch.")
            branch.requires_grad_(trainable)
            branches.append(branch)
        history = [{
            "basis": record["basis"].detach().to(self._anchor.device).clone(),
            "values": record["values"].detach().to(self._anchor.device).clone(),
            "trace": float(record["trace"]),
        } for record in payload["history"]]
        self.branches = branches
        self.history = history
        memory = payload.get("subspace")
        self.subspace = None if memory is None else Subspace.restore(memory, self._anchor.device)
        self._active = active
        self._folded = None
        self.clear_probe()

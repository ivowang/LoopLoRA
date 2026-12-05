"""InfLoRA input directions and DualGPM from uncentered activation covariances."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Subspace:
    """Orthonormal columns for the protected span or its available complement."""

    vectors: Tensor
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in {"remove", "retain"}:
            raise ValueError("Subspace mode must be 'remove' or 'retain'.")
        if (self.vectors.ndim != 2 or self.vectors.shape[1] > self.vectors.shape[0]
                or not self.vectors.is_floating_point()):
            raise ValueError("Subspace vectors must be a real matrix with at most as many columns as rows.")

    def export(self) -> dict:
        return {"vectors": self.vectors.detach().to("cpu", copy=True), "mode": self.mode}

    @classmethod
    def restore(cls, state: dict, device) -> "Subspace":
        return cls(state["vectors"].detach().to(device, copy=True), state["mode"])


def energy_threshold(stage: int, tasks: int, *, epsilon: float = 0.95) -> float:
    """Return the DualGPM threshold for a one-based training stage."""
    if not 1 <= stage <= tasks:
        raise ValueError("InfLoRA stage must be between one and the number of tasks.")
    if not 0 <= epsilon <= 1:
        raise ValueError("InfLoRA epsilon must be in [0, 1].")
    return epsilon + (1 - epsilon) * (stage - 1) / tasks


def _inputs(covariance: Tensor, memory: Subspace | None) -> tuple[Tensor, Subspace, torch.dtype]:
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or covariance.shape[0] == 0 or not covariance.is_floating_point()):
        raise ValueError("Activation covariance must be a nonempty real square matrix.")
    if not bool(torch.isfinite(covariance).all()):
        raise ValueError("Activation covariance must be finite.")
    dtype = torch.promote_types(covariance.dtype, torch.float32)
    covariance = covariance.double()
    covariance = covariance * 0.5 + covariance.T * 0.5
    width = covariance.shape[0]
    if memory is None:
        memory = Subspace(covariance.new_empty(width, 0), "remove")
    elif memory.vectors.shape[0] != width:
        raise ValueError("Subspace and covariance must have the same activation width.")
    else:
        memory = Subspace(memory.vectors.to(covariance), memory.mode)
    return covariance, memory, dtype


def _residual(covariance: Tensor, memory: Subspace) -> Tensor:
    """Covariance of projected activations, in available coordinates when retained."""
    vectors = memory.vectors
    if memory.mode == "retain":
        projected = vectors.T @ covariance @ vectors
    elif vectors.shape[1] == 0:
        return covariance
    else:
        projected = covariance - vectors @ (vectors.T @ covariance)
        projected = projected - (projected @ vectors) @ vectors.T
    return projected * 0.5 + projected.T * 0.5


def _resolution(covariance: Tensor, dtype: torch.dtype) -> Tensor:
    # The maximum absolute row sum bounds the norm of a symmetric covariance.
    # Include input rounding and the dimension-scaled FP64 eigensolver resolution.
    scale = covariance.abs().sum(dim=1).amax()
    relative = max(torch.finfo(dtype).eps, covariance.shape[0] * torch.finfo(torch.float64).eps)
    return scale * relative


def _in_activation_space(vectors: Tensor, memory: Subspace) -> Tensor:
    if memory.mode == "retain":
        return memory.vectors @ vectors
    # Correct eigensolver roundoff against the archived span before appending.
    if memory.vectors.shape[1] and vectors.shape[1]:
        vectors = vectors - memory.vectors @ (memory.vectors.T @ vectors)
        vectors = torch.linalg.qr(vectors, mode="reduced").Q
    return vectors


def _compact(vectors: Tensor, mode: str, dtype: torch.dtype) -> Subspace:
    width, size = vectors.shape
    if size > width // 2:
        if size < width:
            complete = torch.linalg.qr(vectors, mode="complete").Q
            vectors = complete[:, size:].clone(memory_format=torch.contiguous_format)
        else:
            vectors = vectors.new_empty(width, 0)
        mode = "retain" if mode == "remove" else "remove"
    return Subspace(vectors.to(dtype).contiguous(), mode)


@torch.no_grad()
def input_basis(covariance: Tensor, memory: Subspace | None, rank: int) -> Tensor:
    """Return the leading supported left singular vectors of projected inputs as rows."""
    if rank < 0:
        raise ValueError("InfLoRA input rank must be nonnegative.")
    with torch.autocast(device_type=covariance.device.type, enabled=False):
        covariance, memory, dtype = _inputs(covariance, memory)
        width, stored = memory.vectors.shape
        available = stored if memory.mode == "retain" else width - stored
        limit = min(rank, available)
        if not limit:
            return covariance.new_empty((0, width), dtype=dtype)
        eigenvalues, eigenvectors = torch.linalg.eigh(_residual(covariance, memory))
        count = min(limit, int((eigenvalues > _resolution(covariance, dtype)).sum()))
        if not count:
            return covariance.new_empty((0, width), dtype=dtype)
        leading = eigenvectors[:, -count:].flip(1)
        return _in_activation_space(leading, memory).T.to(dtype).contiguous()


@torch.no_grad()
def update_subspace(covariance: Tensor, memory: Subspace | None, threshold: float) -> Subspace:
    """Protect enough additional activation energy to meet the DualGPM threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("DualGPM threshold must be in [0, 1].")
    with torch.autocast(device_type=covariance.device.type, enabled=False):
        covariance, memory, dtype = _inputs(covariance, memory)
        width, stored = memory.vectors.shape
        available = stored if memory.mode == "retain" else width - stored
        if not available:
            return _compact(memory.vectors, memory.mode, dtype)

        projected = _residual(covariance, memory)
        # Energy outside the available span is already protected.
        deficit = projected.trace() - (1 - threshold) * covariance.trace()
        tolerance = _resolution(covariance, dtype)
        if bool(deficit <= tolerance):
            return _compact(memory.vectors, memory.mode, dtype)

        eigenvalues, eigenvectors = torch.linalg.eigh(projected)
        descending = eigenvalues.flip(0)[:available]
        positive = descending[descending > tolerance]
        if not positive.numel():
            return _compact(memory.vectors, memory.mode, dtype)
        count = min(positive.numel(), 1 + int(torch.searchsorted(positive.cumsum(0), deficit - tolerance)))
        if memory.mode == "retain":
            return _compact(memory.vectors @ eigenvectors[:, :stored - count], "retain", dtype)
        new = _in_activation_space(eigenvectors[:, -count:], memory)
        return _compact(torch.cat((memory.vectors, new), dim=1), "remove", dtype)


@torch.no_grad()
def activation_covariances(backend, layers, batches, *, depth):
    """Sum FP64 input outer products for each projection across valid tokens and loops."""
    if not layers or depth < 1:
        raise ValueError("InfLoRA calibration requires target projections and a positive depth.")
    covariances = {
        name: layer.base.weight.new_zeros((layer.base.in_features, layer.base.in_features), dtype=torch.float64)
        for name, layer in layers.items()
    }
    counts = dict.fromkeys(layers, 0)

    def accumulate(name):
        def hook(_layer, args):
            inputs = args[0].flatten(0, 1).index_select(0, valid).double()
            with torch.autocast(device_type=inputs.device.type, enabled=False):
                covariances[name].addmm_(inputs.T, inputs)
            counts[name] += inputs.shape[0]
        return hook

    modes = [(module, module.training) for module in backend.model.modules()]
    backend.model.eval()
    handles = [layer.register_forward_pre_hook(accumulate(name)) for name, layer in layers.items()]
    expected = 0
    try:
        for batch in batches:
            valid = batch.attention.flatten().nonzero(as_tuple=True)[0]
            expected += depth * valid.numel()
            backend.hidden(batch.ids, batch.attention, depth)
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training
    if not expected:
        raise ValueError("InfLoRA calibration received no valid tokens.")
    if any(count != expected for count in counts.values()):
        raise RuntimeError("InfLoRA activation collection missed a recurrent projection invocation.")
    return covariances, expected

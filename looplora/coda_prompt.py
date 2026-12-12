"""Continual decomposed attention for Ouro's input-embedding prompts."""

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _CodaStage(nn.Module):
    def __init__(self, p: Tensor, k: Tensor, a: Tensor, prompt_norm: Tensor):
        super().__init__()
        self.p = nn.Parameter(p)
        self.k = nn.Parameter(k)
        self.a = nn.Parameter(a)
        self.register_buffer("prompt_norm", prompt_norm)


def _gram_penalty(rows: Tensor) -> Tensor:
    identity = torch.eye(len(rows), device=rows.device, dtype=rows.dtype)
    return (rows @ rows.T - identity).square().mean()


class CodaPrompt(nn.Module):
    """Compose prompts using the signed attended cosines in CODA-Prompt Eq. 5."""

    def __init__(self, hidden_size: int, length: int, components: int):
        super().__init__()
        if any(type(size) is not int or size < 1 for size in (hidden_size, length, components)):
            raise ValueError("CODA-Prompt dimensions must be positive integers.")
        if components > hidden_size:
            raise ValueError("CODA-Prompt components per stage must fit the hidden size.")
        self.hidden_size = hidden_size
        self.length = length
        self.components = components
        self.stages = nn.ModuleList()
        self.register_buffer("_anchor", torch.empty(0, dtype=torch.float32), persistent=False)
        self._active = False

    @property
    def stage(self) -> int:
        """Number of appended stages, including the active stage during training."""
        return len(self.stages)

    @property
    def _compute_dtype(self) -> torch.dtype:
        return torch.promote_types(self._anchor.dtype, torch.float32)

    def _directions(self, history: list[Tensor], width: int, generator: torch.Generator) -> Tensor:
        draws = torch.randn(width, self.components, generator=generator,
                            device=self._anchor.device, dtype=self._compute_dtype)
        if history:
            rows = torch.cat(history, dim=0).flatten(1).to(draws.dtype)
            rows = F.normalize(rows, dim=1)
            # Find the span of the learned directions from the small triangular factor.
            span, upper = torch.linalg.qr(rows.T)
            left, values, _ = torch.linalg.svd(upper, full_matrices=False)
            threshold = values[0] * max(upper.shape) * torch.finfo(values.dtype).eps
            rank = int((values > threshold).sum().item())
            if rank + self.components > width:
                raise ValueError("Insufficient orthogonal directions for another CODA-Prompt stage.")
            if rank < span.shape[1]:
                span = span @ left[:, :rank]
            # Repeat the projection to limit roundoff before orthogonalizing the draws.
            draws = draws - span @ (span.T @ draws)
            draws = draws - span @ (span.T @ draws)
        directions, upper = torch.linalg.qr(draws)
        signs = torch.where(upper.diagonal() < 0, -1, 1)
        return (directions * signs).T.contiguous()

    @torch.no_grad()
    def begin_stage(self, *, seed: int, embedding_std: float) -> None:
        if self._active:
            raise RuntimeError("Finish the active CODA-Prompt stage before starting another.")
        width = self.length * self.hidden_size
        prompt_norm = self._anchor.new_tensor(embedding_std * math.sqrt(width))
        if not bool(torch.isfinite(prompt_norm) & (prompt_norm > 0)):
            raise ValueError("CODA-Prompt requires a positive finite embedding standard deviation.")
        generator = torch.Generator(device=self._anchor.device).manual_seed(seed)
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            p = self._directions([stage.p for stage in self.stages], width, generator)
            k = self._directions([stage.k for stage in self.stages], self.hidden_size, generator)
            a = self._directions([stage.a for stage in self.stages], self.hidden_size, generator)
            p = (p * prompt_norm).reshape(self.components, self.length, self.hidden_size)
        stage = _CodaStage(p.to(self._anchor.dtype), k.to(self._anchor.dtype), a.to(self._anchor.dtype),
                           prompt_norm)
        self.stages.append(stage.train(self.training))
        self._active = True

    def forward(self, query: Tensor) -> Tensor:
        if query.ndim != 2 or query.shape[1] != self.hidden_size or not query.is_floating_point():
            raise ValueError("CODA-Prompt expects floating queries shaped [batch, hidden_size].")
        result_shape = (query.shape[0], self.length, self.hidden_size)
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            inputs = query.to(self._compute_dtype)
            prompt = inputs.new_zeros((query.shape[0], self.length * self.hidden_size))
            for stage in self.stages:
                attended = inputs[:, None, :] * stage.a.to(inputs.dtype)
                weights = (F.normalize(attended, dim=-1) * F.normalize(stage.k.to(inputs.dtype), dim=-1)).sum(-1)
                prompt = prompt + weights @ stage.p.flatten(1).to(inputs.dtype)
        return prompt.reshape(result_shape).to(query.dtype)

    def penalty(self) -> Tensor:
        """Sum the released mean squared Gram residuals over all seen rows."""
        if not self.stages:
            return self._anchor.new_zeros(())
        dtype = self._compute_dtype
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            # Give P the unit-norm reference of the ViT penalty in embedding units.
            # The fixed initial norm lets the penalty track changes in row magnitude.
            p = torch.cat([stage.p.flatten(1).to(dtype) / stage.prompt_norm for stage in self.stages])
            k = torch.cat([stage.k for stage in self.stages]).to(dtype)
            a = torch.cat([stage.a for stage in self.stages]).to(dtype)
            return _gram_penalty(p) + _gram_penalty(k) + _gram_penalty(a)

    def finish_stage(self) -> None:
        if self._active:
            stage = self.stages[-1].requires_grad_(False)
            for parameter in stage.parameters():
                parameter.grad = None
            self._active = False

    @classmethod
    def from_state(cls, state: Mapping[str, Tensor], *, hidden_size: int, length: int,
                   components: int, device) -> "CodaPrompt":
        """Load a tensor-only state dictionary as frozen stages."""
        bank = cls(hidden_size, length, components)
        shapes = {"p": (components, length, hidden_size), "k": (components, hidden_size),
                  "a": (components, hidden_size), "prompt_norm": ()}
        if not isinstance(state, Mapping) or len(state) % len(shapes):
            raise ValueError("CODA-Prompt checkpoint must contain complete stages.")
        count = len(state) // len(shapes)
        expected = {f"stages.{i}.{name}": shape for i in range(count) for name, shape in shapes.items()}
        if state.keys() != expected.keys():
            raise ValueError("CODA-Prompt checkpoint has unexpected stage keys.")

        dtype = None
        for key, shape in expected.items():
            value = state[key]
            if (not isinstance(value, Tensor) or value.shape != shape or value.layout != torch.strided
                    or value.is_meta or not value.is_floating_point()):
                raise ValueError(f"CODA-Prompt checkpoint has an incompatible tensor at {key}.")
            if dtype is None:
                dtype = value.dtype
            if value.dtype != dtype or not bool(torch.isfinite(value).all()):
                raise ValueError(f"CODA-Prompt checkpoint has an invalid tensor at {key}.")
            if key.endswith(".prompt_norm") and not bool(value > 0):
                raise ValueError("CODA-Prompt checkpoint has a nonpositive prompt norm.")

        bank.to(device=device, dtype=dtype)
        for index in range(count):
            values = {name: state[f"stages.{index}.{name}"].detach().to(device).clone()
                      for name in shapes}
            bank.stages.append(_CodaStage(**values).requires_grad_(False))
        return bank

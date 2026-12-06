"""A direct InfLoRA branch with additive, gradient-selected loop corrections."""

import torch
from torch import nn
from torch.nn import functional as F

from looplora.inflora_layer import InfLoRALinear


@torch.no_grad()
def residual_directions(gradients, max_rank):
    """Select rank-one atoms from a depth-by-output-by-InfLoRA-rank gradient."""
    _, output, rank = gradients.shape
    if rank and max_rank:
        # Subtract a reference before centering so even identical nonzero gradients cancel exactly.
        centered = gradients.double() - gradients[0].double()
        centered.sub_(centered.mean(dim=0))
        rows = centered.flatten(0, 1)
        values, vectors = torch.linalg.eigh(rows.T @ rows)
        resolution = values[-1] * rank * torch.finfo(values.dtype).eps
        width = min(max_rank, int((values > resolution).sum()))
        if width:
            right = vectors[:, -width:].flip(1)
            by_direction = (centered @ right).permute(2, 1, 0)
            left, _, _ = torch.linalg.svd(by_direction, full_matrices=False)
            return left[:, :, 0].T.float().contiguous(), right.float().contiguous()
    return (gradients.new_empty(output, 0, dtype=torch.float32),
            gradients.new_empty(rank, 0, dtype=torch.float32))


class ResidualInfLoRALinear(InfLoRALinear):
    """Share B across loops and add a small correction inside each task's fixed A."""

    def __init__(self, base: nn.Linear, train_depth: int, current_step):
        super().__init__(base)
        self.train_depth = train_depth
        self.current_step = current_step
        self.residuals = []
        self.register_buffer("probe", None, persistent=False)
        self.register_buffer("residual_left", None, persistent=False)
        self.register_buffer("residual_right", None, persistent=False)
        self.register_parameter("residual_coefficients", None)
        self.register_buffer("history_input", None, persistent=False)
        self.register_buffer("history_output", None, persistent=False)

    def start_probe(self):
        if self.output_factor is None or self.probe is not None or self.residual_coefficients is not None:
            raise RuntimeError("Probing requires an active shared update with no loop correction.")
        self.probe = self.output_factor.new_zeros((self.train_depth, *self.output_factor.shape),
                                                requires_grad=True)
        return self.probe

    def end_probe(self):
        self.probe = None

    @torch.no_grad()
    def start_residual(self, left, right):
        if self.output_factor is None or self.probe is not None or self.residual_coefficients is not None:
            raise RuntimeError("Start the loop correction after initializing and probing the shared update.")
        width = left.shape[-1]
        if (left.shape != (self.base.out_features, width)
                or right.shape != (self.active_rank, width) or width > self.active_rank):
            raise ValueError("Loop correction directions must fit the active InfLoRA update.")
        if width:
            self.residual_left = left.detach().to(self.output_factor, copy=True)
            self.residual_right = right.detach().to(self.output_factor, copy=True)
            self.residual_coefficients = nn.Parameter(self.output_factor.new_zeros(self.train_depth, width))

    def centered_coefficients(self):
        coefficients = self.residual_coefficients
        return coefficients - coefficients.mean(dim=0)

    def _active_output_factor(self):
        shared = self.output_factor
        if self.probe is None and self.residual_coefficients is None:
            return shared
        step = self.current_step()
        if not 1 <= step <= self.train_depth:
            return shared
        if self.probe is not None:
            return shared + self.probe[step - 1]
        with torch.autocast(device_type=shared.device.type, enabled=False):
            residual = (self.residual_left * self.centered_coefficients()[step - 1]) @ self.residual_right.T
        return shared + residual

    def _committed_output(self, x):
        output = super()._committed_output(x)
        if self.history_input is not None:
            step = self.current_step()
            if 1 <= step <= self.train_depth:
                projected = F.linear(x, self.history_input.to(x.dtype))
                output = output + F.linear(projected, self.history_output[step - 1].to(x.dtype))
        return output

    @torch.no_grad()
    def _rebuild_residual_history(self):
        inputs, outputs = [], []
        device = self.base.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            for (a, _), residual in zip(self.updates, self.residuals, strict=True):
                if residual is None:
                    continue
                left, right, coefficients = (item.to(device) for item in residual)
                inputs.append(right.T @ a.to(device))
                outputs.append(left.unsqueeze(0) * coefficients.unsqueeze(1))
        self.history_input = torch.cat(inputs) if inputs else None
        self.history_output = torch.cat(outputs, dim=-1) if outputs else None

    def _clear_residual(self):
        self.end_probe()
        self.residual_left = self.residual_right = self.residual_coefficients = None

    @torch.no_grad()
    def finish_task(self):
        committed = self.output_factor is not None
        residual = None
        if self.residual_coefficients is not None:
            coefficients = self.centered_coefficients().cpu()
            if torch.count_nonzero(coefficients):
                residual = (self.residual_left.to("cpu", copy=True),
                            self.residual_right.to("cpu", copy=True), coefficients)
        super().finish_task()
        if committed:
            self.residuals.append(residual)
            if residual is not None:
                self._rebuild_residual_history()
        self._clear_residual()

    def export(self):
        state = super().export()
        state["residual_depth"] = self.train_depth
        state["residuals"] = [None if residual is None else tuple(item.clone() for item in residual)
                              for residual in self.residuals]
        return state

    @torch.no_grad()
    def restore(self, state):
        records = state.get("residuals", [None] * len(state["updates"]))
        if state.get("residual_depth", self.train_depth) != self.train_depth or len(records) != len(state["updates"]):
            raise ValueError("Checkpoint contains an incompatible loop correction history.")
        residuals = []
        for (a, _), record in zip(state["updates"], records, strict=True):
            if record is not None:
                left, right, coefficients = record
                width = coefficients.shape[-1]
                if (not 1 <= width <= a.shape[0] or coefficients.shape != (self.train_depth, width)
                        or left.shape != (self.base.out_features, width) or right.shape != (a.shape[0], width)):
                    raise ValueError("Checkpoint contains invalid loop correction dimensions.")
                record = tuple(item.detach().to("cpu", dtype=torch.float32, copy=True) for item in record)
            residuals.append(record)
        super().restore(state)
        self._clear_residual()
        self.residuals = residuals
        self._rebuild_residual_history()

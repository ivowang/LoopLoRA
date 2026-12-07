"""Low-rank loop schedules with cumulative readout-response budgets."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


class ResponseBranch(nn.Module):
    def __init__(self, left, right, coefficients):
        super().__init__()
        self.left = nn.Parameter(left)
        self.right = nn.Parameter(right)
        self.coefficients = nn.Parameter(coefficients)

    def schedule(self, depth):
        return self.coefficients.expand(depth, -1)


class ResponseAdapter(nn.Module):
    """Reuse each task's rank-one directions with signed round coefficients."""

    def __init__(self, in_features, out_features, basis, *, device, tied):
        super().__init__()
        if basis.kind != "independent" or basis.continuation != "zero":
            raise ValueError("Readout-response adapters use independent rounds and zero continuation.")
        self.in_features, self.out_features = in_features, out_features
        self.depth = basis.train_depth
        self.tied = tied
        self.branches = nn.ModuleList()
        self.history = []
        self.register_buffer("_anchor", torch.zeros((), device=device, dtype=torch.float32), persistent=False)
        for name in ("probe", "right_probe", "probe_left", "probe_right"):
            self.register_buffer(name, None, persistent=False)
        self._active = False
        self._committed = ()
        self._folded = None

    @property
    def active(self):
        return self.branches[-1] if self._active else None

    def start_task(self, rank, *, directions):
        if self._active:
            raise RuntimeError("Finish the active task before adding a loop schedule.")
        left, right = directions
        if (not 1 <= rank <= min(self.in_features, self.out_features)
                or left.shape != (self.out_features, rank)
                or right.shape != (self.in_features, rank)):
            raise ValueError("Response directions must fit both sides of the rank budget.")
        self.branches.append(ResponseBranch(left.detach().to(self._anchor, copy=True),
                                           right.detach().to(self._anchor, copy=True),
                                           self._anchor.new_zeros((1 if self.tied else self.depth, rank))))
        self._active = True
        self._folded = None

    @torch.no_grad()
    def _merge_committed(self):
        if not self.branches:
            self._committed = ()
            return
        down = torch.cat([branch.right.T for branch in self.branches])
        up = torch.cat([branch.left[None] * branch.schedule(self.depth)[:, None, :]
                        for branch in self.branches], dim=-1)
        self._committed = tuple((down, output.contiguous()) for output in up)

    @torch.no_grad()
    def finish_task(self):
        if self.active is not None:
            self.active.requires_grad_(False)
            for parameter in self.active.parameters():
                parameter.grad = None
            self._active = False
            self._merge_committed()

    def set_folded(self, enabled):
        if enabled and (self._active or self.probe is not None):
            raise ValueError("Commit the task and clear probes before folded evaluation.")
        self._folded = self._committed if enabled else None

    def _set_probe_bases(self, left, right):
        if self.probe is not None or self._folded is not None:
            raise RuntimeError("Clear existing calibration probes and unfold the adapter first.")
        if (left.ndim != 2 or right.ndim != 2 or left.shape[0] != self.out_features
                or right.shape[0] != self.in_features):
            raise ValueError("Two-sided probe bases must match the projection.")
        self.probe_left, self.probe_right = left.to(self._anchor), right.to(self._anchor)

    def start_range_probe(self, left, right):
        """Inject zero H M_t + N_t K^T probes with independently trainable coordinates."""
        self._set_probe_bases(left, right)
        self.probe = self._anchor.new_zeros((self.depth, left.shape[1], self.in_features), requires_grad=True)
        self.right_probe = self._anchor.new_zeros((self.depth, self.out_features, right.shape[1]), requires_grad=True)
        return self.probe, self.right_probe

    def start_core_probe(self, left, right):
        """Inject zero U C_t V^T probes in the estimated response basis."""
        self._set_probe_bases(left, right)
        self.probe = self._anchor.new_zeros((self.depth, left.shape[1], right.shape[1]), requires_grad=True)
        return self.probe

    def stop_probe(self):
        self.probe = self.right_probe = self.probe_left = self.probe_right = None

    @staticmethod
    def _apply_factors(x, down, up):
        return F.linear(F.linear(x, down.to(x.dtype)), up.to(x.dtype))

    def forward(self, x, step):
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if step > self.depth:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        index = step - 1
        committed = self._folded if self._folded is not None else self._committed
        output = self._apply_factors(x, *committed[index]) if committed else x.new_zeros(
            (*x.shape[:-1], self.out_features))
        if self.active is not None:
            branch = self.active
            output = output + self._apply_factors(x, branch.right.T,
                                                  branch.left * branch.schedule(self.depth)[index])
        if self.probe is not None:
            if self.right_probe is None:
                projected = F.linear(x, self.probe_right.T.to(x.dtype))
                output = output + self._apply_factors(projected, self.probe[index], self.probe_left)
            else:
                output = output + self._apply_factors(x, self.probe[index], self.probe_left)
                output = output + self._apply_factors(x, self.probe_right.T, self.right_probe[index])
        return output

    def export(self):
        if self._active or self.probe is not None:
            raise RuntimeError("Response checkpoints require completed tasks and cleared probes.")
        return {"branches": [{name: value.detach().cpu().clone()
                              for name, value in branch.named_parameters()}
                             for branch in self.branches],
                "history": list(self.history)}

    @torch.no_grad()
    def restore(self, state):
        records, memory = state["branches"], state["history"]
        if len(records) != len(memory):
            raise ValueError("Each committed response branch requires its historical readout sketch.")
        branches = nn.ModuleList()
        for record in records:
            left, right, coefficients = (record[key] for key in ("left", "right", "coefficients"))
            rank = left.shape[-1]
            if (not 1 <= rank <= min(self.in_features, self.out_features)
                    or left.shape != (self.out_features, rank)
                    or right.shape != (self.in_features, rank)
                    or coefficients.shape != (1 if self.tied else self.depth, rank)):
                raise ValueError("Incompatible saved loop schedule.")
            branch = ResponseBranch(left.to(self._anchor, copy=True), right.to(self._anchor, copy=True),
                                    coefficients.to(self._anchor, copy=True))
            branches.append(branch.requires_grad_(False))
        self.branches = branches
        self.history = memory
        self._active = False
        self._folded = None
        self.stop_probe()
        self._merge_committed()


@torch.no_grad()
def budget_scale(inherited, candidate, budget):
    """Largest factor in [0, 1] satisfying each squared response budget."""
    inherited, candidate = inherited.double().flatten(1), candidate.double().flatten(1)
    quadratic = .5 * candidate.square().sum(dim=1)
    linear = (inherited * candidate).sum(dim=1)
    slack = (budget - .5 * inherited.square().sum(dim=1)).clamp_min(0)
    discriminant = (linear.square() + 4 * quadratic * slack).sqrt()
    tiny = torch.finfo(discriminant.dtype).tiny
    root = torch.where(linear > 0, 2 * slack / (linear + discriminant).clamp_min(tiny),
                       (discriminant - linear) / (2 * quadratic).clamp_min(tiny))
    return torch.where(quadratic + linear > slack, root.clamp(0, 1), 1.).to(torch.float32)


@dataclass
class _ResponseGroup:
    parts: list
    left: torch.Tensor
    right: torch.Tensor
    cores: torch.Tensor

    @classmethod
    def from_parts(cls, parts, anchors):
        device = parts[0]._anchor.device
        entries = [[part.history[task] for part in parts] for task, _ in anchors]
        left = torch.stack([torch.stack([entry["left"].T for entry in group]) for group in entries]).to(device)
        right = torch.stack([torch.stack([entry["right"].T for entry in group]) for group in entries]).to(device)
        rows = [[entry["cores"][depth] for entry in group] for (_, depth), group in zip(anchors, entries)]
        probes = max(row[0].shape[0] for row in rows)
        cores = torch.stack([torch.stack([
            F.pad(item.movedim(0, 1).flatten(2), (0, 0, 0, probes - item.shape[0]))
            for item in group
        ]) for group in rows]).to(device)
        return cls(parts, left, right, cores)

    def response(self, branches):
        left = self.left @ torch.stack([branch.left for branch in branches])
        right = self.right @ torch.stack([branch.right for branch in branches])
        depth = self.parts[0].depth
        schedule = torch.stack([branch.schedule(depth) for branch in branches])
        coordinates = (left[:, :, None] * schedule[None, :, :, None]) @ right[:, :, None].transpose(-1, -2)
        rows = self.cores @ coordinates.flatten(3).unsqueeze(-1)
        return rows.squeeze(-1).sum(dim=1)


class ResponseHistory:
    """Evaluate the two old readouts and retract the current task's update."""

    def __init__(self, parts, *, diagonal, budget, radius):
        self.parts = list(parts)
        depth = self.parts[0].depth
        history_count = len(self.parts[0].history)
        if any(len(part.history) != history_count or part.active is None or part.depth != depth
               for part in self.parts):
            raise ValueError("All projections must share the same history and active stage.")
        self.diagonal = diagonal
        self.budget = budget
        self.radius = radius
        self.anchors = [(task, readout) for task in range(history_count) for readout in (2, depth)]
        shapes = {}
        factor_shapes = {}
        for part in self.parts:
            factor_shapes.setdefault((part.out_features, part.in_features), []).append(part)
            if self.anchors:
                key = (part.out_features, part.in_features, part.history[0]["left"].shape[1],
                       part.history[0]["right"].shape[1])
                shapes.setdefault(key, []).append(part)
        self.groups = [_ResponseGroup.from_parts(parts, self.anchors) for parts in shapes.values()]
        self.factor_groups = tuple(factor_shapes.values())
        self.inherited = self._inherited_response(history_count)
        self.projection_budgets = None
        if self.groups:
            risks = self._squared(self._metric(self.inherited).double())
            if not torch.isfinite(risks).all() or (risks > self.budget).any():
                raise ValueError("The committed model exceeds a historical response budget.")
            self.projection_budgets = risks.clamp_min(self.budget * (1 - 1e-4))

    def _response(self, branch):
        with torch.autocast(device_type=self.parts[0]._anchor.device.type, enabled=False):
            return torch.stack([group.response([branch(part) for part in group.parts])
                                for group in self.groups]).sum(dim=0)

    @torch.no_grad()
    def _inherited_response(self, history_count):
        if not self.groups:
            return self.parts[0]._anchor.new_zeros((0, 0, 0))
        mask = torch.tensor([task for task, _ in self.anchors], device=self.parts[0]._anchor.device)
        result = self.groups[0].cores.new_zeros((len(self.anchors), self.parts[0].depth,
                                                self.groups[0].cores.shape[-2]))
        for stage in range(1, history_count):
            response = self._response(lambda part: part.branches[stage])
            result.add_(response * (mask < stage)[:, None, None])
        return result

    def _metric(self, response):
        return response if self.diagonal else response.sum(dim=1)

    @staticmethod
    def _squared(response):
        return .5 * response.flatten(1).square().sum(dim=1)

    def risks(self):
        if not self.groups:
            return self.parts[0]._anchor.new_empty(0)
        return self._squared(self._metric(self.inherited + self._response(lambda part: part.active)))

    def penalty(self):
        risks = self.risks()
        return risks.mean() if risks.numel() else self.parts[0]._anchor.new_zeros(())

    @torch.no_grad()
    def diagnostics(self):
        if not self.groups:
            return {"joint_kl": [], "diagonal_kl": []}
        response = self.inherited + self._response(lambda part: part.active)
        return {"joint_kl": self._squared(response.sum(dim=1)).reshape(-1, 2).tolist(),
                "diagonal_kl": self._squared(response).reshape(-1, 2).tolist()}

    def _update_energy(self):
        energy = 0.
        for parts in self.factor_groups:
            left = torch.stack([part.active.left for part in parts])
            right = torch.stack([part.active.right for part in parts])
            coefficients = torch.stack([part.active.schedule(part.depth) for part in parts])
            gram = (left.transpose(1, 2) @ left) * (right.transpose(1, 2) @ right)
            energy = energy + ((coefficients @ gram) * coefficients).sum()
        return (energy / (len(self.parts) * self.parts[0].depth)).clamp_min(0)

    @torch.no_grad()
    def retract(self):
        with torch.autocast(device_type=self.parts[0]._anchor.device.type, enabled=False):
            energy = self._update_energy()
            tiny = torch.finfo(energy.dtype).tiny
            scale = (self.radius / energy.clamp_min(tiny).sqrt()).clamp(max=1)
            maximum = energy.new_zeros(())
            if self.groups:
                base = self._metric(self.inherited)
                candidate = self._metric(self._response(lambda part: part.active))
                scale = torch.minimum(scale, budget_scale(base, candidate, self.projection_budgets).min())
                # Leave room for FP32 rounding when committing and reloading an anchor.
                scale = torch.where(scale < 1, scale * (1 - 1e-5), scale)
                maximum = self._squared(base + scale * candidate).max()
            measures = torch.stack((scale, energy.sqrt() * scale, maximum)).tolist()
            if not all(math.isfinite(value) for value in measures):
                raise ValueError("Nonfinite loop-response optimization step.")
            torch._foreach_mul_([part.active.coefficients for part in self.parts], measures[0])
        return dict(zip(("scale", "update_rms", "max_predicted_kl"), measures, strict=True))

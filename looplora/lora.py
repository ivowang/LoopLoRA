"""Sequential and incremental LoRA with shared low-rank directions across loops."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from looplora.adapters import Basis


class _LoRAFactors(nn.Module):
    def __init__(self, a: Tensor, b: Tensor):
        super().__init__()
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)


class LoRAAdapter(nn.Module):
    """Train the same low-rank update at every stage and every loop step."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device):
        super().__init__()
        if basis.kind != "static":
            raise ValueError("Plain LoRA uses a static basis.")
        self.in_features = in_features
        self.out_features = out_features
        self.branches = nn.ModuleList()
        self.register_buffer("_anchor", torch.empty(0, device=device, dtype=torch.float32), persistent=False)
        self._folded = None

    def start_task(self, rank: int) -> None:
        if rank < 1 or (self.branches and rank != self.branches[0].a.shape[0]):
            raise ValueError("Plain LoRA requires a positive rank fixed across tasks.")
        if not self.branches:
            a = self._anchor.new_empty((rank, self.in_features))
            b = self._anchor.new_zeros((self.out_features, rank))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.branches.append(_LoRAFactors(a, b))
        self.branches.requires_grad_(True)
        self._folded = None

    def finish_task(self) -> None:
        self.branches.requires_grad_(False)
        for parameter in self.branches.parameters():
            parameter.grad = None

    def dense_update(self) -> Tensor:
        if not self.branches:
            return self._anchor.new_zeros((self.out_features, self.in_features))
        branch, = self.branches
        # Alpha equals the rank, giving unit scaling in both inference paths.
        with torch.autocast(device_type=self._anchor.device.type, enabled=False):
            return branch.b @ branch.a

    @torch.no_grad()
    def set_folded(self, enabled: bool) -> None:
        self._folded = self.dense_update() if enabled else None

    def forward(self, x: Tensor, step: int) -> Tensor:
        if step < 1:
            raise ValueError("Loop steps are one-based.")
        if self._folded is not None:
            return F.linear(x, self._folded.to(x.dtype))
        if not self.branches:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        branch, = self.branches
        return F.linear(F.linear(x, branch.a.to(x.dtype)), branch.b.to(x.dtype))

    def export(self) -> dict:
        return {"branches": [{name: parameter.detach().cpu().clone()
                              for name, parameter in branch.named_parameters()}
                             for branch in self.branches]}

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        records = payload["branches"]
        if len(records) > 1:
            raise ValueError("Plain LoRA can only restore one factor pair per projection.")
        branches = nn.ModuleList()
        if records:
            a, b = records[0]["a"], records[0]["b"]
            if (a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != self.in_features
                    or b.shape != (self.out_features, a.shape[0])):
                raise ValueError("Plain LoRA checkpoint has incompatible factor shapes.")
            branch = _LoRAFactors(a.to(self._anchor).clone(), b.to(self._anchor).clone())
            branches.append(branch.requires_grad_(False))
        self.branches = branches
        self._folded = None


class _IncrementalFactors(_LoRAFactors):
    def __init__(self, a: Tensor, b: Tensor, gains: Tensor):
        super().__init__(a, b)
        self.register_buffer("gains", gains)


class IncrementalLoRAAdapter(nn.Module):
    """Append one LoRA per task and optionally learn its four-round gain profile."""

    def __init__(self, in_features: int, out_features: int, basis: Basis, *, device, learn_gain: bool):
        super().__init__()
        if basis.kind != "independent":
            raise ValueError("Incremental LoRA packs factors by loop.")
        self.in_features = in_features
        self.out_features = out_features
        self.depth = basis.train_depth
        self.learn_gain = learn_gain
        self.branches = nn.ModuleList()
        self.register_parameter("depth_logits", None)
        self.register_buffer("_anchor", torch.empty(0, device=device, dtype=torch.float32), persistent=False)
        self._active = False
        self._history = ()
        self._folded = None

    def start_task(self, rank: int, *, depth_logits: nn.Parameter | None = None) -> None:
        if self._active:
            raise RuntimeError("Finish the current incremental LoRA task before starting another.")
        if rank < 1 or (self.branches and rank != self.branches[0].a.shape[0]):
            raise ValueError("Incremental LoRA requires a positive rank fixed across tasks.")
        if ((depth_logits is not None) != self.learn_gain
                or (depth_logits is not None and (
                    depth_logits.shape != (self.depth,) or depth_logits.dtype != self._anchor.dtype
                    or depth_logits.device != self._anchor.device or not depth_logits.requires_grad))):
            raise ValueError("Learned gains require one shared FP32 logit vector for the current task.")
        a = self._anchor.new_empty((rank, self.in_features))
        b = self._anchor.new_zeros((self.out_features, rank))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.branches.append(_IncrementalFactors(a, b, self._anchor.new_ones(self.depth)))
        self.depth_logits = depth_logits
        self._active = True
        self._folded = None

    def active_gains(self) -> Tensor:
        if not self._active:
            raise RuntimeError("No incremental LoRA task is active.")
        if self.depth_logits is None:
            return self.branches[-1].gains
        return self.depth * self.depth_logits.softmax(dim=0)

    @torch.no_grad()
    def _pack_history(self) -> None:
        if not self.branches:
            self._history = ()
            return
        a = torch.cat([branch.a for branch in self.branches], dim=0)
        b = torch.cat([branch.gains[:, None, None] * branch.b for branch in self.branches], dim=2)
        self._history = tuple((a, output.contiguous()) for output in b.unbind(dim=0))

    @torch.no_grad()
    def finish_task(self) -> None:
        if not self._active:
            return
        branch = self.branches[-1]
        branch.gains.copy_(self.active_gains())
        for parameter in branch.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        self.depth_logits = None
        self._active = False
        self._pack_history()

    def set_folded(self, enabled: bool) -> None:
        if enabled and self._active:
            raise RuntimeError("Commit the current task before packing incremental LoRA for inference.")
        self._folded = self._history if enabled else None

    def forward(self, x: Tensor, step: int) -> Tensor:
        if not 1 <= step <= self.depth:
            raise ValueError("Incremental LoRA uses a trained loop index.")
        packed = self._history if self._folded is None else self._folded
        if self._active:
            branch = self.branches[-1]
            a = branch.a
            b = branch.b if self.depth_logits is None else branch.b * self.active_gains()[step - 1]
            if packed:
                past_a, past_b = packed[step - 1]
                a = torch.cat((past_a, a), dim=0)
                b = torch.cat((past_b, b), dim=1)
        elif packed:
            a, b = packed[step - 1]
        else:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    def export(self) -> dict:
        if self._active:
            raise RuntimeError("Commit the current task before exporting incremental LoRA.")
        return {"branches": [{name: value.detach().cpu().clone() for name, value in branch.state_dict().items()}
                             for branch in self.branches]}

    @torch.no_grad()
    def restore(self, payload: dict) -> None:
        branches = nn.ModuleList()
        for record in payload["branches"]:
            a, b, gains = record["a"], record["b"], record["gains"]
            if (a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != self.in_features
                    or b.shape != (self.out_features, a.shape[0])
                    or (branches and a.shape[0] != branches[0].a.shape[0])):
                raise ValueError("Incremental LoRA checkpoint has incompatible factor shapes or rank.")
            if (gains.shape != (self.depth,) or not torch.isfinite(gains).all() or (gains < 0).any()
                    or not torch.isclose(gains.mean(), gains.new_ones(()))
                    or (not self.learn_gain and not torch.equal(gains, torch.ones_like(gains)))):
                raise ValueError("Incremental LoRA checkpoint has invalid depth gains.")
            branch = _IncrementalFactors(a.to(self._anchor, copy=True), b.to(self._anchor, copy=True),
                                         gains.to(self._anchor, copy=True))
            branches.append(branch.requires_grad_(False))
        self.branches = branches
        self.depth_logits = None
        self._active = False
        self._folded = None
        self._pack_history()

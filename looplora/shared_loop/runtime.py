"""Physical Q/V deltas. The only recurrent training edges are explicit checkpoint I/O."""
from contextlib import contextmanager
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Branch(nn.Module):
    """One physical projection. No parameters depend on depth, example ID or task."""

    def __init__(self, inputs, outputs, rank, kind, seed, device):
        super().__init__()
        if kind not in ("lag", "now2", "depth"):
            raise ValueError(kind)
        self.kind = kind
        rng = torch.Generator().manual_seed(seed)
        a = torch.empty(rank, inputs, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=rng)
        self.a = nn.Parameter(a.to(device))
        self.b0 = nn.Parameter(self.a.new_zeros(outputs, rank))
        self.b1 = nn.Parameter(torch.zeros_like(self.b0))
        if kind == "now2":
            rng.manual_seed(0xC0057 + seed)
            self.register_buffer("perm", torch.randperm(inputs, generator=rng).to(device), persistent=False)
            sign = torch.randint(2, (inputs,), generator=rng) * 2 - 1
            self.register_buffer("sign", sign.to(device, torch.int8), persistent=False)

    def transform(self, x):
        return x.index_select(-1, self.perm) * self.sign if self.kind == "now2" else x

    def forward(self, x, previous):
        z = F.linear(x, self.a.to(x.dtype))
        current = F.linear(z, self.b0.to(z.dtype))
        if previous is not None:
            if z.shape != previous.shape:
                raise ValueError("The previous loop's token layout changed.")
            if self.kind == "now2":
                previous = F.linear(self.transform(x), self.a.to(x.dtype))
            elif self.kind == "depth":
                previous = z
            current = current + F.linear(previous, self.b1.to(previous.dtype))
        return current, z


class Moments:
    """Sample-weighted raw moments, with equal weighting over passes and real positions."""

    def __init__(self, depth):
        self.depth, self.count = depth, 0
        self.total = {}
        self.visits = {}

    @torch.no_grad()
    def add(self, name, x, prev, weights):
        if x.shape[:-1] != weights.shape or (prev is not None and prev.shape != x.shape):
            raise ValueError("Moment weights or previous input would broadcast across tokens.")
        a = x.double()
        if prev is None:
            aa = a.square().mean(-1)
            row = (aa * weights).sum()
            stats = torch.stack((row, row.new_zeros(()), row.new_zeros(())))
        else:
            b = prev.double()
            terms = torch.stack((a.square().mean(-1), (a*b).mean(-1), b.square().mean(-1)))
            stats = (terms * weights).sum((1, 2))
        if name not in self.total:
            self.total[name] = torch.zeros_like(stats)
            self.visits[name] = 0
        self.total[name].add_(stats)
        self.visits[name] += len(x)

    def finish(self):
        if (not self.count or not self.total
                or any(v != self.count * self.depth for v in self.visits.values())):
            raise ValueError("Missing projection, example or pass in moment calibration.")
        return {k: (v / (self.count * self.depth)).float() for k, v in self.total.items()}


def validate(moments, names):
    if not moments or moments.keys() != names:
        raise ValueError("Expected a statistic for every physical projection.")
    values = torch.stack(list(moments.values()))
    if values.shape != (len(names), 3) or values.dtype != torch.float32:
        raise ValueError("Expected three FP32 moments.")
    aa, ab, bb = values.double().unbind(1)
    if not (torch.isfinite(values).all() and (aa >= 0).all() and (bb >= 0).all()
            and (ab.square() <= aa * bb * (1+1e-6)).all()):
        raise ValueError("Non-finite or non-PSD raw moment.")


def validate_factors(states, layers):
    if states.keys() != layers.keys():
        raise ValueError("Different physical Q/V projections.")
    for name, layer in layers.items():
        state = states[name]
        if state.keys() != {"a", "b0", "b1"}:
            raise ValueError(f"Invalid factor set at {name}.")
        for key, p in state.items():
            if (p.shape != getattr(layer, key).shape or p.dtype != torch.float32
                    or not torch.isfinite(p).all()):
                raise ValueError(f"Invalid {name}.{key}.")


class Hooks:
    """Wrap each core call once, keeping HF's messages and outer layers unchanged.

    The previous Q/V pair is an argument of the non-reentrant checkpoint. During
    replay its local pair is reconstructed without reading the forward iterator.
    Projection hooks run inside that call, before rotary and any V convolution.
    """

    def __init__(self, backend, model, depth, kind, *, seed, rank=5):
        self.backend, self.model, self.depth = backend, model, depth
        self.seed, self.kind, self.rank = seed, kind, rank
        self.frame = self.active = None
        self.layers, self.moments, self.count = {}, {}, 0
        self.handles, self.blocks = [], {}
        targets = list(backend.targets())
        self.names = {t.name for t in targets}
        blocks = backend.model.model.layers
        self.width = len(self.names) // 2
        self.core_start = min(int(n.split(".")[1]) for n in self.names)
        self.offset = len(blocks) - self.core_start
        if len(self.names) != len(targets) or len(targets) != 2*self.width:
            raise ValueError("Duplicate or incomplete Q/V manifest.")
        for t in targets:
            target = getattr(t.parent, t.attribute)
            orig = getattr(target, "base", target)
            self.device = orig.weight.device
            index = int(t.name.split(".")[1])
            slot = ("q_proj", "v_proj").index(t.name.split(".")[-1])
            if kind != "single":
                self.layers[t.name] = Branch(orig.in_features, orig.out_features, rank, kind,
                                             seed * 1009 + 2*index + slot, self.device)
            self.handles.append(target.register_forward_hook(partial(self._project, t.name, slot)))
            if index in self.blocks:
                continue
            block = blocks[index]
            enabled = block.gradient_checkpointing
            self.blocks[index] = (block, block.forward, enabled)
            block.gradient_checkpointing = False
            block.forward = partial(self._forward, index)
        if set(self.blocks) != set(range(self.core_start, self.core_start + self.width)):
            raise ValueError("Expected contiguous native loop layers.")

    def parameters(self):
        return [p for layer in self.layers.values() for p in layer.parameters()]

    def _pass(self, kwargs):
        if self.model == "ouro":
            return kwargs["current_ut"]
        offset = kwargs.get("cache_offset", 0)
        if not offset:
            return 0
        n, r = divmod(offset - self.offset, self.width)
        if r or n < 0:
            raise ValueError("Incorrect Inkling pass offset.")
        return n+1

    def _project(self, name, slot, module, args, result):
        expected, last, states, collect, raw = self.active
        if name != expected[slot] or slot in states:
            raise RuntimeError("Projection order or identity mismatch.")
        x = args[0]
        branch = self.layers.get(name)
        if collect is not None:
            collector, weights, old = collect
            other = None
            if last[slot] is not None and branch is not None:
                other = old[slot] if self.kind == "lag" else branch.transform(x)
            collector.add(name, x, other, weights)
            raw[slot] = x
        if branch is None:
            states[slot] = None
            return result
        delta, states[slot] = branch(x, last[slot])
        return result + delta.to(result.dtype)

    def _invoke(self, index, collect, previous, *args, **kwargs):
        # Reconstructed from the original checkpoint input on every replay.
        if self.active is not None:
            raise RuntimeError("Nested projection contexts.")
        states, raw = {}, {}
        names = (f"core.{index}.q_proj", f"core.{index}.v_proj")
        self.active = (names, previous, states, collect, raw)
        try:
            output = self.blocks[index][1](*args, **kwargs)
            return output, (states[0], states[1]), raw
        finally:
            self.active = None

    def _forward(self, index, *args, **kwargs):
        if self.frame is None:
            raise RuntimeError("Core call outside a fresh input batch.")
        previous, passes, calib, inputs = self.frame
        step = self._pass(kwargs)
        if step >= self.depth or step != passes[index]:
            raise RuntimeError("Missing or duplicated native pass.")
        block, _, enabled = self.blocks[index]
        last = previous.get(index, (None, None))
        if enabled and block.training and torch.is_grad_enabled():
            output, new, _ = checkpoint(partial(self._invoke, index, None), last, *args,
                                         use_reentrant=False, **kwargs)
        else:
            collect = None if calib is None else (*calib, inputs.get(index))
            output, new, raw = self._invoke(index, collect, last, *args, **kwargs)
            if collect:
                inputs[index] = raw
        passes[index] += 1
        previous[index] = new
        return output

    @contextmanager
    def bind(self, attention, collector=None):
        if self.frame is not None:
            raise RuntimeError("Nested input batch.")
        calib = None
        if collector is not None:
            if (torch.is_grad_enabled() or collector.depth != self.depth or attention.ndim != 2
                    or not ((attention == 0) | (attention == 1)).all() or not attention.sum(1).min()):
                raise ValueError("Calibration requires nonempty examples under no_grad.")
            calib = (collector, attention.double() / attention.sum(1, keepdim=True))
        passes = dict.fromkeys(self.blocks, 0)
        self.frame = ({}, passes, calib, {})
        try:
            yield
            if set(passes.values()) != {self.depth}:
                raise RuntimeError("Incomplete loop sequence.")
            if collector is not None:
                collector.count += len(attention)
        finally:
            self.frame = None

    def commit(self, stats):
        validate(stats, self.names)
        n = self.count
        self.moments = ({k: ((self.moments[k].double()*n + v) / (n+1)).float() for k, v in stats.items()}
                        if n else {k: v.clone() for k, v in stats.items()})
        self.count += 1

    def export(self):
        return {"kind": self.kind, "seed": self.seed, "rank": self.rank, "count": self.count,
                "layers": {k: {n: p.detach().cpu().clone() for n, p in v.named_parameters()}
                           for k, v in self.layers.items()},
                "moments": {k: v.cpu().clone() for k, v in self.moments.items()}}

    @torch.no_grad()
    def restore(self, record):
        if (record["layers"].keys() != self.layers.keys() or record["kind"] != self.kind
                or record["seed"] != self.seed or record["rank"] != self.rank
                or type(record["count"]) is not int or record["count"] < 0
                or bool(record["count"]) != bool(record["moments"])):
            raise ValueError("Incompatible recurrent state.")
        if record["count"]:
            validate(record["moments"], self.names)
        validate_factors(record["layers"], self.layers)
        for name, layer in self.layers.items():
            layer.load_state_dict(record["layers"][name], strict=True)
        self.moments = {k: v.to(self.device) for k, v in record["moments"].items()}
        self.count = record["count"]

    def remove(self):
        for handle in self.handles:
            handle.remove()
        for block, forward, enabled in self.blocks.values():
            block.forward = forward
            block.gradient_checkpointing = enabled

"""Ouro Q/V training with a single new rank-8 adapter shared across physical calls."""
from contextlib import contextmanager, nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.loop_correction.learn import retain_layers
from looplora.lgr import Calls
from looplora.training import _autocast, pack_examples, target_logits
from .memory import residual, teacher

DEPTH, RANK = 4, 8


class Projection(nn.Module):
    def __init__(self, original, bank, index):
        super().__init__()
        self.original = original
        self.weight = original.weight.detach()
        self.bank = bank
        self.index = index

    def forward(self, x):
        y = F.linear(x, self.weight, self.original.bias)
        if self.bank.calls is None:
            return y
        return y + self.bank.calls.write(self.index, self.bank.backend.step, x)


class Bank:
    def __init__(self, backend, width=2048):
        self.backend = backend
        self.width = width
        self.calls = None
        self.layers = {}
        for idx, t in enumerate(list(backend.targets())):
            proj = getattr(t.parent, t.attribute)
            if proj.weight.shape != (width, width) or proj.weight.requires_grad or t.name in self.layers:
                raise ValueError("Expected distinct frozen square Ouro projections")
            self.device = proj.weight.device
            layer = Projection(proj, self, idx)
            self.layers[t.name] = layer
            setattr(t.parent, t.attribute, layer)

    @torch.no_grad()
    def install(self, history):
        if history and self.layers.keys() != history.keys():
            raise ValueError("Incompatible history")
        for key, p in self.layers.items():
            raw = p.original.weight.detach()
            p.weight = raw
            if history:
                delta = torch.zeros_like(raw, dtype=torch.float32)
                for a, b in history[key]["updates"]:
                    delta.addmm_(b.to(raw.device), a.to(raw.device))
                p.weight = (raw.float()+delta).to(raw.dtype)

    def start(self, stage):
        torch.manual_seed(101*1009+stage)
        data = torch.zeros(len(self.layers), 2, self.width*RANK, device=self.device)
        for a in data[:, 0]:
            nn.init.kaiming_uniform_(a.view(RANK, self.width), a=math.sqrt(5))
        return data

    @contextmanager
    def activate(self, w, rows=0):
        if self.calls is not None:
            raise RuntimeError("Nested call bank")
        try:
            with Calls(w, DEPTH, rows) as calls:
                self.calls = calls
                yield calls
        finally:
            self.calls = None

    def pack(self, rows):
        return pack_examples(rows, self.backend.tokenizer.pad_token_id, self.device)

    def logits(self, batch):
        with _autocast(self, self.device):
            return target_logits(self.backend, batch, DEPTH)


def assemble(history, bank, w):
    result = {}
    for key, (a, b) in zip(bank.layers, w.detach().cpu(), strict=True):
        prev = history[key]["updates"] if history else []
        result[key] = dict(subspace=None, updates=[*prev, (a.view(RANK, -1).clone(), b.view(-1, RANK).clone())])
    return result


def loss_grad(bank, w, rows, split, retain):
    batch = bank.pack(rows)
    if len(rows) > 17 or batch.ids.numel() > 8192:
        raise ValueError("Unexpected CRG batch, would require re-splitting")
    with bank.activate(w, len(rows) if split else 0) as calls, (
            retain_layers(bank.backend.model.model.layers, batch.ids.numel(), retain)
            if retain else nullcontext()):
        logits, target = bank.logits(batch)
        loss = F.cross_entropy(logits.float(), target, reduction='sum') / len(target)
        grad = calls.gradient(loss)
    return grad, float(loss.detach())


@torch.no_grad()
def capture(bank, rows):
    """Record the original teacher on each token, excluding padding and prompts."""
    if bank.calls is not None:
        raise ValueError("Teacher must be the committed model")
    out = []
    for offset in range(0, len(rows), 12):
        group = rows[offset:offset+12]
        logits, _ = bank.logits(bank.pack(group))
        sizes = [len(x.target_ids) for x in group]
        ids, targets = teacher(logits)
        out.extend(zip(ids.cpu().split(sizes), targets.cpu().split(sizes), strict=True))
    return out


def _vectors(bank, rows, refs):
    logits, _ = bank.logits(bank.pack(rows))
    sizes = [len(x.target_ids) for x in rows]
    ids, anchors = zip(*refs)
    if sizes != [len(x) for x in ids]:
        raise ValueError("Teacher length mismatch")
    r = residual(logits, torch.cat(ids).to(logits.device), torch.cat(anchors).to(logits.device))
    return [v / math.sqrt(n) for v, n in zip(r.split(sizes), sizes, strict=True)]


def old_response(bank, w, rows, refs, rng, retain=0):
    """One exact gradient and a randomized independent curvature VJP per old example."""
    with bank.activate(w, len(rows)) as calls, (
            retain_layers(bank.backend.model.model.layers, len(rows)*max(len(r.ids) for r in rows), retain)
            if retain else nullcontext()):
        r = _vectors(bank, rows, refs)
        cost = torch.stack([v.square().sum() for v in r])
        grad = calls.gradient(cost.sum(), retain_graph=True)
        joined = torch.cat(r)
        signs = torch.randint(2, joined.shape, device=joined.device, generator=rng).float().mul_(2).sub_(1)
        probe = calls.gradient((joined * signs).sum())
    return cost.detach(), grad, probe


@torch.no_grad()
def measure(bank, w, rows, refs):
    with bank.activate(w, len(rows)):
        return torch.stack([v.square().sum() for v in _vectors(bank, rows, refs)])

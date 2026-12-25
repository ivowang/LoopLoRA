"""Use the original serial LoRA AdamW as a proposal, with one step per batch."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from importlib import import_module
import math
import time

import torch
from torch.nn.utils import parameters_to_vector

from looplora.correction import DepthLoRA, History, margins
from looplora.training import _autocast, microbatches, pack_examples, readout_losses, target_logits

replay_steps = import_module("experiments.loop-interventions-seed11.directions").replay_steps


@torch.no_grad()
def restore_vector(x, params):
    if x.ndim != 1 or x.numel() != sum(p.numel() for p in params):
        raise ValueError("Parameter coordinates do not match the stored step")
    values = [v.view_as(p) for p, v in zip(params, x.split([p.numel() for p in params]), strict=True)]
    torch._foreach_copy_(params, values)


def grads(parameters):
    return parameters_to_vector([p.grad for p in parameters])


@contextmanager
def retain_layers(layers, tokens, budget):
    """Skip recomputation for a prefix of Ouro blocks, bounded across all four calls."""
    if tokens <= 0 or budget < 0 or not all(m.gradient_checkpointing for m in layers):
        raise ValueError("Expected an entirely checkpointed backbone")
    held = list(layers)[:budget//tokens]
    try:
        for m in held:
            m.gradient_checkpointing = False
        yield
    finally:
        for m in held:
            m.gradient_checkpointing = True


class Trainer:
    def __init__(self, learner, state=None, *, mode="ours"):
        self.e = e = learner
        self.backend = e.backend
        self.device = e.params[0].device
        self.mode = mode
        self.retain = 0
        self.cs = []
        self.order = [name for name, p in self.backend.model.named_parameters() if p.requires_grad]
        for layer in e.layers.values():
            part = DepthLoRA(layer.parts["all"], e.depth)
            layer.parts["all"] = part
            self.cs.append(part.c)
        optimizer_params = [p for group in e.opt.param_groups for p in group["params"]]
        if list(map(id, optimizer_params)) != list(map(id, e.params)) or len(self.order) != len(e.params):
            raise ValueError("Adam must only update the original shared factors")
        self.history = History()
        if state is not None:
            if state["keys"] != list(e.layers) or state["order"] != self.order:
                raise ValueError("Reordered Q/V coordinates")
            restore_vector(state["c"].to(self.device).flatten(), self.cs)
            self.history = History.load(state["history"], self.device)
            self.audit()

    def theta(self):
        with torch.no_grad():
            return parameters_to_vector(self.e.params)

    def coefficients(self):
        return torch.stack(self.cs).detach()

    def state(self):
        return dict(keys=list(self.e.layers), order=self.order, c=self.coefficients().cpu(),
                    history=self.history.state())

    def weights(self):
        return dict(factors=self.e.weights(), c=self.coefficients().cpu(), keys=list(self.e.layers))

    def zero_grad(self):
        self.e.opt.zero_grad(set_to_none=True)
        for p in self.cs:
            p.grad = None

    def audit(self):
        c = self.coefficients()
        error = self.history.audit(self.theta(), c)
        if (not math.isfinite(error) or error > 1e-7 or not torch.isfinite(c).all()
                or c.mean(1).abs().max() > 1e-6):
            raise ArithmeticError("The cumulative signed rows or the depth means drifted")
        return error

    def pack(self, group):
        return pack_examples(group, self.backend.tokenizer.pad_token_id, self.device)

    def differentiate(self, rows, *, retain=0):
        self.zero_grad()
        count = sum(len(e.target_ids) for e in rows)
        losses = []
        cfg = self.e.cfg
        with replay_steps(self.backend):
            for group in microbatches(rows, cfg["micro_rows"], cfg["microbatch_tokens"]):
                batch = self.pack(group)
                with (retain_layers(self.backend.model.model.layers, batch.ids.numel(), retain)
                      if retain else nullcontext()):
                    with _autocast(self.e.bank, self.device):
                        loss, _ = readout_losses(self.backend, batch, self.e.depth, 0.)
                    (loss / count).backward()
                losses.append(loss.detach())
                del loss
        ce = float(torch.stack(losses).sum())/count
        if not math.isfinite(ce) or ce < 0:
            raise ArithmeticError("Invalid CE")
        return dict(ce=ce, micro=len(losses), tokens=count)

    def step(self, rows, *, compare=False):
        e = self.e
        if compare:
            with torch.random.fork_rng(devices=[self.device]):
                ref = self.differentiate(rows)
                saved = grads(e.params + self.cs)
        stats = self.differentiate(rows, retain=self.retain)
        if compare and (ref != stats or not torch.equal(saved, grads(e.params + self.cs))):
            raise ArithmeticError("Activation retention changed the task gradient")
        grad, gc = grads(e.params), torch.stack([p.grad for p in self.cs])
        if not torch.isfinite(gc).all():
            raise ArithmeticError("Nonfinite coefficient gradient")
        norm = torch.nn.utils.clip_grad_norm_(e.params, 1., error_if_nonfinite=True)
        x, c = self.theta(), self.coefficients()
        e.opt.step()
        proposal = self.theta()
        begin = time.perf_counter()
        y, out, info = self.history.apply(x, proposal, c, grad, gc, mode=self.mode)
        self.correction_seconds = time.perf_counter() - begin
        if y is not proposal:
            restore_vector(y, e.params)
        if out is not c:
            restore_vector(out.flatten(), self.cs)
        return dict(stats, norm=float(norm), c_max=float(out.abs().max()),
                    c_rms=float(out.square().mean().sqrt()), **info)

    def _row(self, items):
        self.zero_grad()
        counts = Counter()
        value = 0.
        cfg = self.e.cfg
        for group in microbatches(items, cfg["calibration_batch"], cfg["microbatch_tokens"]):
            batch = self.pack(group)
            with _autocast(self.e.bank, self.device):
                logits, gold = target_logits(self.backend, batch, self.e.depth)
            score, n, stats = margins(logits, gold, [len(x.target_ids) for x in group],
                                      self.backend.tokenizer.eos_token_id)
            if n:
                score.backward()
                value += float(score.detach())
            counts.update(stats)
            del score, logits
        n = counts["covered"]
        if not n:
            return None, None, dict(counts, retained=False)
        g = grads(self.e.params) / n
        h = torch.stack([p.grad for p in self.cs]) / n
        gn, hn = float(g.norm()), float((h - h.mean(1, keepdim=True)).norm())
        return g, h, dict(counts, retained=True, margin=value/n, g_norm=gn, h_norm=hn)

    def calibrate(self, rows, groups=4):
        if not 1 <= groups <= len(rows):
            raise ValueError("Unexpected number of calibration groups")
        gg, hh, stats = [], [], []
        was_training = self.backend.model.training
        self.backend.model.eval()
        devices = [self.device] if self.device.type == "cuda" else []
        try:
            with (torch.random.fork_rng(devices=devices), self.backend.calibration_context(),
                  replay_steps(self.backend)):
                for j in range(groups):
                    sub = rows[len(rows)*j//groups:len(rows)*(j+1)//groups]
                    g, h, record = self._row(sub)
                    stats.append(record)
                    if record["retained"]:
                        gg.append(g)
                        hh.append(h)
        finally:
            self.zero_grad()
            self.backend.model.train(was_training)
        if gg:
            self.history.append(torch.stack(gg), torch.stack(hh), self.theta(), self.coefficients())
        self.audit()
        return stats

"""Single-model, four-call Ouro interventions. No decoded token or reconstructed state is injected."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.loop_correction import deploy
from experiments.long_training_retention.catalog import require, sha


class PerLoop(nn.Module):
    def __init__(self, backend, bias, key):
        super().__init__()
        self.backend = backend
        self.bias = bias
        self.key = key
        self.tap = None

    def select(self, prefix, last):
        self.prefix, self.last = prefix, last

    @property
    def weight(self):
        d = self.backend.step
        if not 1 <= d <= 4:
            raise ValueError("Invalid loop index")
        return self.last if d == 4 else self.prefix

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.tap is not None:
            self.tap(self.key, self.backend.step, x, out)
        return out


def states(arm, db):
    result = {}
    for k in range(1, 11):
        path = Path(os.environ["LOOP_ADAM_ROOT"]) / arm / f"stage-{k}.pt"
        require(sha(path) == db[k, 1]["model"], "Unexpected adapter")
        result[k] = torch.load(path, map_location="cpu", weights_only=True)
    return result


class Routing:
    """Share cached Q/V among the four interventions, with one immutable BF16 copy per stage."""
    def __init__(self, backend, weights, db):
        self.backend = backend
        self.targets = list(backend.targets())
        self.keys = [t.name for t in self.targets]
        self.original = [getattr(t.parent, t.attribute) for t in self.targets]
        self.layers = [PerLoop(backend, base.bias, t.name).eval()
                       for t, base in zip(self.targets, self.original, strict=True)]
        self.hashes, self.bank = {}, {}
        require(len(set(self.keys)) == len(self.targets) == 48, "Incorrect Q/V layout")
        for k, state in weights.items():
            self.add(k, state)
            require(self.hashes[k] == db[k, 1]["projection_sha256"], "vLLM weight mismatch")
        self.capture = False

    @torch.no_grad()
    def add(self, k, state):
        deploy.manifest(state, "inflora", self.keys, 4)
        h = hashlib.sha256()
        self.bank[k] = []
        for name, base in zip(self.keys, self.original, strict=True):
            bundle = deploy.fold(base.weight, state, name, "inflora", 4)
            deploy.hash_projection(h, name, bundle)
            self.bank[k].append(bundle[0])
        self.hashes[k] = h.hexdigest()

    def select(self, prefix, last):
        for layer, a, b in zip(self.layers, self.bank[prefix], self.bank[last], strict=True):
            layer.select(a, b)

    def remember(self, block, args, kwargs):
        if self.capture and kwargs["current_ut"] == 3:
            require(len(args) == 1 and not kwargs["use_cache"] and kwargs["past_key_value"] is None,
                    "Unexpected recurrent state or autoregressive cache")
            self.inputs.append((args[0], dict(kwargs)))

    @contextmanager
    def installed(self):
        hooks = []
        versions = [w.weight._version for w in self.original]
        try:
            for target, layer in zip(self.targets, self.layers, strict=True):
                setattr(target.parent, target.attribute, layer)
            for block in self.backend.model.model.layers:
                hooks.append(block.register_forward_pre_hook(self.remember, with_kwargs=True))
            yield self
        finally:
            for hook in hooks:
                hook.remove()
            for t, module in zip(self.targets, self.original, strict=True):
                setattr(t.parent, t.attribute, module)
            require(versions == [w.weight._version for w in self.original], "Changed base model")

    def chain(self, batch, prefix, last):
        self.select(prefix, last)
        self.inputs = []
        self.capture = True
        try:
            a, b = self.backend.hidden_at_depths(batch.ids, batch.attention, (3, 4))
        finally:
            self.capture = False
        require(len(self.inputs) == 24, "Missing last-call context")
        # Only the boundary hidden state and the actual per-block attention kwargs are needed.
        # No intermediate block outputs survive.
        boundary = self.inputs[0][0], [v for _, v in self.inputs]
        self.inputs = []
        return a, b, boundary

    def finish(self, boundary, last):
        """Re-execute the last call from its real input and original masks/rotary context."""
        self.select(last, last)
        self.backend.begin(4)
        model = self.backend.model.model
        h, context = boundary
        for block, kwargs in zip(model.layers, context, strict=True):
            h = block(h, **kwargs)
        require(self.backend.calls == [4], "Continuation crossed a loop")
        return model.norm(h)

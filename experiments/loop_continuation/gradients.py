"""Observe physical projection inputs and adjoints before the four tied calls are summed."""
from contextlib import contextmanager
import torch


class Tape:
    def __init__(self, layers):
        self.layers = layers
        self.keys = [layer.key for layer in layers]
        self.pairs = {}
        self.recomputing = False

    def tap(self, name, step, x, output):
        if self.recomputing:
            return
        key = step, name
        if key in self.pairs or not output.requires_grad:
            raise ValueError("Duplicate or disconnected call")
        self.pairs[key] = [x.detach(),None]

        def store(adj):
            if self.pairs[key][1] is not None:
                raise ValueError("Duplicate adjoint")
            self.pairs[key][1] = adj.detach()
        output.register_hook(store)

    def backward(self, scalar, embeddings):
        self.recomputing = True
        torch.autograd.grad(scalar, embeddings)
        if len(self.pairs) != 4*len(self.layers) or any(v[1] is None for v in self.pairs.values()):
            raise ValueError("Missing a Q/V call or its adjoint")

    def fetch(self, d, start, stop):
        pairs = [self.pairs[d+1,key] for key in self.keys[start:stop]]
        return tuple(torch.stack(t) for t in zip(*pairs, strict=True))


@contextmanager
def capture(layers):
    if any(l.tap is not None for l in layers):
        raise ValueError("Nested taps")
    ctx = Tape(layers)
    try:
        for layer in layers:
            layer.tap = ctx.tap
        yield ctx
    finally:
        for layer in layers:
            layer.tap = None
        ctx.pairs.clear()

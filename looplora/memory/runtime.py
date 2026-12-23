"""HF integration at the native loop boundaries, outside checkpointed decoder blocks."""
from contextlib import contextmanager

from looplora.memory.controller import LoopMemory


class TrainingHooks:
    def __init__(self, model, core, depth):
        self.depth = depth
        self.memory = None
        if model == "ouro" and depth == 4:
            self.handle = core.norm.register_forward_hook(self._norm)
        elif model == "inkling" and depth == 3:
            self.handle = core.message_input.register_forward_pre_hook(self._message)
        else:
            raise ValueError("Unsupported native loop structure.")
        self.ouro = model == "ouro"

    @contextmanager
    def bind(self, control, valid):
        if self.memory is not None:
            raise RuntimeError("Nested working memory context.")
        self.memory = LoopMemory(control[:, None, :], valid, self.depth - 1)
        self.calls = 0
        try:
            yield
            self.memory.check()
            expected = self.depth if self.ouro else 12 * (self.depth - 1)
            if self.calls != expected:
                raise RuntimeError(f"Expected {expected} calls, observed {self.calls}.")
        finally:
            self.memory = self.message = None

    def _norm(self, module, args, output):
        self.calls += 1
        return self.memory.write(output) if self.calls < self.depth else output

    def _message(self, module, args):
        blocks, previous, index = args
        if self.calls % 12 != index:
            raise RuntimeError("Inkling message input layer sequence changed.")
        if index == 0:
            self.message = self.memory.write(previous)
        self.calls += 1
        return blocks, self.message, index

    def remove(self):
        self.handle.remove()


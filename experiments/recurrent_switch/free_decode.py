"""Physical Q/V routing inside the existing cached Ouro generation loop."""
from contextlib import contextmanager
from functools import partial

import torch

from experiments.peft_replication import native_generation as native
from experiments.peft_replication.protocol import check
from . import MASKS
from .intervention import installed


class Trace:
    def __init__(self, backend, arms, mask):
        self.backend = backend
        self.route = [arms[int(bit)] for bit in mask]
        self.calls, self.cache, self.checked = 0, None, False
        self.positions, self.offsets = [], []

    def select(self, i, layer, args, kwargs):
        ut = kwargs["current_ut"]
        check((ut, i) == divmod(self.calls % 96, 24) and self.backend.step == ut + 1,
              "Wrong cached recurrence or layer order")
        if not self.calls:
            self.cache = kwargs["past_key_value"]
        check(kwargs["use_cache"] and self.cache is not None and kwargs["past_key_value"] is self.cache,
              "Lost or replaced generation cache")
        if not (self.calls % 96):
            self.positions.append(kwargs["position_ids"])
            self.offsets.append(kwargs["cache_position"])
        check(kwargs["position_ids"] is self.positions[-1] and kwargs["cache_position"] is self.offsets[-1],
              "Changed position tensor within a decode step")
        attn = layer.self_attn
        q, v = self.route[ut][2*i:2*i+2]
        if attn.q_proj is not q or attn.v_proj is not v:
            attn.q_proj, attn.v_proj = q, v
        self.calls += 1

    def finish(self, attention, steps, cache):
        check(steps > 0 and self.calls == 96 * steps and self.cache is cache, "Generation trace incomplete")
        # Check positions after the whole batch to avoid per-step device synchronization.
        width, device = attention.shape[1], attention.device
        prefill = (attention.long().cumsum(-1) - 1).masked_fill(attention == 0, 1)
        tail = attention.sum(-1, keepdim=True) + torch.arange(steps - 1, device=device)
        check(self.positions[0].shape == attention.shape and
              all(p.shape == (len(attention), 1) for p in self.positions[1:]) and
              torch.equal(torch.cat(self.positions, 1), torch.cat((prefill, tail), 1)) and
              torch.equal(torch.cat(self.offsets), torch.arange(width + steps - 1, device=device)),
              "Incorrect left-padding position or cache offset")
        self.checked = True
        return self.calls


@contextmanager
def routed(backend, arms, mask):
    layers = backend.model.model.layers
    check(mask in MASKS and len(arms) == 2 and len(layers) == 24 and all(len(x) == 48 for x in arms),
          "Unexpected routing mask or projections")
    trace, handles = Trace(backend, arms, mask), []
    with installed(backend, arms[0]):
        try:
            for i, layer in enumerate(layers):
                handles.append(layer.register_forward_pre_hook(partial(trace.select, i), with_kwargs=True))
            yield trace
            check(trace.checked, "Generation trace unchecked")
        finally:
            for handle in handles:
                handle.remove()


@torch.inference_mode()
def generate_batch(backend, arms, mask, part, cap):
    """Only prompts enter this function. Release the entire cache before the next batch."""
    ids = torch.tensor(part.ids, device="cuda")
    attention = torch.tensor(part.attention, device="cuda")
    width = ids.shape[1]
    with routed(backend, arms, mask) as trace:
        output = native.generate(backend, ids, attention, cap)
        seqs = output.sequences[:, width:]
        calls = trace.finish(attention, seqs.shape[1], output.past_key_values)
    layout = native.layout(part.signature, width, part.index, seqs.shape[1])
    return seqs.tolist(), dict(layout, physical_calls=calls)

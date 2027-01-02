"""CPU-only routing checks. No pretrained weights or Ouro model needed."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from looplora.backends import Target
from . import MASKS, examples, intervention
from .test_examples import Tokenizer


class Recorder(nn.Module):
    """Log which exact projection objects the layer would use on this call."""

    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(2, 2, bias=False)
        self.self_attn.v_proj = nn.Linear(2, 2, bias=False)
        self.calls = []
        self.requires_grad_(False).eval()

    def forward(self, *, current_ut, position_ids):
        self.calls.append((current_ut, self.self_attn.q_proj, self.self_attn.v_proj))


class Trace:
    """Simulate the four loop callbacks. Return fixed arithmetic for parity tests."""

    def __init__(self):
        self.layers = [Recorder(), Recorder()]
        self.model = SimpleNamespace(model=SimpleNamespace(layers=self.layers))
        self.offset = 0
        self.drift = False

    def targets(self):
        for i, block in enumerate(self.layers):
            for key in ("q_proj", "v_proj"):
                yield Target(f"core.{i}.{key}", block.self_attn, key)

    def hidden_at_depths(self, ids, attention_mask, depths):
        assert depths == (4,)
        positions = torch.arange(ids.shape[1])[None, :] + self.offset
        value = 0
        for t in range(4):
            self.step = t + 1
            for layer in self.layers:
                layer(current_ut=t, position_ids=positions)
            value = value * 2 + int(self.layers[0].self_attn.q_proj.weight[0, 0])
        if self.drift and len(self.layers[0].calls) > 4:
            value += 1
        return (torch.full((*ids.shape, 1), value, dtype=torch.float32),)

    def project(self, x):
        logits = torch.zeros((len(x), 9))
        logits[:, 2] = x[:, 0]
        return logits


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.backend = Trace()
        self.bare = tuple(getattr(t.parent, t.attribute) for t in self.backend.targets())
        self.old, self.new = deepcopy(self.bare), deepcopy(self.bare)
        for i, group in enumerate((self.old, self.new)):
            for module in group:
                module.weight.fill_(i)
        self.b = examples.batch([examples.prepare(Tokenizer(), "binary_alternation",
                                                    {"prompt": "P", "target": "0"})], "cpu")

    def restored(self):
        self.assertEqual(tuple(getattr(t.parent, t.attribute) for t in self.backend.targets()), self.bare)
        for layer in self.backend.layers:
            self.assertFalse(layer._forward_pre_hooks)

    def test_all_masks_select_exact_modules_at_both_layers(self):
        for mask in MASKS:
            with intervention.switched(self.backend, self.old, self.new, mask, self.b.ids.shape[1]):
                self.backend.hidden_at_depths(self.b.ids, self.b.attention, (4,))
            for i, layer in enumerate(self.backend.layers):
                expected = [(t, *(self.old, self.new)[int(bit)][2*i:2*i+2])
                            for t, bit in enumerate(mask)]
                self.assertEqual(layer.calls[-4:], expected)
            self.restored()

    def test_invalid_mask_or_out_of_order_layer_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "mask"):
            with intervention.switched(self.backend, self.old, self.new, "11", 4):
                pass
        with self.assertRaisesRegex(ValueError, "order"):
            with intervention.switched(self.backend, self.old, self.new, "1100", 4):
                self.backend.step = 1
                self.backend.layers[1](current_ut=0, position_ids=torch.arange(4)[None, :])
        self.restored()

    def test_wrong_positions_and_incomplete_forward_are_detected(self):
        self.backend.offset = 1
        with self.assertRaisesRegex(ValueError, "position"):
            with intervention.switched(self.backend, self.old, self.new, "0000", self.b.ids.shape[1]):
                self.backend.hidden_at_depths(self.b.ids, self.b.attention, (4,))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            with intervention.switched(self.backend, self.old, self.new, "1111", 4):
                pass
        self.restored()

    def test_failed_forward_restores_all_layers_and_preserves_exception(self):
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            with intervention.switched(self.backend, self.old, self.new, "0101", 4):
                self.backend.step = 1
                self.backend.layers[0](current_ut=0, position_ids=torch.arange(4)[None, :])
                raise RuntimeError("interruption")
        self.restored()

    def test_full_batch_uses_nineteen_calls_and_correct_mask_order(self):
        result = intervention.probe(self.backend, self.b, self.old, self.new, deepcopy(self.old))
        self.assertEqual(len(self.backend.layers[0].calls), 4 * 19)
        expected = torch.log_softmax(torch.arange(16)[:, None].float() *
                                     torch.nn.functional.one_hot(torch.tensor(2), 9), dim=1)[:, 2]
        torch.testing.assert_close(torch.from_numpy(result["answer_logp"])[0].float(), expected)
        self.restored()

    def test_different_null_weights_or_native_endpoint_drift_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "null"):
            intervention.probe(self.backend, self.b, self.old, self.new, deepcopy(self.new))
        self.restored()
        for layer in self.backend.layers:
            layer.calls.clear()
        self.backend.drift = True
        with self.assertRaisesRegex(ValueError, "endpoint"):
            intervention.probe(self.backend, self.b, self.old, self.new, deepcopy(self.old))
        self.restored()


if __name__ == "__main__":
    unittest.main()

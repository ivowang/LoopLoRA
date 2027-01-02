"""Manually fire the pre-hooks. No model forward or GPU is used."""
from types import SimpleNamespace
import unittest

import torch

from . import MASKS, free_decode


class FreeHookTests(unittest.TestCase):
    def setUp(self):
        self.original, *self.arms = [tuple(object() for _ in range(48)) for _ in range(3)]
        self.layers = [torch.nn.Module() for _ in range(24)]
        targets = []
        for i, layer in enumerate(self.layers):
            layer.self_attn = SimpleNamespace(q_proj=self.original[2*i], v_proj=self.original[2*i+1])
            for name in ("q_proj", "v_proj"):
                targets.append(SimpleNamespace(parent=layer.self_attn, attribute=name))
        self.backend = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=self.layers)),
                                       targets=lambda: targets)
        self.attention = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
        self.cache = object()

    def emit(self, mask, t, *, bad_position=False, bad_cache=False, wrong_ut=False):
        positions = (torch.tensor([[1, 1, 0, 1], [0, 1, 2, 3]]) if t == 0
                     else torch.tensor([[t + 1], [t + 3]]))
        if bad_position:
            positions += 1
        cache_position = torch.arange(4) if t == 0 else torch.tensor([3 + t])
        for ut in range(4):
            self.backend.step = ut + 1
            for i, layer in enumerate(self.layers):
                hook, = layer._forward_pre_hooks.values()
                hook(layer, (), dict(current_ut=1 if wrong_ut else ut, position_ids=positions,
                                     cache_position=cache_position, use_cache=True,
                                     past_key_value=object() if bad_cache else self.cache))
                bank = self.arms[int(mask[ut])]
                self.assertIs(layer.self_attn.q_proj, bank[2*i])
                self.assertIs(layer.self_attn.v_proj, bank[2*i+1])

    def restored(self):
        for i, layer in enumerate(self.layers):
            self.assertFalse(layer._forward_pre_hooks)
            self.assertIs(layer.self_attn.q_proj, self.original[2*i])
            self.assertIs(layer.self_attn.v_proj, self.original[2*i+1])

    def test_three_steps_use_the_same_mask_and_ninety_six_slots_per_step(self):
        for mask in MASKS:
            with free_decode.routed(self.backend, self.arms, mask) as audit:
                for t in range(3):
                    self.emit(mask, t)
                self.assertEqual(audit.finish(self.attention, 3, self.cache), 3 * 96)
            self.restored()

    def test_wrong_step_start_lost_cache_or_position_drift_aborts_and_restores(self):
        for key, reason in (("wrong_ut", "order"), ("bad_cache", "cache"), ("bad_position", "position")):
            with self.assertRaisesRegex(ValueError, reason):
                with free_decode.routed(self.backend, self.arms, "1010") as audit:
                    self.emit("1010", 0)
                    self.emit("1010", 1, **{key: True})
                    audit.finish(self.attention, 2, self.cache)
            self.restored()

    def test_partial_trace_or_missing_validation_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            with free_decode.routed(self.backend, self.arms, "1000") as audit:
                self.emit("1000", 0)
                audit.finish(self.attention, 2, self.cache)
        with self.assertRaisesRegex(ValueError, "unchecked"):
            with free_decode.routed(self.backend, self.arms, "1000"):
                self.emit("1000", 0)
        self.restored()


if __name__ == "__main__":
    unittest.main()

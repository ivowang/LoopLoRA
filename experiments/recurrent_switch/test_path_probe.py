import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import test_intervention
from .path_probe import capture, readouts, probe
from .path_metrics import summarize, validate_pair, PARTS


class Inspect(test_intervention.Trace):
    def __init__(self):
        super().__init__()
        self.model.model.norm = nn.Identity()
        self.count = 4

    def hidden_at_depths(self, *args):
        (x,) = super().hidden_at_depths(*args)
        for _ in range(self.count):
            x = self.model.model.norm(x)
        return (x,)


class SplitTests(unittest.TestCase):
    def test_link_is_a_normalizer_not_a_gold_token_contribution(self):
        z = torch.tensor(
            [
                [5.0, 3.0, -1.0, 1.0],
                [1.0, 4.0, 0.0, -2.0],
                [1.0, 7.0, -1.0, -1.0],
                [3.0, 0.0, -2.0, 4.0],
            ],
            dtype=torch.float64,
        )
        b, e, later, f = z
        q = e + later - b
        pb, pe, pl, _ = z.softmax(-1)
        link = -torch.log((pe * pl / pb).sum())
        delta = f - q
        ref = (
            q.log_softmax(0)
            - e.log_softmax(0)
            - later.log_softmax(0)
            + b.log_softmax(0)
        )
        torch.testing.assert_close(ref, link.expand_as(ref))
        torch.testing.assert_close(
            f.log_softmax(0) - q.log_softmax(0),
            delta - (q.softmax(0) * delta.exp()).sum().log(),
        )

    def setUp(self):
        basic = test_intervention.InterventionTests()
        basic.setUp()
        self.b, self.arms = basic.b, (basic.old, basic.new)
        self.m = Inspect()

    def test_additive_logits_can_have_nonzero_interaction(self):
        d = probe(self.m, self.b, self.arms)["answer"]
        v = summarize(d)
        self.assertGreater(abs(v["link"][0]), 0.1)
        self.assertAlmostEqual(v["link"][0], v["interaction"][0])
        for k in (
            "projection",
            "normalization",
            "path",
            "fixed_margin",
            "residual_rms",
        ):
            self.assertAlmostEqual(v[k][0], 0)
        self.assertAlmostEqual(v["early_rms"][0], 12)
        self.assertAlmostEqual(v["late_rms"][0], 3)
        z = np.zeros((1, 16))
        z[:, [0, 12, 3, 15]] = d[:, :4]
        validate_pair(d, z)
        with self.assertRaisesRegex(ValueError, "replicate"):
            validate_pair(d, z[:, ::-1])

    def test_last_norm_path_slot_and_shape_check(self):
        self.m.count = 3
        with self.assertRaisesRegex(ValueError, "normalization"):
            capture(self.m, self.b, self.arms, "1100")
        self.assertFalse(self.m.model.model.norm._forward_pre_hooks)
        self.m.count = 4
        self.m.model.model.norm = Square()
        raw = [torch.full((*self.b.ids.shape, 1), x) for x in (2.0, 1.0, 4.0, 3.0)]
        data = readouts(self.m, self.b, [(h, self.m.model.model.norm(h)) for h in raw])
        v = summarize(data["answer"])
        self.assertAlmostEqual(v["path"][0], 0.0)
        self.assertGreater(abs(v["normalization"][0]), 1e-5)
        self.assertAlmostEqual(v["fixed_margin"][0], -4.0)
        self.assertAlmostEqual(v["interaction"][0], sum(v[k][0] for k in PARTS))
        with self.assertRaises(ValueError):
            summarize(data["answer"][:, :-1])

    def test_fixed_competitor_is_frozen_to_before(self):
        g = torch.tensor([0, 1, 1])
        z = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0], [4.0, 5.0, 1.0]])
        other = torch.tensor([[1.0, 0.0, 8.0], [1.0, 3.0, 8.0], [1.0, 4.0, 8.0]])
        batch = SimpleNamespace(
            gold=g,
            grid=torch.tensor([[0, 1, 2]]),
            masks={"answer": torch.tensor([[True, True, False]])},
        )
        from .path_probe import fixed

        frag = fixed(batch, [z, other, z, z])
        self.assertEqual(frag[1].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(frag[0].tolist(), [1.0, -1.0, 1.0])


class Square(nn.Module):
    def forward(self, h):
        return h.square()

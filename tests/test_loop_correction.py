import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from looplora.correction import DepthLoRA, History, margins, center, delta_weights
from looplora.adapters import Basis
from looplora.lora import LoRAAdapter


def normalized(t):
    return t / t.norm(dim=-1, keepdim=True)


class TestProjection(unittest.TestCase):
    def test_matches_static_then_per_call(self):
        torch.manual_seed(1)
        p = LoRAAdapter(8, 5, Basis("static", 3), device="cpu")
        p.start_task(4)
        a, b = p._factors()
        nn.init.normal_(b)
        t = torch.randn(3, 8)
        q = DepthLoRA(p, 3)
        self.assertEqual(id(q.branches[0].a), id(a))
        for d in range(1, 4):
            self.assertTrue(torch.equal(p(t, d), q(t, d)))
        with torch.no_grad():
            q.c.copy_(center(torch.randn_like(q.c)))
        weights = delta_weights(a, b, q.c)
        for d in range(1, 4):
            y = q(t, d)
            torch.testing.assert_close(y, F.linear(t, weights[d-1]))
            grad, = torch.autograd.grad(y.sum(), (q.c,))
            self.assertEqual(torch.count_nonzero(grad).item(), 4)
            self.assertTrue(grad[d-1].abs().sum() > 0)
        torch.testing.assert_close(weights.mean(0), b @ a)
        with self.assertRaises(ValueError):
            q(t, 0)
        with self.assertRaises(ValueError):
            q(t, 4)

    def test_margin_answer_equal_weight_tie_and_empty(self):
        logits = torch.tensor([[3., 2, 1], [5., 1, 2], [0., 2, -1],
                               [1., 0, 1], [4., 0, 0]], requires_grad=True)
        gold = torch.tensor([0, 0, 1, 0, 1])
        score, n, stats = margins(logits, gold, [2, 2, 1], eos=1)
        self.assertAlmostEqual(score.item(), 4.)
        self.assertEqual(n, 2)
        self.assertEqual(stats, dict(selected=3, tokens=5, answers=3, covered=2,
                                     selected_eos=1, only_eos=1, ties=1))
        score.backward()
        torch.testing.assert_close(logits.grad, torch.tensor(
            [[.5, -.5, 0.], [.5, 0., -.5], [-1., 1., 0.], [0., 0., 0.], [0., 0., 0.]]))
        zero, n, _ = margins(logits[-1:], gold[-1:], [1], eos=1)
        self.assertEqual(n, 0)
        self.assertEqual(float(zero.detach()), 0.)

    def test_no_leakage_from_other_answers(self):
        logits = torch.tensor([[3., 2, 1], [1., 2, 3]], requires_grad=True)
        val, n, _ = margins(logits, torch.tensor([0, 2]), [1, 1], eos=2)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(float(val.detach()), 2.)


class TestHistory(unittest.TestCase):
    def test_no_conflict_identical_and_slack_is_persistent(self):
        h = History(rho=.03)
        c = torch.zeros(1, 2, 1)
        x = torch.tensor([1., 0.])
        h.append(torch.tensor([[1., 0.]]), torch.ones(1, 1, 2, 1), x, c)
        for i, target in enumerate([1.3, 1.15, .98]):
            q = torch.tensor([target, 0.])
            y, c, info = h.apply(x, q, c, torch.tensor([1., 0.]), torch.ones_like(c))
            if i < 2:
                self.assertTrue(torch.equal(q, y))
            else:
                self.assertAlmostEqual(y[0].item(), 1., places=6)
                self.assertEqual(info["span"], 0)
            self.assertAlmostEqual(h.b[0], y[0].item()-1., places=7)
            self.assertEqual(c.abs().max().item(), 0.)
            x = y

    def test_plain_updates_track_deficit_and_slack(self):
        h = History(.1)
        c = torch.zeros(1, 2, 1)
        x, q = torch.zeros(2), torch.tensor([-.3, .4])
        h.append(torch.eye(2), torch.zeros(2, 1, 2, 1), x, c)
        y, _, _ = h.apply(x, q, c, -q, c, mode="plain")
        np.testing.assert_allclose(h.b, [-.3, .4])
        self.assertTrue(torch.equal(y, q))
        new, _, _ = h.apply(q, q-.1, c, torch.ones(2), c)
        self.assertAlmostEqual(new[0].item(), q[0].item())
        self.assertLess(new[1].item(), q[1].item())
        self.assertLess(h.audit(new, c), 1e-12)

    def test_from_example_and_restart(self):
        h = History(rho=1.)
        x = torch.tensor([0.])
        c = torch.zeros(1, 2, 1)
        h.append(torch.tensor([[-3.]]), torch.tensor([[[[-1.], [-2.]]]]), x, c)
        q = torch.tensor([1.])
        s, t = torch.tensor([-3.]), torch.tensor([[[-2.], [-1.]]])
        y, d, stats = h.apply(x, q, c, s, t)
        self.assertGreater(float(y[0]), 0.)
        self.assertGreater(float(d[0, 0]), 0.)
        self.assertAlmostEqual(float(d.mean()), 0.)
        self.assertLess(abs(h.b[0]), 1e-6)
        self.assertGreater(stats["gain_joint"], stats["gain_shared"])
        self.assertEqual(stats["conflicts"], 1)
        other = History.load(h.state(), "cpu")
        for part, ref in zip(h.apply(y, q, d, s, t)[:2], other.apply(y, q, d, s, t)[:2]):
            self.assertTrue(torch.equal(part, ref))

    def test_cumulative_row_checks_after_appending(self):
        torch.manual_seed(599)
        x, c = torch.randn(50), torch.zeros(3, 4, 2)
        h = History(rho=.1)
        origin = []
        for k in range(5):
            g, u = normalized(torch.randn(3, 50)), center(torch.randn(3, 3, 4, 2))
            h.append(g, u, x, c)
            origin.append((g.double(), u.flatten(1).double(), x, c))
            for _ in range(15):
                before = h.b.copy()
                x, c, info = h.apply(x, x+.01*torch.randn_like(x), c, torch.randn_like(x),
                                     torch.randn_like(c))
                self.assertGreaterEqual(np.min(h.b-np.minimum(before, 0)), -1e-5)
                self.assertAlmostEqual(float(c.mean(1).abs().max()), 0., places=6)
            expected = torch.cat([grad @ (x.double()-base.double()) +
                                  hc @ (c.double()-cc.double()).flatten()
                                  for grad, hc, base, cc in origin])
            np.testing.assert_allclose(h.b, expected.numpy(), atol=1e-8)
        self.assertLess(h.audit(x, c), 1e-9)

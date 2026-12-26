import unittest

import torch
from torch.nn import functional as F

from looplora.lgr import SplitAdam, Calls, combine, response
from experiments.lgr.memory import buckets, residual, selection, sample, teacher


def untied(a, b, x, splits):
    states = x
    for j in range(4):
        states = states + F.linear(F.linear(states, a[j]), b[j])
    return (states.square() * splits).sum()


class GradientTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3295)
        torch.set_num_threads(1)

    def test_call_and_row_sum(self):
        x = torch.randn(5, 3, 6)
        a = .1 * torch.randn(2, 6)
        b = .1 * torch.randn(6, 2)
        w = torch.stack((a.flatten(), b.flatten())).unsqueeze(0)
        for per_row in [0, 5]:
            with Calls(w, 4, per_row) as calls:
                states = x
                for k in range(4):
                    states = states + calls.write(0, k+1, states)
                grad = calls.gradient(states.square().sum())
            self.assertEqual(grad.shape, (per_row or 1, 4, w.numel()))
            for idx, part in enumerate(grad):
                av, bv = a.repeat(4, 1, 1).requires_grad_(), b.repeat(4, 1, 1).requires_grad_()
                mask = torch.ones_like(x)
                if per_row:
                    mask.zero_()
                    mask[idx].fill_(1.)
                da, db = torch.autograd.grad(untied(av, bv, x, mask), (av, bv))
                expected = torch.cat([da.flatten(1), db.flatten(1)], dim=1)
                torch.testing.assert_close(part, expected)
            av, bv = a.requires_grad_(), b.requires_grad_()
            da, db = torch.autograd.grad(untied([av]*4, [bv]*4, x, 1.), (av, bv))
            torch.testing.assert_close(grad.sum((0, 1)), torch.cat((da.flatten(), db.flatten())))
            self.assertFalse(w.requires_grad)

    def test_adam_multi_step_and_resume(self):
        for n in [1, 4]:
            y = torch.randn(48, requires_grad=True)
            init = y.detach().clone()
            adam = torch.optim.AdamW([y], lr=.0003, weight_decay=0.)
            split = SplitAdam(n, y)
            for s in range(10):
                grad = torch.randn(n, 48) * (5 if s % 2 else .002)
                y.grad = grad.sum(0)
                norm = torch.nn.utils.clip_grad_norm_([y], 1.)
                adam.step()
                directions, got = split.update(grad)
                init += directions.sum(0)
                torch.testing.assert_close(norm, got)
                torch.testing.assert_close(init, y.detach(), atol=2e-7, rtol=1e-6)
                if s == 4:
                    split = SplitAdam(n, y, split.state())

    def test_proposals(self):
        g = torch.randn(17, 4, 32)
        for kind, count in [('loop', 4), ('tied', 1), ('sample', 4)]:
            q = combine(g, kind)
            self.assertEqual(len(q), count)
            torch.testing.assert_close(q.sum(0), g.sum((0, 1)), rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.equal(combine(g, 'loop'), g.sum(0)))
        with self.assertRaises(ValueError):
            combine(g[:1], 'sample')

    def test_jacobian_paired_and_independent(self):
        # Two old tasks. In the first the calls cancel exactly. In the second they add.
        u = torch.eye(2)
        s = torch.tensor([[[1., -2.], [-1., 2.]], [[1., 2.], [1., 2.]]])
        h = torch.randn_like(s)
        linear, joint, separate = response(u, h, s)
        torch.testing.assert_close(linear, h.sum(1).double())
        self.assertTrue(torch.equal(joint[0], torch.zeros_like(joint[0])))
        self.assertTrue(torch.equal(joint[1], 2 * separate[1]))
        self.assertGreater(float(separate[0].trace()), 0)


class MemoryTest(unittest.TestCase):
    def test_anchor(self):
        torch.manual_seed(35)
        logits = torch.randn(9, 70)
        logits[0, :5] += 40.
        labels = teacher(logits, 32)
        p = buckets(logits, labels[0])
        torch.testing.assert_close(p.sum(-1), torch.ones(9))
        self.assertEqual(p.shape, (9, 33))
        w = logits.clone().requires_grad_()
        r = residual(w, *labels)
        self.assertLess(float(r.detach().abs().max()), 1.e-6)
        self.assertTrue(torch.isfinite(torch.autograd.grad(r.sum(), w)[0]).all())
        shift = logits + torch.randn_like(logits)
        z = residual(shift, *labels)
        torch.testing.assert_close(z, 2 * (buckets(shift, labels[0]).sqrt() - p.sqrt()), atol=1e-6, rtol=1e-6)
        self.assertFalse(labels[1].requires_grad)

    def test_cache(self):
        order = [list(range(1600)) for _ in range(10)]
        for t in [1, 2, 3, 8, 9]:
            ids = selection(order, t)
            self.assertEqual(len(ids), t)
            self.assertEqual(sum(map(len, ids)), 256)
            self.assertLessEqual(max(map(len, ids)) - min(map(len, ids)), 1)
            if t > 1:
                prev = selection(order, t-1)
                for x, y in zip(ids, prev):
                    self.assertTrue(set(x) <= set(y))
            seen = [set() for _ in ids]
            for step in range(max(map(len, ids))):
                for i, j in enumerate(sample(ids, step)):
                    seen[i].add(j)
            self.assertEqual(seen, list(map(set, ids)))
        self.assertEqual(selection(order, 8), selection(order, 8))
        with self.assertRaises(ValueError):
            selection(order, 11)

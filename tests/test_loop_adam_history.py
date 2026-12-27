import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from looplora.loop_adam_history import History, Response


class HistoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(297)
        self.p, self.r, self.d = 6, 3, 7
        # Tasks have different numbers of samples. Q and V see the same inputs
        # but each has its own effective increment at each exit.
        self.tasks = [
            (torch.randn(self.p // 2, self.d, n, dtype=torch.float64) / n**.5,
             torch.randn(self.p, self.d, self.d, dtype=torch.float64))
            for n in (2, 11, 5)
        ]

    def history(self, dtype=torch.float64):
        hist = History()
        for x, m in self.tasks:
            hist.update((x @ x.mT).to(dtype), m.to(dtype))
        return hist

    def test_task_means_and_checkpoint(self):
        history = History.load(History().state(), 'cpu')
        self.assertEqual(history.count, 0)
        cs, hs, bs = [], [], []
        for index, (x, m) in enumerate(self.tasks, 1):
            inputs = x.repeat_interleave(2, dim=0)
            cs.append(x @ x.mT)
            hs.append((m @ inputs) @ inputs.mT)
            bs.append((m @ inputs).square().sum((1, 2)))
            history.update(cs[-1].clone().requires_grad_(), m.clone().requires_grad_())
            self.assertEqual(history.count, index)
            for actual, parts in [(history.c, cs), (history.h, hs), (history.b, bs)]:
                self.assertFalse(actual.requires_grad)
                torch.testing.assert_close(actual, torch.stack(parts).mean(0))
            saved = history.state()
            self.assertTrue(all(saved[k].device.type == 'cpu' for k in ('c', 'h', 'b')))
            history = History.load(saved, 'cpu')
        torch.testing.assert_close(history.b.sum(), torch.stack(bs).mean(0).sum())

    def test_reject_misaligned_history(self):
        history = self.history()
        with self.assertRaises(ValueError):
            history.update(history.c, history.h[:-1])
        with self.assertRaises(ValueError):
            history.update(history.c[:1], history.h[:2])
        saved = history.state()
        for patch in [dict(count=-1), dict(count=0), dict(h=history.h[:-1]), dict(b=history.b[:, None])]:
            with self.assertRaises(ValueError):
                History.load(dict(saved, **patch), 'cpu')

    def test_host_layout_and_cached_stage_must_match(self):
        hist = self.history()
        a = torch.randn(self.p, self.r, self.d, dtype=hist.c.dtype)
        b = torch.randn(self.p, 1, self.d*self.r, dtype=hist.c.dtype)
        with self.assertRaises(ValueError):
            Response(hist, frozen=hist.h)
        with self.assertRaises(ValueError):
            Response(hist, a[:1], hist.h)
        with self.assertRaises(ValueError):
            Response(hist).gradient(b)
        response = Response(hist, a, hist.h)
        with self.assertRaises(ValueError):
            response.score(b.expand(-1, 2, -1))
        hist.update(hist.c.clone(), hist.h.clone())
        with self.assertRaises(ValueError):
            response.change(b, b)

    def test_step_uses_low_rank_products_and_no_scalar_reads(self):
        class Products(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.sizes = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten._local_scalar_dense.default:
                    raise AssertionError("Step read a device scalar")
                result = func(*args, **(kwargs or {}))
                if func in (torch.ops.aten.bmm.default, torch.ops.aten.baddbmm.default):
                    self.sizes.append([t.shape[-2:] for t in (*args, result) if torch.is_tensor(t)])
                return result

        history = self.history()
        for fixed in (True, False):
            a = torch.randn(self.p, self.r, self.d, dtype=history.c.dtype) if fixed else None
            response = Response(history, a, history.h if fixed else None)
            theta = torch.randn(self.p, 1 if fixed else 2, self.r*self.d, dtype=history.c.dtype)
            directions = torch.randn(4, *theta.shape, dtype=theta.dtype)
            with Products() as trace:
                response.score(theta)
                response.gradient(theta)
                response.quadratic(theta, directions)
                response.change(theta, directions[0])
            self.assertTrue(trace.sizes)
            for product in trace.sizes:
                self.assertNotEqual(product[-1], (self.d, self.d))
                if fixed:
                    self.assertNotIn((self.d, self.d), product)

    def test_no_history(self):
        response = Response(History())
        theta = torch.randn(self.p, 2, self.r * self.d)
        basis = torch.randn(4, *theta.shape)
        self.assertEqual(response.score(theta), 0)
        self.assertEqual(response.change(theta, basis[0]), 0)
        torch.testing.assert_close(response.gradient(theta), torch.zeros_like(theta))
        a, k = response.quadratic(theta, basis)
        torch.testing.assert_close(a, torch.zeros(4))
        torch.testing.assert_close(k, torch.zeros(4, 4))

    def check_against_outputs(self, fixed, dtype):
        # The reference only uses actual outputs on historical samples in FP64.
        # Its central difference is exact because the map is at most quadratic.
        p, r, d = self.p, self.r, self.d
        theta = torch.randn(p, 1 if fixed else 2, r*d, dtype=dtype)
        basis = torch.randn(4, *theta.shape, dtype=dtype)
        delta = .17 * torch.randn_like(theta)
        a, frozen = None, None
        if fixed:
            a = torch.randn(p, r, d, dtype=dtype)
            a[-2, 1:].zero_()
            a[-1].zero_()
            frozen = self.tasks[-1][1].to(dtype)

        def residual(w):
            b = w[:, -1].reshape(p, d, r)
            total = frozen.double() + b @ a.double() if fixed else b @ w[:, 0].reshape(p, r, d)
            outputs = [((total - m) @ x.repeat_interleave(2, 0)).flatten() for x, m in self.tasks]
            return torch.cat(outputs) / len(outputs)**.5

        w = theta.double().detach().requires_grad_()
        err = residual(w)
        loss = err.square().sum()
        grad, = torch.autograd.grad(loss, w)
        tangents = torch.stack([(residual(w+v) - residual(w-v)) / 2 for v in basis.double()])
        expected_change = residual(w + delta.double()).square().sum() - loss
        with torch.autocast('cpu', dtype=torch.bfloat16):
            history = self.history(dtype)
            response = Response(history, a, frozen)
            score = response.score(theta)
            actual_grad = response.gradient(theta)
            linear, quadratic = response.quadratic(theta, basis)
            change = response.change(theta, delta)
        tol = 2.e-5 if dtype == torch.float32 else 2.e-10
        for actual, expected in [(score, loss), (actual_grad, grad), (linear, tangents @ err),
                                 (quadratic, tangents @ tangents.mT), (change, expected_change)]:
            torch.testing.assert_close(actual, expected.to(dtype), rtol=tol, atol=tol)
        torch.testing.assert_close(quadratic, quadratic.mT, rtol=0, atol=0)
        if fixed:
            c = history.c.repeat_interleave(2, 0)
            torch.testing.assert_close(response.gram, a @ c @ a.mT)
            self.assertEqual(actual_grad[-1].count_nonzero(), 0)
        else:
            self.assertIsNone(response.gram)

    def test_trainable_factors(self):
        for dtype in (torch.float64, torch.float32):
            self.check_against_outputs(False, dtype)

    def test_fixed_input_with_committed_increments(self):
        for dtype in (torch.float64, torch.float32):
            self.check_against_outputs(True, dtype)

    def test_mixed_product_survives_zero_jacobian(self):
        history = History()
        history.update(torch.eye(2)[None], torch.zeros(2, 2, 2))
        response = Response(history)
        theta = torch.zeros(2, 2, 2)
        delta = torch.ones_like(theta)
        linear, quadratic = response.quadratic(theta, delta[None])
        self.assertEqual(linear.item(), 0)
        self.assertEqual(quadratic.item(), 0)
        self.assertEqual(response.change(theta, delta).item(), 8)

    def test_signed_change_smaller_than_absolute_score_resolution(self):
        history = History()
        history.update(torch.eye(2)[None], torch.zeros(2, 2, 2))
        response = Response(history)
        theta = torch.ones(2, 2, 2)
        theta[1].mul_(10)
        delta = torch.zeros_like(theta)
        delta[0, 1, 0] = -torch.finfo(theta.dtype).eps
        self.assertEqual(response.score(theta + delta) - response.score(theta), 0)
        torch.testing.assert_close(response.change(theta, delta), 4 * delta[0, 1, 0], atol=1e-13, rtol=1e-6)

    def test_fixed_input_annihilates_old_samples(self):
        history = History()
        history.update(torch.diag(torch.tensor([0., 1.]))[None], torch.randn(2, 2, 2))
        response = Response(history, torch.tensor([[[1., 0.]], [[2., 0.]]]))
        theta = torch.randn(2, 1, 2)
        directions = torch.randn(3, *theta.shape)
        self.assertEqual(response.score(theta), history.b.sum())
        self.assertEqual(response.change(theta, directions[0]), 0)
        for value in (response.gradient(theta), *response.quadratic(theta, directions)):
            self.assertEqual(value.count_nonzero(), 0)

    def test_nonaxial_null_row_does_not_create_negative_energy(self):
        x=torch.tensor([3540.,3019.,3525.,3034.])/4096
        c=torch.outer(x,x)[None]
        a=torch.tensor([[[.5,.5,-.5,-.5]],[[0.,0.,0.,0.]]])
        history=History()
        history.update(c,torch.zeros(2,4,4))
        self.assertEqual(int((a@x).count_nonzero()),0)
        response=Response(history,a)
        self.assertEqual(int(response.gram.count_nonzero()),0)

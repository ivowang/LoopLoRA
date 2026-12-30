import unittest
import torch
from experiments.ffn_trajectory import core as c


class DirectionTests(unittest.TestCase):
    def test_probe_isolation_and_small_pool(self):
        cal = list(range(128))
        a, b, probe = c.split(6, list(range(154)), cal)
        self.assertEqual((a, b), (cal[:64], cal[64:]))
        self.assertEqual(sorted(probe), list(range(128, 154)))
        keys = list(range(154))
        keys[-1] = 0
        self.assertNotIn(153, c.split(6, keys, cal)[2])
        keys[77] = 12
        with self.assertRaises(ValueError):
            c.split(6, keys, cal)

    def test_prefix_is_strictly_causal_and_segment_local(self):
        idx = c.past([13, 2, 1, 7])
        self.assertEqual(idx.shape, (3, 23))
        self.assertTrue(torch.equal(c.past([13,21])[:,:13],c.past([13])))
        self.assertTrue(torch.equal(idx[:, :13], c.past([13])))
        for start, length in [(0, 13), (13, 2), (15, 1), (16, 7)]:
            self.assertTrue((idx[:, start] == start).all())
            for p in range(start + 1, start + length):
                self.assertTrue(((start <= idx[:, p]) & (idx[:, p] < p)).all())

    def test_gradient_and_moment_contract(self):
        r = torch.Generator().manual_seed(19)
        z = torch.randn(4, 5, 9, generator=r)
        d = torch.randn(5, 7, generator=r)
        v = torch.zeros(9, 7, 4, requires_grad=True)
        y = torch.einsum("dtj,jhd->th", z, v)
        g, = torch.autograd.grad((y * d).sum(), v)
        dest = torch.zeros_like(g)
        c.accumulate(dest, z, d)
        torch.testing.assert_close(g, dest)
        torch.testing.assert_close(c.moments(z), torch.einsum("dtj,etj->jde", z, z))

    def test_rayleigh_and_budgets(self):
        torch.manual_seed(12)
        ga, gb = torch.randn(2, 13, 16, 4)
        old = c.moments(torch.randn(4, 30, 13)) / 30
        new = c.moments(torch.randn(4, 12, 13)) / 12
        out = c.choose(ga, gb, 20, 12, old, new, ['final','mean','trajectory'])
        self.assertEqual(set(out), {'final','mean','trajectory','matched'})
        t = out['trajectory']
        self.assertTrue(torch.equal(t['idx'], out['matched']['idx']))
        self.assertGreaterEqual(t['scores'].sum().item(), out['final']['scores'].sum().item()-1e-5)
        for name, item in out.items():
            idx, a = item['idx'], item['a']
            self.assertEqual(len(idx.unique()), 4)
            if name in ('final', 'matched'):
                self.assertTrue((a[:, :3] == 0).all())
            rms = torch.einsum('jd,jde,je->j', a, new[idx], a)
            torch.testing.assert_close(rms, torch.ones_like(rms))
            self.assertAlmostEqual(c.energy(item['step'],item['cost']).item(), 1., places=5)
            grad = torch.einsum('jhd,jd->jh', (ga*20+gb*12)[idx]/32, a)
            self.assertLess(float((grad*item['step']).sum()),0.)
            h = torch.einsum('jhd,jhe->jde', ga[idx], gb[idx])
            num = torch.einsum('jd,jde,je->j', a,h,a)
            torch.testing.assert_close(num / item['cost'],item['scores'],rtol=2e-4,atol=2e-5)
            if name=='trajectory':
                k = c.metric(old,new)[idx]
                grad_f = ((h+h.transpose(-2,-1))/2 - k*item['scores'][:,None,None])
                torch.testing.assert_close(torch.einsum('jde,je->jd',grad_f,a), torch.zeros_like(a),
                                           rtol=0., atol=4e-5)

    def test_injection_and_fourth_gradient(self):
        x = torch.randn(4,3,4,requires_grad=True)
        a = torch.randn(4,4)
        v = torch.randn(4,9,requires_grad=True)
        y = torch.randn(3,9)
        written = c.write(y, x, a, v, torch.tensor(0.3))
        ref = torch.einsum("dtj,jd,jh->th", x,a,v)*0.3
        torch.testing.assert_close(written,y+ref)
        written.sum().backward()
        self.assertGreater(float(x.grad[3].norm()),0.)
        self.assertTrue(torch.equal(c.write(y, x, a, v*0, torch.tensor(0.3)),y))

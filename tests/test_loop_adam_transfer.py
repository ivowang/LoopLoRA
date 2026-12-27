import unittest
from unittest.mock import patch
import torch
import numpy as np
from experiments.loop_adam.transfer import panel, geometry, matched, spectrum, check_step, verdict


class TransferTest(unittest.TestCase):
    def test_panels(self):
        for k in range(2,11):
            for t in range(1,k+1):
                pieces=[panel(k,t,j) for j in (400,800,1200)]
                self.assertEqual(list(map(len,pieces)),[86,85,85])
                self.assertEqual(sorted(sum(pieces,[])),list(range(256)))
        with self.assertRaises(ValueError):
            panel(3,4,400)

    def test_tangents(self):
        torch.manual_seed(6)
        u=torch.randn(4,128,dtype=torch.float64)
        s=u.sum(0)
        g=-u[0]
        t=torch.randn_like(s)
        a,b,m=geometry(s,g,u,t)
        for v in [a,b]:
            self.assertAlmostEqual(float(v@s),0.,places=7)
            self.assertAlmostEqual(float(v@g),0.,places=7)
            self.assertLess(float(v@t),0)
        self.assertAlmostEqual(m['slope_loop'],float(-a@t))
        self.assertAlmostEqual(m['slope_global'],float(-b@t))
        self.assertLessEqual(m['tangent_fraction'],1.000001)
        x=torch.randn_like(s)
        y=x+s
        z=matched(x,y,g,b,.9)
        self.assertAlmostEqual(float((z-y).norm()),.9)
        self.assertAlmostEqual(float(g@(z-y)),0.)
        self.assertAlmostEqual(float((z-x).norm()),float(s.norm()))
        self.assertIsNone(matched(x,y,g,None,1.))
        self.assertTrue(torch.equal(matched(x,y,g,None,0.),y))

    def test_null_gradient_and_step(self):
        u=torch.eye(5,dtype=torch.float64)[:4]
        zero=torch.zeros_like(u[0])
        a,b,m=geometry(zero,zero,u,u[-1])
        self.assertIsNone(a)
        self.assertIsNone(b)
        self.assertEqual(m['rho_all'],0.)
        a,b,m=geometry(u[0],zero,u,u[-1])
        self.assertAlmostEqual(m['rho_all'],1.)
        self.assertTrue(torch.allclose(a,b))
        self.assertAlmostEqual(float(matched(zero,u[0],zero,b,.75).norm()),1.)

    def test_projected_roundoff(self):
        torch.manual_seed(4)
        u=torch.randn(4,8,dtype=torch.double)
        s=u.sum(0)
        g=-u[0]
        for t in (g,s,3*g-2*s):
            l,w,m=geometry(s,g,u,t)
            self.assertIsNone(l)
            self.assertIsNone(w)
            self.assertIsNone(m['tangent_fraction'])
        l,w,m=geometry(s,g,u[:1],u[3])
        self.assertIsNone(l)
        self.assertIsNotNone(w)

    def test_report_degenerate_frame(self):
        u=torch.eye(4,dtype=torch.double)
        with patch('experiments.loop_adam.transfer.frame',side_effect=ArithmeticError):
            l,w,geo=geometry(u.sum(0),-u[0],u,-u[-1])
        self.assertIsNone(l)
        self.assertIsNotNone(w)
        self.assertIsNone(geo['tangent_fraction'])
        self.assertIsNone(geo['slope_loop'])
        self.assertFalse(geo['frame_ok'])

    def test_spectrum_and_zero_rank(self):
        a=torch.tensor([[[1.,0.],[0.,1.]],[[0.,1.],[0.,0.]]])
        c=torch.tensor([[[3.,0.],[0.,1.]]])
        info=spectrum(a,c,[2,1])
        self.assertEqual(info['active'],3)
        self.assertEqual(info['minimum'],1.)
        self.assertAlmostEqual(info['min_trace_ratio'],.25)

    def test_spectrum_counts_negative_active_coordinates(self):
        a=torch.tensor([[[1.,0.],[0.,1.]],[[0.,1.],[0.,0.]]])
        c=torch.tensor([[[3.,0.],[0.,-1.e-6]]])
        info=spectrum(a,c,[2,1])
        self.assertLess(info['median'],0.)
        self.assertEqual(info['active'],3)
        self.assertEqual(info['nonpositive'],2)

    def test_replay(self):
        a=dict(ce=.4,norm=.23,motion=.02,accepted=True,reason='accepted',shift=.4,
               radius=.02,change=-.02,gain=.2,movable=.32,dim=3)
        check_step(a,a)
        for k,v in [('accepted',False),('reason','proxy'),('ce',.41),('motion',.1)]:
            with self.assertRaises(ValueError):
                check_step(a,dict(a,**{k:v}))
        with self.assertRaises(ValueError):
            check_step(dict(a,split_error=0.001),a)
        with self.assertRaises(ValueError):
            check_step(a,dict(a,ce=a['ce']+1.e-12))

    def test_matched_review(self):
        x=torch.zeros(3)
        g=torch.tensor([-1.,0.,0.])
        y=torch.tensor([1.,1.,0.])
        z=torch.tensor([1.,0.,1.])
        def risk(y,d):
            return -d[-1]
        self.assertTrue(verdict(x,y,g,z,risk)['accepted'])
        self.assertEqual(verdict(x,y,g,y,risk)['reason'],'unchanged')
        self.assertEqual(verdict(x,y,g,None,risk)['reason'],'unpaired')
        self.assertEqual(verdict(x,y,g,-z,risk)['reason'],'constraint')
        self.assertEqual(verdict(x,y,g,2*z,risk)['reason'],'constraint')
        self.assertEqual(verdict(x,y,-g,z,risk)['reason'],'non_descent')
        self.assertEqual(verdict(x,y,g,torch.tensor([1.,0.,-1.]),risk)['reason'],'proxy')

    def test_insufficient_chord_precision(self):
        x=torch.ones(3)
        y=x+torch.tensor([.0003,.0003,0.])
        g=torch.tensor([-1.,0.,0.])
        v=torch.tensor([0.,0.,float(y[1]-x[1])])
        notes={}
        self.assertIsNone(matched(x,y,g,v,.00015,notes))
        self.assertEqual(notes['unpaired_reason'],'rounding')
        self.assertGreater(notes['construction_error'],2.e-5)

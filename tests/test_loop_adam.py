import unittest

import numpy as np
import torch

from looplora.loop_adam import rotate, sphere, directions


class Quadratic:
    def __init__(self, target):
        self.target = target

    def gradient(self, y):
        return 2*(y-self.target)

    def quadratic(self, y, E):
        f=E.flatten(1)
        return f @ (y-self.target).flatten(), f @ f.mT

    def change(self, y, delta):
        return ((2*(y-self.target)+delta)*delta).sum()


class GeometryTest(unittest.TestCase):
    def test_toy(self):
        x=torch.tensor([0., .2],dtype=torch.float64)
        y=torch.tensor([1., .4],dtype=torch.float64)
        g=torch.tensor([-1.,0.],dtype=torch.float64)
        u=torch.tensor([[.5,.3],[.5,-.1]],dtype=torch.float64)
        z,stat=rotate(x,y,g,u,Quadratic(torch.tensor([1.,0.])))
        self.assertTrue(stat["accepted"])
        torch.testing.assert_close(z, y.new_tensor([1.,0.]))
        self.assertEqual(stat["dim"],1)
        self.assertAlmostEqual(stat["change"],-.16)
        z,stat=rotate(x,y,g,u,Quadratic(y))
        self.assertTrue(torch.equal(y,z))
        self.assertFalse(stat['accepted'])

    def test_sphere(self):
        r=np.random.default_rng(4)
        for d in (1,2,3,4):
            for _ in range(5):
                p=r.normal(size=d)
                m=r.normal(size=(d,d))
                a=r.normal(size=d)
                K=m@m.T
                z=sphere(p,a,K)
                self.assertAlmostEqual(np.linalg.norm(p),np.linalg.norm(z))
                trials=r.normal(size=(2000,d))
                trials*=np.linalg.norm(p)/np.linalg.norm(trials,axis=1,keepdims=True)
                def f(delta):
                    return ((delta@K)*delta).sum(-1)+2*delta@a
                self.assertLessEqual(f(z-p),min(f(trials-p))+1e-9)
        p=np.array([0.,0.,2.])
        np.testing.assert_allclose(sphere(p,np.zeros(3),np.zeros((3,3))),p)
        z=sphere(p,np.array([0.,0.,6.]),np.diag([1.,1.,3.]))
        self.assertAlmostEqual(z[2],0.)
        self.assertAlmostEqual(np.linalg.norm(z),2.)

    def test_fallback(self):
        g=torch.tensor([1.,0.])
        for s,u in ((g,torch.eye(2)),(-g,torch.eye(2)),(-g,-g[None]),(-g,torch.zeros(4,2))):
            z,stat=rotate(torch.zeros_like(g),s,g,u,Quadratic(g))
            self.assertTrue(torch.equal(s,z))
            self.assertFalse(stat["accepted"])

    def test_equalities(self):
        torch.manual_seed(2)
        x=torch.randn(4,2,64)
        for _ in range(5):
            u=torch.randn(4,*x.shape)*.001
            y=x+u.sum(0)
            g=-u[0]
            q=Quadratic(torch.randn_like(y))
            for basis in (u,None,torch.cat((u[:2],u[:2]))):
                z,stat=rotate(x,y,g,basis,q)
                if stat["dim"]==1 and not stat["accepted"]:
                    axis=u[1]-g*((u[1]*g).sum()/g.square().sum())
                    flip=-2*axis*(((y-x)*axis).sum()/axis.square().sum())
                    self.assertGreaterEqual(float(q.change(y,flip)),0.)
                    self.assertTrue(torch.equal(y,z))
                    continue
                self.assertTrue(stat["accepted"])
                self.assertLess(q.change(y,z-y),0)
                self.assertLess(abs(float(((z-y)*g).sum()))/float(g.norm()*(y-x).norm()),1e-5)
                self.assertLess(abs(float((z-x).norm()/(y-x).norm())-1.),1e-5)

    def test_split_moments(self):
        torch.manual_seed(12)
        p=torch.randn(32,requires_grad=True)
        opt=torch.optim.AdamW([p],weight_decay=0.,lr=.0003)
        m=torch.zeros(4,32)
        ref=m.double()
        for i in range(1,6):
            g=torch.randn_like(m)
            p.grad=g.sum(0)
            norm=torch.nn.utils.clip_grad_norm_([p],1.)
            ref=.9*ref+.1*g.double()*min(1., 1./(float(norm)+1e-6))
            opt.step()
            u=directions(m,g,norm,opt.state[p]['exp_avg_sq'],i,.0003)
            torch.testing.assert_close(m.double(),ref,atol=2e-8,rtol=1e-6)
            expected=-.0003*m.double()/(1-.9**i)/((opt.state[p]['exp_avg_sq'].double()/(1-.999**i)).sqrt()+1.e-8)
            torch.testing.assert_close(u,expected,atol=1e-11,rtol=1e-6)
            self.assertGreater(float(m.norm()),0)

    def test_roundoff_must_not_invent_a_direction(self):
        x=torch.randn(1024)*.1
        data=torch.randn_like(x)
        raw=torch.tensor([.125,.125,.25,.5])[:,None]*data
        v=data.square()*.001
        y=x-.0003*data/(data.abs()+1e-8)
        u=directions(torch.zeros_like(raw),raw,1.,v,1,.0003)
        _,stat=rotate(x,y,data,u,Quadratic(x))
        self.assertEqual(stat["dim"],0)

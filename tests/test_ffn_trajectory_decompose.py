import unittest
from types import SimpleNamespace
import torch

from experiments.ffn_trajectory import decompose as d,core


class Factorial(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        def draw():
            cost=torch.rand(3,4)+.1
            v=torch.randn(3,4,5)
            a=torch.randn(3,4,4)
            return dict(idx=torch.arange(4).expand(3,-1),step=v/core.energy(v,cost)[:,None,None],a=a,cost=cost)
        self.m=draw()
        self.t=draw()

    def test_column_cost_unchanged_in_cross(self):
        v=d.cross(self.m,self.t)
        self.assertTrue(torch.allclose(v.square().mean(2)*self.m['cost'],
                                       self.t['step'].square().mean(2)*self.t['cost']))
        self.assertTrue(((v*self.m['step']).sum(-1)>=0).all())
        self.assertTrue(torch.allclose(d.cross(self.m,self.m),self.m['step']))

    def test_sign_of_eigenvector_cannot_change_the_product(self):
        t=dict(self.t,a=-self.t['a'],step=-self.t['step'])
        self.assertTrue(torch.equal(d.cross(self.m,t),d.cross(self.m,self.t)))
        self.assertTrue(torch.equal(d.cross(t,self.m),-d.cross(self.t,self.m)))

    def test_masks_cover_padded_and_packed_without_crossing(self):
        for padded in (True,False):
            b=SimpleNamespace(ids=torch.zeros((2,6) if padded else (9,)),lengths=[4,5],
                              valid=torch.tensor([0,1,2,3,6,7,8,9,10] if padded else list(range(9))),
                              pos=torch.tensor([2,3,10] if padded else [2,3,8]))
            masks=d.masks(b)
            self.assertTrue(torch.equal(masks['first'].flatten().nonzero().flatten(),b.valid[[0,4]]))
            self.assertTrue(torch.equal(masks['label'].flatten().nonzero().flatten(),b.pos))
            for u,v in (('first','rest'),('label','context')):
                self.assertFalse(torch.any(masks[u]&masks[v]))
                self.assertTrue(torch.equal((masks[u]|masks[v]).flatten().nonzero().flatten(),b.valid))

    def test_masked_writer_measures_only_the_active_coordinates(self):
        m=self.m
        writer=d.Masked(m,torch.ones(3),m['step'],'label')
        prev=torch.randn(3,6,4)
        x=torch.randn(6,4)
        out=torch.randn(6,5)
        valid=torch.arange(5)
        meter=torch.zeros(3)
        writer.active=torch.tensor([0,1,1,0,1,0],dtype=torch.bool).view(-1,1)
        writer.meter=(valid,meter)
        result=writer.hook([prev])(0,3,x,out)
        self.assertTrue(torch.equal(result[[0,3,5]],out[[0,3,5]]))
        self.assertTrue(torch.allclose(meter[0],(result-out).square().sum()/5))

    def test_identical_indices_required(self):
        with self.assertRaises(ValueError):
            d.cross(self.m,dict(self.t,idx=self.t['idx'].flip(1)))

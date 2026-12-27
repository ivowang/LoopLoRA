import unittest
import torch

from experiments.loop_adam.spectra import direct, basis, compare


class SpectraTest(unittest.TestCase):
    def test_projection_with_mask(self):
        torch.manual_seed(9001)
        a=torch.randn(3,2,2,6)
        mask=torch.tensor([[1,1,0],[1,1,1]],dtype=torch.long)
        x=torch.randn(2,3,6)
        x[0,-1]=1.e8
        got=direct(x,mask,2,a.double())
        c=sum(r[:n].double().T@r[:n].double()/n for r,n in zip(x,[2,3]))/8
        expected=a.double()@c@a.double().mT
        torch.testing.assert_close(got,expected,atol=1.e-14,rtol=1.e-14)
        with self.assertRaises(ValueError):
            direct(x,mask[:,1:],2,a.double())

    def test_rank_and_synthetic_null(self):
        a=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
        active={'q':(a,torch.ones(3,2)),'v':(a[:1],torch.ones(3,1))}
        p,r=basis(active,width=3,max_rank=2)
        self.assertEqual(r,[2,1])
        self.assertEqual(p[1,1].abs().sum(),0)
        c=torch.tensor([[[0.,0.,0.],[0.,1.,0.],[0.,0.,1.]]])
        k=p.double()@c.double()@p.mT.double()
        m=compare(p,c,r,k)
        self.assertEqual(m['direct_minimum'],0.)
        self.assertEqual(m['nonpositive'],2)
        c[0,0,0]=1.e-7
        m=compare(p,c,r,k)
        self.assertGreater(m['minimum'],0.)
        self.assertEqual(m['direct_minimum'],0.)
        self.assertGreater(m['max_spectral_error'],0.)
        with self.assertRaises(ValueError):
            basis({'q':(a,torch.ones(3,1))},width=3,max_rank=2)

import unittest
import torch
from experiments.loop_adam.cumulative import energy, mapping, branches, grouped, check_anchors


class CumulativeTest(unittest.TestCase):
    def test_anchor_consistency(self):
        inp=[dict(old=1,stage=i,model=m,source=s,energy=4.,response=float(i)+(m=='loop'))
             for i in range(2,11) for m in ('adam','loop') for s in ('adam','loop')]
        check_anchors(inp)
        for key in ('response','energy'):
            with self.assertRaises(ValueError):
                check_anchors([*inp[:-1],dict(inp[-1],**{key:50.})])
        inp=[dict(r,old=2) for r in inp if r['stage']>2]
        with self.assertRaises(ValueError):
            check_anchors([*inp[:-1],dict(inp[-1],energy=5.)])

    def test_dense_against_activations(self):
        torch.manual_seed(111)
        x=torch.randn(2,15,3,dtype=torch.float64)
        c=x.transpose(-1,-2)@x/15
        m=torch.randn(4,3,3,dtype=torch.float64)
        expect=(m@x.repeat_interleave(2,0).mT).square().sum()/15
        self.assertAlmostEqual(energy(m,c),float(expect),places=11)
        with self.assertRaises(ValueError):
            energy(m[:3],c)

    def test_mapping(self):
        torch.manual_seed(222)
        a=torch.randn(2,3)
        b=torch.randn(3,2)
        state={'q':dict(updates=[(a,b)],subspace=None),'v':dict(updates=[(a,b)],subspace=None)}
        out=mapping(state,3,'cpu')
        self.assertTrue(torch.equal(out[0],(b@a).double()))
        self.assertTrue(torch.equal(branches(state,True)['v']['all']['branches'][0]['a'],a))
        state['q']['updates'].append((a,-b))
        self.assertTrue(torch.allclose(mapping(state,3,'cpu')[0],torch.zeros(3,3).double(),atol=1.e-6))
        with self.assertRaises(ValueError):
            branches(state,True)

    def test_pooled_normalizer_and_alignment(self):
        inp=[]
        for source in ('adam','loop'):
            for model in ('adam','loop'):
                scale=2 if model=='adam' else 3
                for i in (1,2):
                    inp.append(dict(source=source,model=model,stage=3,old=i,
                              energy=scale*i,response=(1 if model=='loop' else 2)*(2 if source=='loop' else 3)*i))
        out=grouped(inp,3)
        self.assertEqual(out['adam_self'],9.)
        self.assertEqual(out['loop_self'],3.)
        self.assertEqual(out['shared_energy'],3.75)
        self.assertEqual(out['adam_pooled'],7.5)
        self.assertEqual(out['loop_pooled'],3.75)
        self.assertAlmostEqual(out['loop_relative'],1.)
        self.assertAlmostEqual(out['adam_relative'],2.)
        with self.assertRaises(ValueError):
            grouped(inp[1:],3)
        with self.assertRaises(ValueError):
            grouped(inp+[inp[0]],3)

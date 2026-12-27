import unittest
import torch
from experiments.loop_adam.cumulative import energy, mapping, branches, grouped, check_anchors, fixed_penalty


class CumulativeTest(unittest.TestCase):
    def test_regularizer_uses_the_unchanged_primary_denominator(self):
        pairs=[dict(stage=3,old=i,model='penalty',source=s,energy=50.*i,response=2.*i+d)
               for i in (1,2) for s,d in [('adam',0.),('loop',2.)]]
        import numpy as np
        x=np.zeros((10,10,2),dtype=float)
        x[0,0]=1
        x[2,0,0]=1
        result=fixed_penalty(pairs,x,3,8.)
        self.assertAlmostEqual(result['penalty_relative'],.5)
        self.assertAlmostEqual(result['penalty_retention'],-25.)
        self.assertAlmostEqual(fixed_penalty(pairs,x,3,2.,1)['penalty_relative'],1.5)
        with self.assertRaises(ValueError):
            fixed_penalty(pairs[1:],x,3,8.)
        with self.assertRaises(ValueError):
            fixed_penalty(pairs+[pairs[0]],x,3,8.)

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

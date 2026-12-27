import math
import unittest

import numpy as np

from experiments.loop_adam import adjacent as adj


def event(g,s,a,stage=10):
    norm=np.linalg.norm
    return dict(g=g,stage=stage,motion=norm(s),radius=norm(a),
                shift=norm(a-s)/norm(a),accepted=not np.array_equal(s,a))


def direct(s,a):
    pairs=[]
    for i,(x,y) in enumerate(zip(s,a,strict=True)):
        pairs.append(dict(g=15601+i,length=np.linalg.norm(x),adam=np.linalg.norm(y),dot=x@y,
                          prev=None if not i else x@s[i-1],
                          prev_adam=None if not i else y@a[i-1]))
    return pairs


class AdjacentTests(unittest.TestCase):
    def test_modified_replay_payload_cannot_be_reused(self):
        row=dict(prev=.05,prev_adam=.1)
        payload=dict(distance=.77,steps=[row])
        receipt=adj.seal(payload)
        adj.check_receipt(receipt)
        for edit in (dict(distance=.76),dict(steps=[dict(row,prev=.045)])):
            with self.assertRaises(ValueError):
                adj.check_receipt(receipt | edit)
        with self.assertRaises(ValueError):
            adj.check_receipt(payload)

    def test_vector_capture_separates_native_and_actual(self):
        import torch
        from experiments.loop_adam.adjacent_replay import measure, snapshot_step
        w=torch.nn.Parameter(torch.tensor([1.,0.]))
        opt=torch.optim.SGD([w],lr=1.)
        def step():
            w.grad=torch.tensor([1.,-1.])
            opt.step()
            with torch.no_grad():
                w.copy_(torch.tensor([2.,1.]))
            return dict(ce=1.)
        initial=w.detach().clone()
        ev,proposal=snapshot_step(opt,lambda:w.detach().clone(),step)
        self.assertEqual(ev['ce'],1.)
        self.assertEqual(proposal.tolist(),[0.,1.])
        self.assertFalse(opt._optimizer_step_post_hooks)
        row,past=measure(15601,initial,proposal,w.detach(),None)
        self.assertEqual(row['dot'],0.)
        self.assertAlmostEqual(row['length'],math.sqrt(2.))
        nxt,_=measure(15602,w.detach(),initial,initial,past)
        self.assertEqual((nxt['prev'],nxt['prev_adam']),(-2.,0.))
        with self.assertRaises(ValueError):
            snapshot_step(opt,lambda:w.detach().clone(),lambda:None)
        self.assertFalse(opt._optimizer_step_post_hooks)

    def test_reference_sign_switch_is_not_actual_reversal(self):
        s=np.array([[1.,0]]*4)
        a=s.copy()
        a[1::2]*=-1
        e=[event(15601+i,x,y) for i,(x,y) in enumerate(zip(s,a))]
        self.assertEqual(adj.flips(e)['switches'],3)
        self.assertEqual(adj.flips(e)['accepted_pairs'],0)
        result=adj.adjacent(e,direct(s,a),4.)
        self.assertEqual((result['negative'],result['adam_negative']),(0,3))
        self.assertAlmostEqual(result['adjacent'],1.5)
        self.assertAlmostEqual(result['far'],1.5)
        self.assertAlmostEqual(result['net'],4.)

    def test_norm_weighted_decomposition(self):
        s=np.array([[1.,0.],[-2.,1.],[0.,-3.]])
        e=[dict(g=15601+i,stage=10,motion=np.linalg.norm(x)) for i,x in enumerate(s)]
        result=adj.adjacent(e,direct(s,s),math.sqrt(5.))
        self.assertEqual(result['negative'],2)
        self.assertAlmostEqual(result['net'],5/15)
        self.assertAlmostEqual(result['adjacent'],-10/15)
        self.assertAlmostEqual(result['far'],0.)

    def test_skip_boundaries_count_only_joint_accepts(self):
        e=[dict(g=i,stage=k,motion=1.,radius=1.,accepted=True,shift=q)
           for i,(k,q) in enumerate([(2,1.),(2,2.),(3,1.),(3,2.)])]
        self.assertEqual(adj.flips(e)['accepted_switches'],2)
        self.assertEqual(adj.flips(e)['pairs'],2)
        with self.assertRaises(ValueError):
            adj.flips(e[:1]+e[2:])
        with self.assertRaises(ValueError):
            adj.cosine(dict(e[0],shift=4.))

    def test_invalid_neighbor_or_receipt_is_rejected(self):
        s=np.array([[1.,0.],[-1.,0.]])
        e=[event(15601+i,x,x) for i,x in enumerate(s)]
        for bad in (dict(dot=-1.),dict(prev=2.),dict(length=2.),dict(g=15603),dict(prev_adam=0.)):
            data=direct(s,s)
            data[1].update(bad)
            with self.assertRaises(ValueError):
                adj.adjacent(e,data,0.)
        with self.assertRaises(ValueError):
            adj.adjacent(e,direct(s,s),2.)

from pathlib import Path
import tempfile
import unittest
import torch

from experiments.loop_adam.proposals import freeze, load, folded, check_native
from experiments.loop_adam.snapshots import _digest


class ProposalsTest(unittest.TestCase):
    def test_two_trainable_factors(self):
        torch.manual_seed(192)
        y=torch.randn(2,2,9)
        z=y+.5
        states=dict(before=y-1,adam=y,loop=z,raw_loop=z,global_free=y,equal_chord=None)
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'s.pt'
            meta=freeze(p,states,[3,3],None)
            pack=load(p,meta,_digest(z),'lora-loop',2,3,3)
            self.assertEqual(len(pack['tensors']),2)
            self.assertEqual(meta['aliases'],dict(adam='adam',loop='loop',raw_loop='loop',global_free='adam'))
            weight=folded(pack,'loop',['q','v'],None)
            a,b=weight['v']['updates'][0]
            self.assertTrue(torch.equal(a,z[1,0].reshape(3,3)))
            self.assertTrue(torch.equal(b,z[1,1].reshape(3,3)))
            native={'active':{},'weights':{k:{'all':{'branches':[dict(a=y[i,0].view(3,3),
                        b=y[i,1].view(3,3))]}} for i,k in enumerate(['q','v'])}}
            check_native(pack,native,{},float((z-y).double().norm()))
            with self.assertRaises(ValueError):
                check_native(pack,native,{},0.)
            with self.assertRaises(ValueError):
                load(p,meta,_digest(y),'lora-loop',2,3,3)
            with self.assertRaises(ValueError):
                load(p,meta,_digest(z),'inflora-loop',2,3,3)
            p.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                load(p,meta,_digest(z),'lora-loop',2,3,3)

    def test_append_only_inf_layer(self):
        torch.manual_seed(2)
        y=torch.randn(2,1,6)
        y[1].zero_()
        a=torch.randn(2,2,3)
        a[1].zero_()
        states=dict(before=y-1,adam=y,loop=y,raw_loop=y,global_free=y,equal_chord=y)
        old={'q':dict(updates=[(torch.randn(1,3),torch.randn(3,1))],subspace=None),
             'v':dict(updates=[],subspace=None)}
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'s.pt'
            meta=freeze(p,states,[2,0],a)
            pack=load(p,meta,_digest(y),'inflora-loop',2,3,2)
            weight=folded(pack,'adam',['q','v'],old)
            self.assertEqual(len(weight['q']['updates']),2)
            self.assertEqual(len(weight['v']['updates']),0)
            self.assertEqual(len(old['q']['updates']),1)
            x,b=weight['q']['updates'][1]
            self.assertTrue(torch.equal(x,a[0]))
            self.assertTrue(torch.equal(b,y[0].view(3,2)))
            native=dict(active=dict(q=(a[0],b),v=(a[1,:0],None)),weights=old)
            check_native(pack,native,old,0.)
            with self.assertRaises(ValueError):
                check_native(pack,native,weight,0.)
            with self.assertRaises(ValueError):
                folded(pack,'adam',['q','v'],None)

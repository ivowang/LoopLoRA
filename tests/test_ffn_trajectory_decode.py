from types import SimpleNamespace
import unittest
import torch
from torch import nn

from experiments.ffn_trajectory import evaluate as e
from experiments.ffn_trajectory.features import Branch


class Down(nn.Module):
    def forward(self,x):
        return x[:,:5]*2,None


class Decoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=Down())) for _ in range(2)]
        self.worker=e.ev.common.Worker([SimpleNamespace(count=0) for _ in self.layers],4)
        self.b=dict(idx=torch.tensor([[5,3,2,0],[4,1,2,5]]),
                    a=torch.randn(2,4,4),v=torch.randn(2,4,5),scale=torch.tensor([.05,.1]),
                    cost=torch.ones(2,4))
        self.net=Branch(self.b,self.b['scale'],self.b['v'])

    def forward(self,n):
        staged=[[],[]]
        for d in range(4):
            for i,layer in enumerate(self.layers):
                self.worker.layouts[i].count+=1
                x=torch.randn(n,7,dtype=torch.bfloat16)
                base=2*x[:,:5]
                y,bias=layer.mlp.down_proj(x)
                self.assertIsNone(bias)
                if d<3:
                    self.assertTrue(torch.equal(base,y))
                    staged[i].append(x[:,self.b['idx'][i]])
                else:
                    expected=self.net.hook([torch.stack(s) for s in staged])(i,d,x,base)
                    self.assertTrue(torch.equal(y,expected))

    def test_native_training_equivalence_prefill_decode_and_reset(self):
        with e.DownHooks(self.layers,self.worker,self.b) as probe:
            for repeat in (2,1):
                for i in range(repeat):
                    self.forward([12,4][i])
                self.assertEqual(probe.check(),repeat)
                self.assertGreater(probe.sample,0)
        self.assertTrue(all(not l.mlp.down_proj._forward_hooks for l in self.layers))

    def test_rejects_missing_loop_partial_and_out_of_order(self):
        x=torch.ones(3,7)
        with self.assertRaises(ValueError):
            with e.DownHooks(self.layers,self.worker,self.b):
                self.layers[0].mlp.down_proj(x)
        with self.assertRaises(ValueError):
            with e.DownHooks(self.layers,self.worker,self.b) as probe:
                self.worker.layouts[0].count=1
                self.layers[0].mlp.down_proj(x)
                probe.check()
        self.assertTrue(all(not l.mlp.down_proj._forward_hooks for l in self.layers))

    def test_zero_is_identity(self):
        self.b['v'].zero_()
        with e.DownHooks(self.layers,self.worker,self.b) as probe:
            self.forward(31)
            self.assertEqual(probe.check(),1)
            self.assertEqual(probe.sample,0.)

    def test_entry_checks_raw_generations_not_only_final_score(self):
        ref={n:n for n in e.COMMON}
        e.replay(ref,ref)
        with self.assertRaises(ValueError):
            e.replay(dict(ref,rows_sha256='wrong'),ref)
        with self.assertRaises(ValueError):
            e.replay(dict(ref,values=[1.]),ref)

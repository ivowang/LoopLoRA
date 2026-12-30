import unittest
from types import SimpleNamespace
import torch
from torch import nn
from experiments.ffn_trajectory.runtime import Batch, Watch, splits, weights
from experiments.ffn_trajectory.core import past


class Runtime(unittest.TestCase):
    def test_gold_alignment(self):
        examples = [SimpleNamespace(ids=[5,7,3,4],target_ids=[3,4]),SimpleNamespace(ids=[3,6,9],target_ids=[9])]
        for packed in (True, False):
            b = Batch(examples,packed,0,'cpu')
            self.assertEqual(b.ids.flatten()[b.valid].tolist(), [5,7,3,3,6])
            self.assertEqual(b.ids.flatten()[b.pos].tolist(), [7,3,6])
            self.assertEqual(b.gold.tolist(),[3,4,9])
            self.assertEqual(b.past.tolist(),past([3,2]).tolist())

    def test_hooks_read_down_input_and_reset(self):
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=nn.Linear(7,9,bias=False))) for _ in range(2)]
        seen = []
        def read(i,d,x,y):
            seen.append((i,d,x.shape))
            if d==3:
                return y+1
        x=torch.ones(5,7)
        ref=layers[0].mlp.down_proj(x)
        with Watch(layers,read,4):
            for d in range(4):
                for l in layers:
                    value=l.mlp.down_proj(x)
        self.assertEqual(len(seen),8)
        self.assertEqual(seen[-1],(1,3,x.shape))
        torch.testing.assert_close(layers[0].mlp.down_proj(x),ref)
        with self.assertRaises(ValueError):
            with Watch(layers,read,4):
                layers[1].mlp.down_proj(x)
        self.assertFalse(layers[1].mlp.down_proj._forward_hooks)

    def test_controls(self):
        with self.assertRaises(ValueError):
            weights("ouro-crg",0)

    def test_restore_folded_weights_for_autograd(self):
        from experiments.ffn_trajectory.runtime import frozen_parameter
        with torch.inference_mode():
            w = torch.randn(7,3)
        p = frozen_parameter(w)
        x = torch.randn(3,requires_grad=True)
        (p@x).sum().backward()
        torch.testing.assert_close(x.grad, w.sum(0))
        self.assertFalse(p.requires_grad)

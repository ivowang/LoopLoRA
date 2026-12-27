from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from looplora.inflora_layer import InfLoRALinear
from looplora.lora import LoRAAdapter
from experiments.loop_adam.optimizer import Layout, capture, positions, segments, moments


def toy(plain):
    layers={}
    for i in range(2):
        if plain:
            part=LoRAAdapter(8,8,SimpleNamespace(kind='static'),device='cpu')
            part.start_task(2)
            part.branches[0].b.data.normal_()
            layers[str(i)]=SimpleNamespace(parts={'all':part})
        else:
            layer=InfLoRALinear(torch.nn.Linear(8,8))
            layer.start_task(torch.randn(2-i,8))
            layer.output_factor.data.normal_()
            layers[str(i)]=layer
    params=[p for layer in layers.values() for p in (
        list(layer.parts['all'].branches[0].parameters()) if plain else [layer.output_factor])]
    return SimpleNamespace(mixed=plain,params=params,layers=layers,backend=SimpleNamespace(step=0))


class CaptureTest(unittest.TestCase):
    def test_true_call_grads(self):
        for plain in (True,False):
            torch.manual_seed(1337)
            e=toy(plain)
            rep=Layout(e)
            x=torch.randn(3,8)
            z=x.clone()
            pairs=[]
            with capture(rep) as split:
                for d in range(1,5):
                    e.backend.step=d
                    for layer in e.layers.values():
                        x=(layer.parts['all'](x,d) if plain else layer(x)).tanh()
                x.square().sum().backward()
            before=rep.values()
            tied=rep.grad()
            self.assertEqual(split.shape,(4,*tied.shape))
            torch.testing.assert_close(split.sum(0),tied)
            for d in range(4):
                params=[p.detach().clone().requires_grad_() for p in e.params]
                pairs.append(params)
                for j,layer in enumerate(e.layers.values()):
                    if plain:
                        a,b=params[2*j:2*j+2]
                        z=F.linear(F.linear(z,a),b).tanh()
                    else:
                        z=(layer.base(z)+F.linear(F.linear(z,layer.input_factor),params[j])).tanh()
            z.square().sum().backward()
            for i,group in enumerate(pairs):
                torch.testing.assert_close(split[i],rep.pack([p.grad for p in group]))
            rep.install(tied)
            torch.testing.assert_close(rep.values(),tied)
            rep.install(before)
            torch.testing.assert_close(rep.values(),before)

    def test_masks(self):
        mask=torch.tensor([[1,0,0],[1,1,1]])
        w=positions(mask,2)
        torch.testing.assert_close(w.square().sum(1),torch.tensor([1/8,1/8]))
        self.assertEqual(segments(17),[5,4,4,4])
        self.assertEqual(segments(15),[4,4,4,3])
        with self.assertRaises(ValueError):
            segments(3)

    def test_moment_is_question_weighted(self):
        model=torch.nn.Sequential(torch.nn.Linear(2,2))
        backend=SimpleNamespace(model=model,step=0)
        layers={f'core.0.{p}_proj':torch.nn.Identity() for p in ['q','v']}
        e=SimpleNamespace(backend=backend,layers=layers)
        x=torch.tensor([[[1.,0.],[0.,99.]],[[0.,1.],[0.,3.]]])
        with moments(e,2,2,'cpu') as collector:
            collector.reset(torch.tensor([[1,0],[1,1]]))
            for j in range(1,5):
                backend.step=j
                for layer in layers.values():
                    layer(x)
            out=collector.result()
        torch.testing.assert_close(out,torch.tensor([[[.5,0.],[0.,2.5]]]))
        self.assertEqual(collector.total,12)

    def test_qv_mismatch(self):
        layers={f'core.0.{p}_proj':torch.nn.Identity() for p in ['q','v']}
        e=SimpleNamespace(backend=SimpleNamespace(step=1),layers=layers)
        x=torch.ones(2,2,2)
        with self.assertRaises(ValueError):
            with moments(e,2,2,'cpu') as c:
                c.reset(torch.ones(2,2))
                for layer in layers.values():
                    layer(x.clone())

import unittest
from types import SimpleNamespace
import torch
from torch import nn

from experiments.ffn_trajectory.train import step, parameters, batches


class PairedUpdate(unittest.TestCase):
    def test_zero_start_with_same_effective_step(self):
        torch.manual_seed(12)
        model = SimpleNamespace(layers=[],pieces=lambda rows:[rows[:1],rows[1:]])
        ffn=nn.Linear(7,7,bias=False).requires_grad_(False)
        model.layers.append(SimpleNamespace(mlp=SimpleNamespace(down_proj=ffn)))
        model.batch=lambda rows:torch.stack([v.input for v in rows])
        def hidden(b,n,h=None):
            x=b if h is None else h
            for _ in range(n):
                x=x+ffn(x)
            return x
        model.hidden=hidden
        model.loss=lambda b,h:h.square().sum()
        rows=[SimpleNamespace(input=torch.randn(2,7),target_ids=[3,9]) for _ in range(4)]
        p=dict(idx=torch.tensor([[1,3,5,6]]),cost=torch.ones(1,4),a=torch.eye(4)[None])
        payload=dict(scale=torch.ones(1),choices={m:p for m in ['final','trajectory']})
        arms,opts=parameters(payload,'cpu',width=7)
        ref=hidden(model.batch(rows),4).square().sum()/8
        stats=step(model,rows,arms,opts)
        for name,arm in arms.items():
            self.assertAlmostEqual(stats[name]['ce'],float(ref),places=4)
            self.assertEqual(opts[name].state[arm.v]['step'].item(),1)
            self.assertTrue(arm.v.requires_grad)
            self.assertTrue((arm.v!=0).all())
            self.assertTrue(ffn.weight.grad is None)
        self.assertTrue(torch.equal(arms['final'].v,arms['trajectory'].v))

    def test_schedule(self):
        plan=SimpleNamespace(ends={1:1,3:2},batches=[[(0,1)],[(1,0),(1,1)],[(1,2)]])
        self.assertEqual(batches(plan,2),[[0,1],[2]])
        plan.batches[2]=[(0,2)]
        with self.assertRaises(ValueError):
            batches(plan,2)

    def test_optimizer_restart_same_update(self):
        from experiments.ffn_trajectory.train import resume
        from pathlib import Path
        from tempfile import TemporaryDirectory
        p=dict(idx=torch.tensor([[1,3,5,6]]),cost=torch.ones(1,4),a=torch.eye(4)[None])
        payload=dict(scale=torch.ones(1),choices={m:p for m in ['final','trajectory']})
        arms,opts=parameters(payload,'cpu',width=7)
        def update(a,o,step):
            for i,name in enumerate(a):
                v=a[name].v
                v.grad = (v.detach()+1)*(i+step)
                o[name].step()
        update(arms,opts,1)
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            torch.save(dict(cfg={'k':4},events=[{'step':1}],elapsed=5.,
                            params={m:a.v.detach() for m,a in arms.items()},
                            opts={m:o.state_dict() for m,o in opts.items()}),d/'resume.pt')
            new, opt=parameters(payload,'cpu',width=7)
            events,seconds=resume(d,{'k':4},new,opt)
            self.assertEqual((len(events),seconds),(1,5.))
            update(arms,opts,2)
            update(new,opt,2)
            for name in arms:
                self.assertTrue(torch.equal(new[name].v,arms[name].v))

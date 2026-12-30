import unittest
from types import SimpleNamespace

import torch
from experiments.ffn_trajectory.features import Branch, projection, gather_past
from experiments.ffn_trajectory.probe import rates, divergence


class Forward(unittest.TestCase):
    def test_holdout_kl_and_budget(self):
        self.assertEqual(len(rates()),6)
        logits = torch.randn(5,12)
        q = logits + torch.randn_like(logits)*.2
        p = logits.softmax(-1)
        want = (p*(p.log()-q.log_softmax(-1))).sum()
        torch.testing.assert_close(divergence(logits.log_softmax(-1),q.log_softmax(-1)),want)
        v = torch.randn(4,4,9)
        v[1].zero_()
        cost = torch.rand(4,4)
        factor = projection(v,cost)
        self.assertEqual(factor[1].item(),1.)
        self.assertAlmostEqual((v[0].square().mean(-1)*cost[0]).sum().sqrt().item(),.1,places=6)

    def test_fourth_hook_has_full_upstream_gradient(self):
        idx=torch.tensor([[1,3,5,6]])
        a=torch.randn(1,4,4)
        y=torch.randn(2,3,7)
        branch = Branch(dict(idx=idx,a=a,cost=torch.ones(1,4)),torch.tensor([.6]),torch.randn(1,4,7))
        z=torch.randn(3,6,4)
        x=torch.randn(2,3,8,requires_grad=True)
        hook = branch.hook([z])
        ans = hook(0,3,x,y)
        raw=torch.cat((z,x.flatten(0,1)[:,idx[0]].unsqueeze(0)))
        expect=y+torch.einsum('dtj,jd,jh->th',raw,a[0],branch.v[0]).reshape_as(y)*.6
        torch.testing.assert_close(ans,expect)
        self.assertIsNotNone(torch.autograd.grad(ans.sum(),x)[0])

    def test_shuffle_restarts_at_padding(self):
        b = SimpleNamespace(valid=torch.tensor([0,1,3,4,5]),
                            past=torch.tensor([[0,0,2,2,3]]*3))
        x = torch.arange(18).reshape(3,6,1)
        actual=gather_past(x,b)[:,b.valid]
        self.assertTrue(torch.equal(actual,x[:,[0,0,3,3,4]]))

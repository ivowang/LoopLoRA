import unittest

import torch
from experiments.loop_correction.intervention import contrast, size_of_contrast, paired


class Intervention(unittest.TestCase):
    def test_same_factors_zero_only_depth_and_check_norm(self):
        torch.manual_seed(9)
        a, b, c = torch.randn(3,5), torch.randn(7,3), torch.randn(1,4,3)
        c -= c.mean(1, keepdim=True)
        state = dict(c=c, keys=["k"], factors={"k":dict(all=dict(branches=[dict(a=a,b=b)]))})
        original = c.clone()
        control = contrast(state)
        self.assertIs(control["factors"],state["factors"])
        self.assertEqual(control["c"].count_nonzero(),0)
        self.assertTrue(torch.equal(state["c"],original))
        d = torch.stack([b @ torch.diag(v) @ a for v in c[0]])
        expected = d.norm()/((b@a).norm()*2)
        self.assertAlmostEqual(size_of_contrast(state)['relative'],float(expected),places=6)
        self.assertEqual(size_of_contrast(control)['relative'],0.)

    def test_paired_repeat(self):
        xs = [dict(id=1,token_ids=[2],finish_reason="stop",prediction="2",generated_tokens=1),
              dict(id=2,token_ids=[4],finish_reason="stop",prediction="4",generated_tokens=1)]
        ys = [dict(xs[0],token_ids=[1],prediction="1"),xs[1]]
        dev = [dict(id=1,prompt="p",target="2"),dict(id=2,prompt="q",target="7")]
        r = paired("FOMC",dev,(xs,.5),(xs,.5),(ys,0.))
        self.assertEqual(r['repeat_changed_tokens'],0)
        self.assertEqual(r['zero_changed_tokens'],1)
        self.assertEqual(r['zero_changed_score'],1)
        self.assertEqual(r['deployed_minus_zero'],50.)
        self.assertEqual(r['repeat_minus_zero'],50.)
        with self.assertRaises(ValueError):
            paired("FOMC",dev,(xs,.5),(xs,.5),(ys[::-1],0.))

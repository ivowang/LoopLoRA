import unittest
from experiments.ffn_trajectory.metrics import interpolate, trials, effects, paired
from experiments.ffn_trajectory import local


class ProbeSummary(unittest.TestCase):
    def test_post_hoc_grid_is_separate(self):
        from experiments.ffn_trajectory.probe import rates
        self.assertTrue(set(local.rates()).isdisjoint(rates()))
        self.assertEqual(tuple(local.rates()),(.00003,.0001,.0003,.0006,-.0003))

    def test_first_crossing_including_zero(self):
        rows=[dict(rho=r,new=g,kl=c) for r,g,c in
              [(-1.,30.,-1.),(.3,.03,.003),(.1,.02,.001),(.2,.08,.004)]]
        self.assertAlmostEqual(interpolate(rows,'kl',.0005,'new'),.01)
        self.assertAlmostEqual(interpolate(rows,'new',.05,'kl'),.0025)
        self.assertIsNone(interpolate(rows,'new',.2,'kl'))

    def test_exclude_small_task(self):
        scores={1:[1,2,0],2:[3],3:[5,8],4:[7,3]}
        entry={1:[2,2,0],2:[1],3:[7,8],4:[4,4]}
        z=effects(scores,entry,4,{2})
        self.assertAlmostEqual(z['new'],1.)
        self.assertAlmostEqual(z['old'],(-1/3-1)/2)
        self.assertAlmostEqual(z['seen'],(-1/3-1+1)/3)
        self.assertIsNone(effects(scores,entry,2,{2}))

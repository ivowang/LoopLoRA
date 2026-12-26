import unittest
from unittest.mock import patch
import numpy as np
import torch
from experiments.lgr import pressure, finite, finite_report
from experiments.lgr.optim import candidate


class TestConstraintAttribution(unittest.TestCase):
    def test_offline_recovery_discards_only_rows_within_every_admissible_step(self):
        # G defines the ellipsoid 4a² + b² <= 1. The first cap binds at a=.25.
        gram=np.diag([4.,1.])
        gain=np.array([2.,0.])
        h=np.array([[1.,0.],[1.,0.]])
        q=np.array([np.zeros((2,2)),np.diag([1.,0.])])
        budgets=np.array([.25,.76])
        x,proof=pressure.certified_subset(gram,gain,h,q,budgets,1.)
        self.assertEqual(proof['omitted'],[1])
        self.assertLess(proof['gap'],1.e-8)
        np.testing.assert_allclose(x,[.25,0.],atol=1.e-8)
        with self.assertRaises(ArithmeticError):
            pressure.certified_subset(gram,gain,h,q,np.array([.25,.74]),1.)
        for fake in ([.12,0.],[.26,0.]):
            with patch('looplora.lgr_solve.solve',return_value=np.array(fake)):
                with self.assertRaises(ArithmeticError):
                    pressure.certified_subset(gram,gain,h,q,budgets,1.)

    def test_rare_retry_is_recorded_without_changing_the_coalition(self):
        from looplora.lgr_solve import solve
        game=dict(gram=np.eye(2),gain=[1.,0.],linear=[[1,0],[1,0]],quad=np.zeros((2,2,2)),
                  limits=[.5,4.],radius=1.,chosen=.5)
        def fail_together(*args):
            if len(args[4])==2:
                raise ArithmeticError('Recomposition solve failed (NumericalError)')
            return solve(*args)
        with patch('looplora.lgr_solve.solve',side_effect=fail_together):
            record=pressure.shapley(game)
        np.testing.assert_allclose(record['shares'],[.5,0.],atol=1.e-8)
        self.assertEqual(record['recoveries'][0]['subset'],3)
        self.assertEqual(record['recoveries'][0]['omitted'],[1])

    def test_influence_uses_total_cost_and_paired_task_shares(self):
        records = [dict(g=i,unrestricted=10.,all=10.-c,shares=[c*s,c*(1-s)])
                   for i,(c,s) in enumerate([(4.,1.),(1.,.5),(2.,.5),(1.,.5)])]
        a=pressure.influence(records,2,1)
        self.assertEqual((a[0]['share0'],a[0]['cost_pct']),(75.,20.))
        self.assertEqual((a[1]['portion'],a[1]['share0']),(50.,50.))
        self.assertEqual(a[2]['portion'],62.5)
        self.assertEqual(a[-1]['share0'],90.)
        self.assertAlmostEqual(a[-1]['cost_pct'],25.)
        with self.assertRaises(ValueError):
            pressure.influence(records,3,1)

    def test_duplicate_constraints_have_equal_share(self):
        # Two copies of the same upper bound. Neither alone is necessary.
        game=dict(gram=np.eye(2).tolist(),gain=[1,0],linear=[[1,0],[1,0]],
                  quad=np.zeros((2,2,2)).tolist(),limits=[.5,.5],radius=1.,chosen=.5)
        result=pressure.shapley(game)
        np.testing.assert_allclose(result['shares'],[.25,.25],atol=1.e-7)
        np.testing.assert_allclose(result['alone'],[0,0],atol=1.e-7)
        self.assertAlmostEqual(result['unrestricted'],1.)

    def test_coalition_and_candidate_use_the_same_physical_update(self):
        torch.manual_seed(851)
        steps=torch.randn(4,20,dtype=torch.float64)*.1
        grad,cost=torch.randn(20),torch.tensor([0.,.06,.03])
        h,probe=torch.randn(3,4,20),torch.randn(3,4,20)
        move,info=candidate(steps,grad,cost,h,probe,.01,False)
        game=finite.game(steps,grad,cost,h,probe,info['gain'])
        finite_report.check_game(game,info)
        for key in ('gain','linear','limits','radius','chosen'):
            bad=dict(game)
            bad[key]=(np.array(game[key])+.2).tolist()
            with self.subTest(key=key),self.assertRaises(ValueError):
                finite_report.check_game(bad,info)
        s=pressure.shapley(game)
        self.assertAlmostEqual(s['all'],info['gain'],places=6)
        self.assertAlmostEqual(s['all'],float(-move@grad),places=5)
        self.assertAlmostEqual(sum(s['shares']),s['unrestricted']-s['all'],places=6)
        self.assertAlmostEqual(min([0.,*s['shares']]),0.,places=6)
        with self.assertRaises(ValueError):
            pressure.shapley(dict(game,chosen=info['gain']+.1))

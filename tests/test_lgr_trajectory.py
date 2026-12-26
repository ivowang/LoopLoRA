import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.lgr import trajectory, trajectory_report as report, train, model, finite_report
from test_lgr_run import Tiny, row


class TestTrajectory(unittest.TestCase):
    def test_stage_uses_logged_scale_with_both_actual_and_full_proposals(self):
        torch.manual_seed(25)
        torch.set_num_threads(1)
        bank=model.Bank(Tiny(),width=10)
        rows=[row(5),row(7)]
        old=[row(i) for i in range(8)]
        refs=model.capture(bank,old)
        a=bank.start(9)
        a.normal_(0.,.01)
        b=a.clone()
        ga,gb=(torch.Generator().manual_seed(1001) for _ in range(2))
        oa,ob=train.SplitAdam(4,a),train.SplitAdam(4,b)
        with patch.object(train,'RETAIN',0):
            for i in range(6):
                checked=i%2==0
                event=train.step('loop',bank,a,oa,rows,old,refs,ga,retain=0,check=checked)
                event.update(g=12801+i,checks=checked)
                d=trajectory.one_step(bank,b,ob,rows,old,refs,gb,event)
                self.assertTrue(torch.equal(a,b))
                self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
                finite_report.check_game(d['game'],event)
                self.assertEqual(d['after'],model.measure(bank,b,old,refs).tolist())
                if checked:
                    self.assertEqual(event['measured'],d['after'])
                else:
                    self.assertEqual(d['after'],d['full'])
        with self.assertRaises(ValueError), patch.object(train,'RETAIN',0):
            trajectory.one_step(bank,b,ob,rows,old,refs,gb,event)

    def test_telescope_includes_two_distinct_edges_and_interleaved_samples(self):
        # A is 0 -> 1 / 4 -> 2 / 6, B is 1 -> 3 / 2 -> 4 / 7.
        start=[0.,1.]
        end=[6.,7.]
        slot=[0,1,0,1]
        pre=[0.,1.,4.,2.]
        post=[1.,3.,2.,4.]
        stats=report.displacement(slot,pre,post,start,end)
        self.assertEqual(stats['selected'],1.5)
        self.assertEqual(stats['gaps'],1.)
        self.assertEqual(stats['head'],0.)
        self.assertEqual(stats['tail'],3.5)
        self.assertEqual(stats['net'],6.)
        self.assertEqual((stats['selected_up'],stats['gap_up']),(1,0))
        self.assertEqual(stats['visits'],2)
        with self.assertRaises(ValueError):
            report.displacement([0,0,0,1],pre,post,start,end)
        with self.assertRaises(ValueError):
            report.displacement(slot,[np.nan]*4,post,start,end)

    def test_in_between_and_both_edges_balance_threshold_crossings(self):
        before=[.0,.03]
        after=[.0,.0]
        stats=report.displacement([0,1,1,0],[.02,.02,0.,.02],[.0,.01,.03,.02],before,after)
        self.assertEqual((stats['selected_up'],stats['selected_down']),(1,2))
        self.assertEqual((stats['gap_up'],stats['gap_down']),(1,0))
        self.assertEqual((stats['edge_up'],stats['edge_down']),(1,2))
        self.assertEqual((stats['above_before'],stats['above_after']),(1,0))

    def test_visit_slots_are_the_ranks_within_each_sorted_task_cache(self):
        order=[[15,3],[101,70]]
        self.assertEqual(trajectory.positions(order,[3,101]),[0,1])
        with self.assertRaises(ValueError):
            trajectory.positions(order,[101,3])

    def test_only_unchecked_updates_can_exceed(self):
        e=dict(before=[.01,.03],full=[.03,.04],after=[.01,.03],scale=0.,checked=True)
        counts=report.transition(e)
        self.assertEqual((counts['full'],counts['after']),(2,0))
        with self.assertRaises(ValueError):
            report.transition(dict(e,checked=False))
        with self.assertRaises(ValueError):
            report.transition(dict(e,scale=1.,after=e['full']))
        with self.assertRaises(ValueError):
            report.transition(dict(e,full=e['before']))
        un=report.transition(dict(e,scale=1.,checked=False,after=e['full']))
        self.assertEqual((un['full'],un['after']),(2,2))

    def test_windows_reject_altered_pre_update_risk_and_wrong_original(self):
        v=dict(g=13201,scale=1.,exact='source',risk=[.001,.09],game={'test':3},
               updates={'loop':dict(observed=[.002,.08])})
        d=dict(g=13201,scale=1.,original='source',before=v['risk'],game=v['game'],full=[.002,.08])
        report.check_window(d,v)
        for key,bad in {'before':[.0001,.09],'original':'other','g':13202}.items():
            with self.assertRaises(ValueError):
                report.check_window(dict(d,**{key:bad}),v)

    def test_excess_size_tracks_the_moving_limit_and_excludes_nonviolations(self):
        stats=report.excess([0.,.009,.3,.4,.5],[.0105,.01,.303,.42,.5])
        self.assertEqual(stats['violations'],3)
        self.assertAlmostEqual(stats['median_excess'],.002999,places=6)
        self.assertAlmostEqual(stats['max_excess'],.019999,places=6)
        self.assertEqual((stats['over_milli'],stats['over_cent']), (2,1))
        ok=report.excess([.08,.0],[.078,.006])
        self.assertEqual(ok['violations'],0)
        self.assertIsNone(ok['median_excess'])
        with self.assertRaises(ValueError):
            report.excess([.02],[.01,.02])

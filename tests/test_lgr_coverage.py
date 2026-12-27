import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments.lgr import coverage as study
from experiments.lgr import coverage_report as report
from experiments.lgr.metrics import digest
from experiments.lgr import model
from test_lgr_run import Tiny, row


class TestTrainingCoverage(unittest.TestCase):
    def test_entry_matched_panels_use_the_same_seven_tasks_for_each_arm(self):
        with TemporaryDirectory() as folder:
            report.render(output=Path(folder))
            with (Path(folder)/'coverage-entry-matched.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),56)
            self.assertNotIn('cryptarithm',{r['task'] for r in rows})
            for method in {r['method'] for r in rows}:
                group=[r for r in rows if r['method']==method]
                self.assertEqual(len({r['task'] for r in group}),7)
                self.assertEqual(sum(int(r['cached_n']) for r in group),172)
                self.assertEqual(sum(int(r['other_n']) for r in group),8079)
            rot={r['method']:r for r in rows if r['task']=='rotate_matrix'}
            self.assertEqual(rot['fork-loop']['cached_high'],'0')
            self.assertEqual(rot['fork-loop']['other_high'],'220')
            self.assertEqual(rot['inflora']['other_high'],'0')

    def test_first_eight_use_the_same_tasks_and_equal_task_weights(self):
        rows=[dict(j=i,method='m',panel='active',n=i,mean1=i/10) for i in range(1,10)]
        self.assertAlmostEqual(report.first_eight(rows,'m','active',36),.45)
        with self.assertRaises(ValueError):
            report.first_eight(rows,'m','active',45)
        with self.assertRaises(ValueError):
            report.first_eight(rows[1:]+[rows[2]],'m','active',38)

    def test_paired_development_distance_conditions_on_both_having_solved_the_question(self):
        x,y=np.zeros((10,10,5)),np.zeros((10,10,5))
        x[1,1]=[1,1,1,1,1]
        y[1,1]=[1,1,1,1,0]
        x[-1,1]=[1,0,1,0,1]
        y[-1,1]=[1,1,0,0,0]
        x[-1,-1]=y[-1,-1]=1
        rx,ry=np.zeros((9,5)),np.zeros((9,5))
        rx[1]=[0,.02,.01,.05,5.]
        ry[1]=[0,0,.02,.04,0]
        counts=report.common_outcomes(x,y,rx,ry)
        self.assertEqual([row['n'] for row in counts],[4,1,1,1,1])
        self.assertEqual([row['group'] for row in counts],
                         ['all','both_retained','lgr_lost','other_lost','both_lost'])
        self.assertAlmostEqual(counts[0]['lgr_r'],.02)
        self.assertAlmostEqual(counts[0]['other_r'],.015)
        self.assertEqual([r['lgr_high'] for r in counts],[2,0,1,0,1])
        self.assertAlmostEqual(counts[2]['lgr_r'],.02)
        self.assertEqual(counts[2]['other_r'],0.)
        with self.assertRaises(ValueError):
            report.common_outcomes(x,y,rx,ry[:,None])
        ry[1,2]=np.nan
        with self.assertRaises(ValueError):
            report.common_outcomes(x,y,rx,ry)
        empty=report.common_outcomes(np.zeros_like(x),y,rx,rx)
        self.assertTrue(all(row['n']==0 and row['other_r'] is None for row in empty))

    def test_cache_layout_uses_own_entry_and_same_item(self):
        before=np.zeros((8,32))
        after=np.full((8,32),.011)
        alternative=before.copy()
        alternative[:4,:]=.02
        r=report.paired_layout(before,after,alternative,after)
        self.assertEqual(r['high8'],256)
        self.assertEqual(r['high12'],128)
        self.assertEqual(r['changed'],128)
        with self.assertRaises(ValueError):
            report.paired_layout(before,after[:,None,:],alternative,after)

    def test_alternate_layout_does_not_broadcast_columns(self):
        arrays=[dict(alternate_end=[.1]*1856,alternate_self=[0.]*1856) for _ in range(9)]
        report.check_columns(arrays)
        arrays[-1]['alternate_end']=[[.1]]*1856
        with self.assertRaises(ValueError):
            report.check_columns(arrays)

    def test_measured_risk_matches_trainer_for_all_positions(self):
        torch.manual_seed(819)
        torch.set_num_threads(1)
        bank=model.Bank(Tiny(),width=10)
        rows=[row(i) for i in range(16)]
        refs=model.capture(bank,rows)
        change=bank.start(1)
        change.normal_(0.,.03)
        bank.install(model.assemble({},bank,change))
        seen=study.measure(bank,rows,refs,entry=True)
        ref_risks=np.array([float(r.square().sum()) for r in model._vectors(bank,rows,refs)])
        np.testing.assert_allclose(ref_risks,seen['risk'],atol=1.e-7,rtol=1.e-5)
        self.assertEqual(seen['risk'],study.measure(bank,rows,refs))
        self.assertEqual(len(seen['exact']),16)

    def test_census_groups_combine_the_new_panel_and_previous_ones_once(self):
        entry=dict(risk=[.02]*32+[.07]*1568+[.16]*256,target=[.5]*1856,
                   sensitivity=[.2]*1856,exact=[0]*1856)
        data=dict(signature='s',before=[entry]*8,other={'a':[[.03]*1568]*8})
        data['seal']=digest(data)
        older=dict(signature='s',before=[dict(train=[.02]*32,dev=[.16]*256)]*8,
                   after={'a':[dict(train=[.01]*32,dev=[.12]*256)]*8})
        groups=report.rows(data,older,list('abcdefgh'),['a'])
        self.assertEqual(len(groups),24)
        self.assertEqual(sum(r['n'] for r in groups),14848)
        np.testing.assert_allclose([r['mean1'] for r in groups[:3]],[.01,.03,.12])
        data['other']['a'][0][0]=.8
        with self.assertRaises(ValueError):
            report.rows(data,older,list('abcdefgh'),['a'])

    def test_bucketed_response_logit_jacobian(self):
        x=torch.tensor([[2.,-3.,-.7,.5,2.7],[5.,4.,-2.,-5.,1.]],dtype=torch.double)
        ids=torch.tensor([[1,0],[1,4]])
        rms=study.sensitivity(x.softmax(-1),ids)
        for j,v in enumerate(x):
            def buckets(z):
                p=z.softmax(-1)
                return 2*torch.cat((p[ids[j]],p[[i for i in range(5) if i not in ids[j]]].sum()[None])).sqrt()
            jac=torch.autograd.functional.jacobian(buckets,v)
            self.assertAlmostEqual(float(rms[j]),float(jac.square().sum()),places=10)
        self.assertGreater(float(rms[0]),0.)
        self.assertLessEqual(float(rms[0]),float(1-x[0].softmax(-1).square().sum()))

    def test_zero_tail_and_certain_logits(self):
        p=torch.tensor([[.7,.3,0.],[1.,0.,0.],[0.,0.,1.]])
        y=study.sensitivity(p,torch.tensor([[0,1]]*3)).tolist()
        np.testing.assert_allclose(y,[.42,0.,0.],atol=1.e-7)

    def test_non_replayed_set_is_exactly_the_training_complement(self):
        unique=study.rest([2,1],6)
        self.assertEqual(unique,[0,3,4,5])
        with self.assertRaises(ValueError):
            study.rest([1,1],6)
        with self.assertRaises(ValueError):
            study.rest([-1],6)

    def test_equal_question_weighting_and_relative_threshold(self):
        entry=dict(risk=[.02,.002],sensitivity=[.05,.01],target=[1.,.5],exact=[1,0])
        metrics=report.summary(entry,[.018,.011])
        self.assertAlmostEqual(metrics['mean0'],.011)
        self.assertAlmostEqual(metrics['mean1'],.0145)
        self.assertAlmostEqual(metrics['sensitivity'],.03)
        self.assertEqual(metrics['higher'],1)
        self.assertEqual(metrics['absolute'],2)
        self.assertEqual(metrics['exact'],.5)
        self.assertEqual(metrics['target'],.75)
        with self.assertRaises(ValueError):
            report.summary(entry,[.3])
        with self.assertRaises(ValueError):
            report.summary(dict(entry,sensitivity=[-.1,.01]),[.3,.2])

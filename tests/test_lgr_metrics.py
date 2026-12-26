import copy
import unittest
from unittest.mock import patch

import numpy as np

from experiments.lgr import metrics as m


def fixture(scope, arm, length=4):
    name = f"{scope}-{arm}" if scope != "control" else arm
    ks = [8,9] if scope=="fork" else ([10] if arm=="mixed" else list(range(1,11)))
    tasks = [f"name{i}" for i in range(10)]
    code = m.digest(dict(mode='fake'))
    cells = [dict(k=k,position=j+1,task=task,ids=f'id{j}',cap=13,prompts='q',hardware='dev',
                  projection_sha256=str(k),model='a',decoder=code,rows_sha256='b',
                  tokens=[2]*length,valid=[1]*length,length=[0]*length,score=0.,**{'pass':[0]*length})
             for k in ks for j,task in enumerate(tasks)]
    return dict(scope=scope,arm=arm,method=name,n=256000,stream_budget=[256000,0,0],
                tasks=tasks,tag='ouro-crg',decoder=dict(mode='fake'),paired_order='h',
                schedule='joint' if arm=='mixed' else 'h',cells=cells)


def set_pass(data,k,j,correct):
    v = next(x for x in data['cells'] if (x['k'],x['position'])==(k,j))
    v['pass'] = correct
    v['score'] = sum(correct)/len(correct)
    v['rows_sha256'] = m.digest(correct)


class TestCRGMetrics(unittest.TestCase):
    def test_aggregate_excludes_the_future_task_and_follows_the_same_old_prompts(self):
        x = np.zeros((10,10,4))
        x[7,0,:2] = x[8,0,1:3] = 1
        x[7,1,0] = 1
        x[8,8,:3] = 1
        x[7,8,:1] = 1
        x[8,9,:] = 1
        panel = m.switch(x)
        self.assertEqual((panel['lost'],panel['won']),(2,1))
        self.assertAlmostEqual(panel['old'],100*2/32)
        self.assertEqual(panel['new'],75)
        self.assertEqual(panel['gain'],50)
        self.assertAlmostEqual(panel['old_delta'],-100/32)
        self.assertAlmostEqual(panel['seen'],100*5/36)

    def test_first_task_has_no_entry_and_final_task_no_measured_forgetting(self):
        x = np.zeros((10,10,4))
        x[0,0,:] = 1
        x[1,1,:2] = x[9,1,1:3] = 1
        x[8,9,:2] = x[9,9,:] = 1
        full = m.stream(x)
        self.assertEqual(full['A'],25)
        self.assertEqual(full['P'],15)
        self.assertAlmostEqual(full['F'],100/9)
        self.assertAlmostEqual(full['gain'],100/9)
        self.assertAlmostEqual(full['A']-full['P'],.9*full['F'])
        self.assertEqual(full['lost'],5)
        self.assertEqual(full['won'],1)

    def test_joint_paired_bootstrap_resamples_within_task(self):
        x = np.array([[0.,1.]*128,[1.,0.]*128])
        self.assertEqual(m.interval(x-x),(0.,0.,0.))
        self.assertEqual(m.interval(np.array([[1.]*256,[-1.]*256])),(0.,0.,0.))
        lo = m.interval(x)
        self.assertEqual(lo[0],50)
        self.assertLess(lo[1],lo[0])
        self.assertLess(lo[0],lo[2])
        self.assertEqual(m.interval(x),lo)

    def test_bootstrap_draws_stay_with_the_original_task(self):
        w=np.zeros((10,12,2))
        w[:,:,0]=2
        w[8,:,:]=[0,2]
        with patch.object(m,'weights',return_value=w):
            self.assertEqual(m.interval(np.array([[0,1]]),start=8),(50,100,100))
            self.assertEqual(m.interval(np.array([[0,1]]),start=0),(50,0,0))
            with self.assertRaises(ValueError):
                m.interval(np.array([[0,1]]),start=10)

    def test_cell_completeness_and_pairing(self):
        ref,arm = fixture('control','inflora'), fixture('fork','loop')
        set_pass(arm,9,9,[0,0,1,1])
        arrays = m.validate([ref,arm],4)
        self.assertTrue(np.isnan(arrays['fork-loop'][6]).all())
        self.assertEqual(arrays['fork-loop'][8,8].mean(),.5)
        for keys in [dict(prompts='other'),dict(cap=2),dict(decoder='other'),dict(score=.5),
                     dict(ids='h'),dict(projection_sha256='other'),dict(task='name5'),
                     dict(hardware='other'),dict(rows_sha256='other'),dict(tokens=[]),
                     dict(tokens=[1,14,3,6]),dict(length=[0,0,1,0]),dict(valid=[1,1,4,1])]:
            changed = copy.deepcopy(arm)
            changed['cells'][0].update(keys)
            with self.subTest(**keys),self.assertRaises(ValueError):
                m.validate([ref,changed],4)
        for other in [arm['cells'][:-1],arm['cells']+[arm['cells'][0]]]:
            with self.assertRaises(ValueError):
                m.validate([ref,dict(arm,cells=other)],4)
        with self.assertRaises(ValueError):
            m.validate([arm,arm],4)

    def test_mixed_and_full_are_separate(self):
        mixed,serial = fixture('control','mixed'),fixture('control','serial')
        a = m.validate([mixed,serial],4)
        self.assertFalse(np.isfinite(a['mixed'][:-1]).any())
        with self.assertRaises(ValueError):
            m.stream(a['mixed'])
        with self.assertRaises(ValueError):
            m.switch(a['mixed'])
        with self.assertRaises(ValueError):
            m.validate([dict(mixed,schedule='h'),serial],4)
        with self.assertRaises(ValueError):
            m.validate([mixed,dict(serial,schedule='joint')],4)
        with self.assertRaises(ValueError):
            m.validate([dict(mixed,paired_order='z'),serial],4)

    def test_two_by_two_contrast_and_signed_forgetting(self):
        a = {f'fork-{arm}': np.zeros((10,10,4)) for arm in ['loop','tied','loop-sep','tied-sep']}
        for x,pts in zip(a.values(),[4,2,3,2]):
            x[8,8,:pts] = 1
        y = m.effects(a,'fork')
        self.assertEqual(y['interaction']['new'][0],25)
        self.assertEqual(y['loop - tied']['new'][0],50)
        self.assertEqual(y['loop - loop-sep']['new'][0],25)
        self.assertEqual(y['interaction']['old'][0],0)

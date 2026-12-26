import unittest

import torch

from experiments.lgr import audit


class TestTrainingAudit(unittest.TestCase):
    def test_repeat_audit_tolerates_timing_only_and_requires_identical_generation(self):
        cell=dict(elapsed=.2,peak=880,model='same',rows_sha256='answers',**{'pass':[1,0]})
        primary=dict(method='inflora',decoder='common',cells=[cell])
        result=audit.repeat_summary(primary,dict(primary,cells=[dict(cell,elapsed=.1,peak=900)]))
        self.assertEqual((result['cells'],result['rows']),(1,2))
        for change in [dict(model='other'),dict(rows_sha256='changed'),{'pass':[0,1]}]:
            with self.assertRaises(ValueError):
                audit.repeat_summary(primary,dict(primary,cells=[dict(cell,**change)]))
        with self.assertRaises(ValueError):
            audit.repeat_summary(primary,dict(primary,decoder='different'))

    def test_trial_cost_counts_nonzero_forwards_only(self):
        r = dict(checks=False, scale=1., risk=[.02, .005])
        self.assertEqual(audit.trials(r), 0)
        with self.assertRaises(ValueError):
            audit.trials(dict(r, scale=.5))
        for multiplier, attempts in [(1., 1), (.5, 2), (.25, 3), (.125, 4), (0., 4)]:
            observed = r["risk"] if multiplier == 0 else [.0200005, .0099]
            x = dict(r, checks=True, measured=observed, scale=multiplier)
            self.assertEqual(audit.trials(x), attempts)
            with self.assertRaises(ValueError):
                audit.trials(dict(x, measured=[.02001, .001]))

    def test_recover_memory_cost_with_repeated_tasks(self):
        sizes = [[[8, 3], [11, 6]], [[10, 1], [3, 1]]]
        self.assertEqual(audit.cost(sizes, [(0, 0), (1, 0), (0, 0)]), [3, 26, 7])
        self.assertEqual(audit.cost(sizes, []), [0, 0, 0])

    def test_blocks_dont_mix_actual_zero_steps_with_solver_fallbacks(self):
        r = dict(stage=2,g=1,ce=2.,tokens=3,rows=1,norm=.1,motion=.1,cos=[[1.]],
                 magnitude=[1.],effective_rank=1.,checks=False,scale=1.,radius=.1,
                 gain=.4,tied_gain=.1,raw_gain=.5,risk=[.02],alpha=[.9,.1],
                 raw_joint=[.1],raw_separate=[.03],joint=[.1],separate=[.04],
                 over=1,solver_fallback=0,conflict=1,slack_min=.00001)
        s = dict(r,g=2,checks=True,scale=0.,motion=0.,ce=.5,tokens=9,measured=[.02])
        block, = audit.blocks([r,s])
        self.assertEqual(block['zero'],1)
        self.assertEqual(block['solver_fallback'],0)
        self.assertEqual(block['gain'],.8)
        self.assertEqual(block['scaled_gain'],.4)
        self.assertEqual(block['trials'],4)
        self.assertAlmostEqual(block['ce'],.875)

    def test_disjoint_after_whitespace_and_unicode_normalization(self):
        train = [dict(prompt='Ａ   b')]
        with self.assertRaises(ValueError):
            audit.prompt_split(train,[dict(prompt='A b')])
        with self.assertRaises(ValueError):
            audit.prompt_split(train,[dict(prompt='B'),dict(prompt=' B')])
        audit.prompt_split(train,[dict(prompt='a b')])

    def test_when_history_exceeded_budget_both_constraints_are_checked(self):
        event = dict(risk=[0., .2], predicted=[.009, .19], over=1,
                     gain=.2, tied_gain=.05, radius=.1, motion=.099,
                     slack_min=.001, conflict=1, solver_fallback=0,
                     separate=[.001, .003], joint=[.002, .004],
                     raw_separate=[.003, .003], raw_joint=[.003, .003],
                     checks=False, scale=1.)
        audit.check_candidate(event, 2)
        for patch in [dict(predicted=[.009,.201]), dict(predicted=[.02,.1]),
                      dict(over=0),dict(gain=.04),dict(raw_joint=[.003]),
                      dict(gain=float('nan')),dict(motion=.12)]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                audit.check_candidate(dict(event, **patch), 2)

    def test_stage_history_cannot_silently_change_a_previous_factor(self):
        a = torch.randn(8,2048)
        b = torch.randn(2048,8)
        def state(*pairs):
            return dict(q=dict(subspace=None, updates=list(pairs)))
        anchor = state((a,b))
        audit.check_growth(anchor,state((a,b)),0)
        audit.check_growth(anchor,state((a.clone(),b.clone()), (a,b)),1)
        for bad in (state((a,b)), state((a*2,b), (a,b)), state((a,b),(a[:7],b))):
            with self.assertRaises(ValueError):
                audit.check_growth(anchor,bad,1)

    def test_verified_generation_cell_has_no_answers_or_raw_ids(self):
        meta = dict(rows_sha256='a',score=.5,projection_sha256='b',hardware='dev',prompts='h',
                    peak=45,elapsed=.25,sha256='x',texts='d')
        src = dict(k=3, position=1, ids='hashed', task='aaa', cap=48, model='m',decoder='e')
        values = [dict(value=0.,valid=1,tokens=3,length=1,cluster=0),
                  dict(value=100.,valid=1,tokens=2,length=0,cluster=1)]
        cell = audit.pack_cell(src,meta,values)
        self.assertEqual(cell['pass'],[0,1])
        self.assertNotIn('prediction',cell)
        self.assertEqual(cell['ids'],'hashed')
        for row in (dict(values[1], value=45.), dict(values[1], cluster=0), dict(values[1],value=0.)):
            with self.assertRaises(ValueError):
                audit.pack_cell(src,meta,[values[0],row])

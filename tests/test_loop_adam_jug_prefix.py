import copy
import unittest
from types import SimpleNamespace

from experiments.loop_adam.jug_prefix import OPEN, FILL, prefixed, summarize


class PrefixTests(unittest.TestCase):
    def test_prepending_one_token_keeps_total_budget(self):
        next_tokens=SimpleNamespace(token_ids=(2,0),finish_reason='stop')
        out,=prefixed([OPEN],[next_tokens],3)
        self.assertEqual(out.token_ids,[OPEN,2,0])
        self.assertEqual(out.finish_reason,'stop')
        for heads,cap in (([1],3),([OPEN],2),([OPEN,FILL],3)):
            with self.assertRaises(ValueError):
                prefixed(heads,[next_tokens],cap)

    def test_distinguish_replay_and_changed_prefix(self):
        orig={'pass':[1,0,0],'valid':[1,0,0]}
        sample=dict(replay={'pass':[0,0,0],'valid':[1,0,0]},
                    intervention={'pass':[0,1,0],'valid':[1,1,1]},
                    first=[OPEN,FILL,FILL],replay_diff=[1,0,0],intervention_diff=[0,1,1])
        a,b,c=summarize(orig,sample)
        self.assertEqual((a['n'],b['n'],c['n']),(3,2,1))
        self.assertEqual((a['replay_lost'],a['won'],a['lost']),(1,1,0))
        self.assertEqual((b['intervention_valid'],b['intervention_correct']),(2,1))
        self.assertEqual((c['replay_changed'],c['intervention_changed']),(1,0))
        self.assertFalse(a['batch_reused'])
        for k,v in [('replay_diff',[0,0,0]),('first',[OPEN,OPEN,OPEN]),
                     ('first',[OPEN,0,FILL]),('intervention_diff',[0,1,0])]:
            with self.assertRaises(ValueError):
                summarize(orig,dict(sample,**{k:v}))
        bad=copy.deepcopy(sample)
        bad['intervention']['valid'][1]=0
        with self.assertRaises(ValueError):
            summarize(orig,bad)
        bad=copy.deepcopy(sample)
        bad['replay']['valid'][1]=1
        bad['replay_diff'][1]=1
        with self.assertRaises(ValueError):
            summarize(orig,bad)

    def test_no_distinct_prompts(self):
        x={'pass':[1,0],'valid':[1,1]}
        data=dict(replay=x,intervention=x,first=[OPEN,OPEN],replay_diff=[0,0],intervention_diff=[0,0])
        self.assertEqual(summarize(x,data)[1]['n'],0)
        self.assertTrue(summarize(x,data)[0]['batch_reused'])
        with self.assertRaises(ValueError):
            summarize(x,dict(data,intervention_diff=[0,1]))

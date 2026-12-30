from copy import deepcopy
import unittest
from experiments.ffn_trajectory import journal as j


class AuditTraining(unittest.TestCase):
    def test_actual_input_ids_after_rebuilding_the_reference(self):
        tag='ouro-crg'
        events=j.batch_rows(tag,2)
        self.assertEqual(len(events),1600)
        self.assertEqual(events[0]['batch'],'ef5fa6b34c1dae0c1afb46b7028c3665da95539f26ad56e0bbba7dd00dac187c')
        self.assertEqual(sum(r['tokens'] for r in events),53904)
        self.assertTrue(all(r['micro']==1 for r in events))

    def test_reproducible_lines_and_detect_misalignment(self):
        ref=dict(batch='x',rows=4,tokens=13,step=1,micro=3)
        val=dict(ce=.9,avg_cost=.001,norm=1.,motion=.1,peak_cost=.01,projected=0.,min_scale=1.,micro=3)
        actual=dict(batch='x',rows=4,tokens=13,step=1,scores={arm:val.copy() for arm in j.ARMS})
        j.event(actual,ref)
        for key,value in [('ce',.79),('motion',0.),('peak_cost',.101),('micro',4),('projected',.4)]:
            bad=deepcopy(actual)
            bad['scores']['trajectory'][key]=value
            with self.assertRaises(ValueError):
                j.event(bad,ref)
        with self.assertRaises(ValueError):
            j.event(actual,dict(ref,batch='x2'))
        with self.assertRaises(ValueError):
            j.event(actual,dict(ref,step=2))
        self.assertEqual(j.journal_hash([{'x':2}]),j.journal_hash([dict(x=2)]))

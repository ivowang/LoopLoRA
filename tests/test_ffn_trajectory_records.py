from copy import deepcopy
import unittest

from experiments.ffn_trajectory import records


class Archive(unittest.TestCase):
    def setUp(self):
        self.task = dict(base=.5, rows=5, tokens=13, input=120, position=1, ids='row-hash',
                         trials=[dict(arm=a,rho=x,ce=.3,kl=.04,response=.001)
                                 for a in records.ARMS for x in records.RATES])

    def test_full_grid_and_pairing(self):
        records.grid(self.task)
        for change in ('dup','invalid','nan'):
            trial = deepcopy(self.task)
            if change=='dup':
                trial['trials'][0] = trial['trials'][1]
            elif change=='invalid':
                trial['tokens'] = 0
            else:
                trial['trials'][2]['response'] = float('nan')
            with self.assertRaises(ValueError):
                records.grid(trial)

    def test_never_change_the_measurement_or_direction_in_supplement(self):
        parent = dict(stage=2,source={'x':0},selection='base',tasks=[self.task,dict(self.task,position=2)])
        child = deepcopy(parent)
        child['parent'] = records.digest(parent)
        for t in child['tasks']:
            t['trials'] = [dict(arm=a,rho=x,ce=.31,kl=.01,response=.0001)
                           for a in records.ARMS for x in records.FINE]
        records.companion(child,parent)
        for key in ('base','ids'):
            bad=deepcopy(child)
            bad['tasks'][0][key]=0
            with self.assertRaises(ValueError):
                records.companion(bad,parent)
        child['selection']='changed'
        with self.assertRaises(ValueError):
            records.companion(child,parent)

    def test_intersection_by_layer(self):
        self.assertEqual(records.overlap([[1,2,4,5],[3,6,4,1]],[[1,5,3,7],[4,2,9,7]]),3/8)
        with self.assertRaises(ValueError):
            records.overlap([[0,1,2,3]],[[3,3,3,3]])

    def test_matched_threshold_denominator(self):
        from experiments.ffn_trajectory.probe_report import compare
        rows=[dict(arm='final',rho=.1,new=.1,kl=.04),
              dict(arm='trajectory',rho=.1,new=.15,kl=.02)]
        bad=[dict(arm='final',rho=.1,new=.01,kl=.001),rows[1]]
        pairs=compare([rows,bad],'final','kl',.01,'new')
        self.assertEqual(len(pairs),1)
        self.assertAlmostEqual(pairs[0][0],.025)
        self.assertAlmostEqual(pairs[0][1],.075)
        self.assertEqual(compare([rows,bad],'final','new',.16,'kl'),[])

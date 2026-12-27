import unittest

from experiments.loop_adam.errors import classify_plan, jug_stats, matrix_stats, serialize_actions, ten_stats


class DiagnosisTests(unittest.TestCase):
    def test_punctuation_only(self):
        moves=['fill B','pour B->C','empty B']
        for value in ['fill B\npour B->C\nempty B','fill B, pour B->C, empty B']:
            self.assertEqual(serialize_actions(value),(1,moves))
        for value in ['fill B;pour B->C;empty B;', 'fill B pour B->C empty B',
                      'fill B "pour B->C" "empty B"']:
            self.assertEqual(serialize_actions(value),(2,moves))
        for bad in ('', 'fILL A', 'fill B fill D', 'fill B more', 'fill Aempty A', 'fill A-B',
                    'fill A->B','pour B->B','[fill A]', 'fill B, unknown, empty B','fill B "empty B'):
            self.assertEqual(serialize_actions(bad),(3,None))

    def test_action_execution(self):
        ref={'metadata':{'puzzle':dict(jug_capacities=[2,3,4],target=1,min_moves=2)}}
        self.assertEqual(classify_plan('["fill B","pour B->A"]',ref,True,True),(0,-1))
        self.assertEqual(classify_plan('fill B\npour B->A',ref,False,False),(1,-1))
        self.assertEqual(classify_plan('fill B',ref,False,False),(1,0))
        self.assertEqual(classify_plan('fill D',ref,False,False),(3,-2))
        with self.assertRaises(ValueError):
            classify_plan('fill B',ref,True,False)

    def test_format_denominators(self):
        x={'pass':[1,0,0,0,0,0], 'valid':[1,1,0,0,0,0], 'length':[0]*6}
        flags=[[0,-1],[0,1],[1,-1],[1,0],[2,-1],[3,-2]]
        stats=jug_stats(x,flags)
        self.assertEqual([stats[k] for k in ('valid','original','readable','narrow_correct',
                           'extended_correct','too_short','wrong_moves','unparsed')],[2,1,5,2,3,1,1,1])
        with self.assertRaises(ValueError):
            jug_stats(x,flags[:-1])
        with self.assertRaises(ValueError):
            jug_stats(x,[[1,-1]]+flags[1:])

    def test_bin_and_copy(self):
        x={'pass':[1,0,0,1],'valid':[1,1,0,1],'length':[0]*4}
        s=ten_stats(x,[1,1,0,0],[1,0,0,0])
        self.assertEqual([s[k] for k in ('correct','ten','wrong_ten','other_errors')],[2,2,1,1])
        r=matrix_stats(dict(x,identity_target=[0,0,1,1],identity_output=[0,1,0,1]))
        self.assertEqual([r[k] for k in ('copy_target','copy_solved','changed_solved','wrong_copy')],[2,1,1,1])
        with self.assertRaises(ValueError):
            matrix_stats(dict(x,identity_target=[0,0,1,1],identity_output=[1,1,0,1]))

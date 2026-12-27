import unittest
from experiments.loop_adam.reference import compare_steps


class OldRecordsTest(unittest.TestCase):
    def test_numerical_and_protocol_changes_are_distinct(self):
        step=dict(g=1,batch='same',rows=16,tokens=49,micro=1,ce=.5,norm=1.)
        row=compare_steps([step],[dict(step,norm=.7)])
        self.assertEqual(row['same_ce'],1)
        self.assertEqual(row['same_norm'],0)
        self.assertEqual(row['first_norm_diff'],1)
        self.assertIsNone(row['first_ce_diff'])
        for k in ('batch','micro','rows','tokens','g'):
            with self.assertRaises(ValueError):
                compare_steps([step],[dict(step,**{k:5})])
        with self.assertRaises(ValueError):
            compare_steps([step],[])

from types import SimpleNamespace
import unittest

from experiments.ffn_trajectory import positions as pos
from experiments.long_training_retention.catalog import digest


class Positions(unittest.TestCase):
    def test_prompt_start_including_repeated_examples(self):
        row = SimpleNamespace(ids=[0, 1, 2, 3], target_ids=[2, 3])
        panel = dict(ids=digest([4, 5]), rows=2, input=6, tokens=4)
        self.assertEqual(pos.check_inputs(panel, [4, 5], [row, row], 0), 2)
        with self.assertRaises(ValueError):
            pos.check_inputs(panel, [5, 4], [row, row], 0)
        with self.assertRaises(ValueError):
            pos.check_inputs(panel, [4, 5], [row, row], 1)
        with self.assertRaises(ValueError):
            pos.check_inputs(dict(panel, tokens=2), [4, 5], [row, row], 0)

    def test_paired_by_task_ignores_new_and_other_rates(self):
        def case(full, rest):
            return dict(trials=[dict(arm=arm, rho=rate, kl=value)
                                for rate in (.001, .0003)
                                for arm, value in [('TT', full), ('TT_rest', rest)]])
        groups = [dict(stage=2, tasks=[case(5, 4), case(3, 5)]),
                  dict(stage=3, tasks=[case(1, 4), case(2, 1), case(9, 3)])]
        self.assertEqual(pos.counts(groups, .001, 'TT'), (2, 3))
        with self.assertRaises(ValueError):
            pos.counts(groups, .001, 'MM')

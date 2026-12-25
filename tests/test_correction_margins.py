import unittest

import torch

from experiments.loop_correction.margins import read_positions, summarize


class Margins(unittest.TestCase):
    def test_same_position_and_changed_competitor(self):
        # Two selected positions on the first answer, one on the second, none on the third.
        ref = torch.tensor([[5, 4, 0], [0, 2, 4], [8, 5, 2], [0, 7, 7]], dtype=torch.float)
        gold = torch.tensor([0, 2, 0, 2])
        current = torch.tensor([[5, 3, 8], [0, 2, 3], [9, 5, 2], [0, 3, 4]], dtype=torch.float)
        selected = read_positions(ref, gold, [2, 1, 1], eos=2)
        observed = read_positions(current, gold, [2, 1, 1], eos=2, original=selected)
        row = summarize(selected, observed)
        self.assertEqual((row['covered'], row['selected'], row['eos']), (2, 3, 1))
        self.assertEqual(row['lost'], 1)
        self.assertEqual(row['changed_competitor'], 1)
        self.assertEqual(row['reference'], 2.25)
        self.assertEqual(row['fixed_delta'], .5)
        self.assertEqual(row['actual_delta'], -.75)
        self.assertEqual(row['answers_down'], 1)
        self.assertEqual(summarize(selected, selected)['actual_delta'], 0.)
        with self.assertRaises(ValueError):
            read_positions(current, gold.flip(0), [2, 1, 1], 2, selected)

    def test_no_covered_answer(self):
        r = read_positions(torch.ones((3, 3)), torch.tensor([2, 2, 1]), [1, 2], 2)
        self.assertEqual(summarize(r, r)['selected'], 0)
        self.assertIsNone(summarize(r, r)['actual_delta'])

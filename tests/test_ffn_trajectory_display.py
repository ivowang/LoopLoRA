import unittest

from experiments.ffn_trajectory import display


class Table(unittest.TestCase):
    def test_pair_time_billed_only_once(self):
        rows=[dict(stage=k,arm=m,steps=100,targets=400,examples=300,pair_seconds=10.)
              for k in (2,3) for m in ('final','trajectory')]
        self.assertEqual(display.totals(rows),(200,600,800,20.))
        with self.assertRaises(ValueError):
            display.totals(rows[:-1])

    def test_draw_range_includes_zero_and_no_cropped_extremes(self):
        for xs in ([0.,0.],[-20.,2.],[30.,89.],[-2.,-.5]):
            lo,hi=display.limits(xs)
            self.assertTrue(lo<min(0,*xs)<=max(0,*xs)<hi)

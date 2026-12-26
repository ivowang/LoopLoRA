import copy
import unittest

from experiments.lgr import finite_report as report


def event():
    row = dict(g=13001, cut=200,slot=0,ce=.4,risk=[.02]*4+[.005]*4,scale=1.,checked=False)
    row['updates'] = {}
    for name in report.MODES:
        u = dict(gain=.1,linear=[-.005]*4+[0.]*4,square=[.004]*8,solver_fallback=0,
                 actual=.08,dev_decrease=[.01]*8+[.02]*4,motion=.1,
                 exact_linear=[-.006]*4+[0.]*4,exact_square=[.005]*8,
                 observed=[.019]*4+[.01]*4)
        if name in ('loop','tied'):
            u.update(joint=[.004]*8,separate=[.008]*8,remainder=[.001]*8)
        row['updates'][name] = u
    return row


class TestOfflineStepStudy(unittest.TestCase):
    def test_slack_only_relative_to_start_if_already_over(self):
        r = event()
        q = r['updates']['loop']
        q['observed'][2] = .021
        q['exact_square'][2] = .007
        result = report.decode(r,'loop')
        self.assertEqual(result['violating'],1)
        self.assertEqual(result['pred_violating'],0)
        self.assertEqual(result['old_dev'],.01)
        self.assertEqual(result['new_dev'],.02)
        self.assertAlmostEqual(result['joint'],.004)
        self.assertEqual(result['above'],4)

    def test_missing_or_inconsistent_records_are_never_averaged(self):
        r = event()
        for key in ('exact_linear','observed','dev_decrease','joint'):
            bad = copy.deepcopy(r)
            bad['updates']['loop'][key].pop()
            with self.assertRaises(ValueError):
                report.decode(bad,'loop')
        r['updates']['loop']['observed'][0]+=.001
        with self.assertRaises(ValueError):
            report.decode(r,'loop')
        with self.assertRaises(ValueError):
            report.check_windows([],[],'abc')

    def test_sums_in_numerator_and_denominator(self):
        r = event()
        a = report.decode(r,'loop')
        r['updates']['loop']['separate'] = [.024]*8
        b = report.decode(r,'loop')
        combined = report.summary([a,b])
        self.assertEqual(combined['n'],2)
        self.assertAlmostEqual(combined['joint_ratio'],.25)
        self.assertEqual(combined['violating_steps'],0)

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from experiments.loop_correction.tracking import series


class Tracking(unittest.TestCase):
    def test_uncommitted_prefix_and_boundary_between_polls(self):
        with TemporaryDirectory() as x:
            p = Path(x)
            first = [dict(g=i, ce=1., norm=1., tokens=10, micro=1) for i in (1, 2)]
            self.assertEqual(series(p, first), {})
            (p / "stage-1.json").write_text(json.dumps(dict(
                g=2, stage=1, tokens=20, examples=4, rho=.1, audit=0., conflicts=0, calibration=[])))
            (p / "tip.json").write_text('{"g":2}')
            old = series(p, first)
            self.assertIn('train/ce', old['step-2'])
            self.assertIn('boundary/tokens', old['step-2'])
            (p / "events.jsonl").write_text(json.dumps(dict(first[0], g=3, stage=2))+'\n')
            (p / "tip.json").write_text('{"g":3}')
            new = series(p, first)
            self.assertEqual(new['step-2'], old['step-2'])
            self.assertEqual(new['step-3']['train/stage'], 2)

    def test_prefix_then_committed(self):
        with TemporaryDirectory() as x:
            p = Path(x)
            first = dict(g=1, ce=3., norm=2., tokens=3, micro=1, batch="private")
            (p / "stage-1.json").write_text(json.dumps(dict(
                g=1, stage=1, tokens=3, examples=2, rho=.1, audit=0., conflicts=0, calibration=[])))
            (p / "events.jsonl").write_text(json.dumps(dict(first, g=2, stage=2))+'\n{')
            rows = series(p, [first])
            self.assertEqual(set(rows), {'step-1'})
            self.assertEqual(rows['step-1']['train/stage'], 1)
            self.assertNotIn('train/batch', rows['step-1'])
            (p / "tip.json").write_text('{"g":2}')
            rows = series(p, [first])
            self.assertEqual(rows['step-2']['train/stage'], 2)
            for row in rows.values():
                self.assertTrue(all(type(n) in (int, float) for n in row.values()))

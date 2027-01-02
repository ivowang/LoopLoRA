import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from .frontier_math import SHAPE, ALL, U
from . import frontier_report as fr


class SummaryTests(unittest.TestCase):
    def test_zero_gains_overlap_and_frontier_dominance(self):
        x = np.zeros(SHAPE, dtype=int)
        x[:, :, 0:128, 0] = x[:, :, 0:128, 15] = 1
        x[:, :, 128:, ALL.index("1100")] = 1
        x[:, :, 0:160, ALL.index("0001")] = 1
        x[:, :, 0:128, U[2]] = 1
        x[:, :, 0:128, U[4]] = 1
        a, b, c = fr.tables(x)
        self.assertEqual((len(a), len(b), len(c)), (69, 48, 3))
        for r in b:
            if r["mask"] == "1100":
                for key in ("old", "new"):
                    self.assertEqual(r[key + "_gain"], 128)
                    self.assertEqual(r[key + "_loss"], 128)
                    self.assertEqual(r[key + "_difference"], 0.0)
                self.assertEqual(r["gap"], 0.0)
            if r["mask"] == "0001":
                self.assertEqual(r["gap"], 12.5)
        for r in c:
            self.assertEqual(r["top_positions"], "0001")
            self.assertEqual(r["top_equal_gap"], 12.5)

    def test_round_trip_and_reject_tamper(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            x = np.random.default_rng(2).integers(2, size=SHAPE)
            fr.write_tables(d, x, False)
            fr.write_tables(d, x, True)
            with (d / "frontier-masks.csv").open("a") as h:
                h.write("junk")
            with self.assertRaises(ValueError):
                fr.write_tables(d, x, True)

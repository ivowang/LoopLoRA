"""Analytic sanity checks independent of the observed trajectory."""

import unittest
import numpy as np

from . import frontier_math as fm


class MathTests(unittest.TestCase):
    def test_line_through_two_anchors(self):
        a = np.array([[100, 0], [0, 60]])
        for p, g in (([50, 30], 0), ([50, 46], 10), ([40, 20], -10)):
            margin, w, x, y, z = fm.certificate(p, a)
            self.assertAlmostEqual(w, 0.375)
            self.assertAlmostEqual(margin, g)
            self.assertAlmostEqual(max(np.array(p) - (z * a[x] + (1 - z) * a[y])), g)
        # This point wins over any deterministic anchor on at least one axis.
        # A randomized reference simultaneously improves both axes.
        self.assertTrue(np.all((np.array([40, 20]) > a).any(1)))
        self.assertAlmostEqual(fm.gap([40, 20], a)[0], -10)

    def test_boundaries_ties_and_equal_weights(self):
        self.assertAlmostEqual(fm.gap([90, 56], [[80, 60], [80, 60]])[1], 1)
        self.assertAlmostEqual(fm.gap([80, 90], [[90, 60], [90, 65]])[1], 0)
        self.assertEqual(fm.gap([60, 60], [[60, 60]])[0], 0)
        with self.assertRaises(ValueError):
            fm.gap([1, 5], [[1, np.nan]])

    def test_upper_and_lower_compare_all_pairs(self):
        d = np.array([[44, 31], [22, 50], [72, 18]])
        for j in [0, 1, 2, None]:
            p = d[1] if j is None else d[j]
            g, low, high = fm.bounds(p, d, 7.0, j)
            self.assertLessEqual(low, g)
            self.assertGreaterEqual(high, g)
            if j is not None:
                self.assertLessEqual(high, 0.0)
            else:
                self.assertAlmostEqual(high - g, 7.0)
            self.assertLessEqual(g - low, 7.0 + 1.0e-9)

    def test_anonymous_recovery_preserves_cross_budget_alignment(self):
        raw = np.random.default_rng(7).integers(2, size=(2, 3, 256, 23))
        raw[:, :, 128:] = raw[:, :, :128]
        rows = fm.encode(raw)
        self.assertEqual(fm.encode(fm.decode(rows)), rows)
        with self.assertRaises(ValueError):
            fm.decode(rows[1:])
        with self.assertRaises(ValueError):
            fm.decode(rows + [rows[0]])
        with self.assertRaises(ValueError):
            fm.encode(raw[:, :, :, 1:])

    def test_bootstrap_preserves_pairing(self):
        raw = np.random.default_rng(7).integers(2, size=(2, 3, 256, 1))
        raw = np.tile(raw, (1, 1, 1, 23))
        self.assertEqual(fm.width(raw), 0.0)
        raw[0, 1, :16, 8] = 1 - raw[0, 1, :16, 8]
        self.assertGreater(fm.width(raw), 0.0)
        self.assertLess(fm.width(raw), 5.0)

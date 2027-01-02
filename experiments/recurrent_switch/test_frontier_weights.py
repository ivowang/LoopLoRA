"""Check interpolation before rounding, alignment, and transition validation."""

from types import SimpleNamespace
import unittest

import torch

from . import frontier_weights as f


def branch(x, y):
    a, b = torch.zeros(8, 2), torch.zeros(1, 8)
    a[0, 0], b[0, 0] = x, y
    return {"all": {"branches": [{"a": a, "b": b}]}}


class WeightTests(unittest.TestCase):
    def test_merge_products_not_factors_or_rounded_weights(self):
        w = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16)
        start = f.product(w, branch(1, 0.0034))
        end = f.product(w, branch(-2, -0.0041))
        self.assertEqual(float(f.interpolate(w, start, end, 0)[0, 0]), 1.0)
        self.assertEqual(float(f.interpolate(w, start, end, 8)[0, 0]), 1.0078125)
        # Averaging the two rounded endpoints would tie and round down here.
        self.assertEqual(float(f.interpolate(w, start, end, 4)[0, 0]), 1.0078125)
        with self.assertRaises(ValueError):
            f.interpolate(w, start, end, 9)
        malformed = branch(-2, -0.0041)
        malformed["all"]["branches"] *= 2
        with self.assertRaises(ValueError):
            f.product(w, malformed)

    def test_all_projections_pooled_before_division(self):
        a = torch.tensor([[0.0, 0.0, 0.0]])
        b = torch.tensor([[3.0, 4.0, 0.0]])
        mid = torch.tensor([[1.5, 2.0, 1.0]])
        d = f.effect(*f.moments(a, b, mid))
        self.assertAlmostEqual(d["projected"], 0.5)
        self.assertAlmostEqual(d["off_axis"], 1 / 5)
        self.assertAlmostEqual(d["relative_norm"], (7.25 / 25) ** 0.5)
        with self.assertRaises(ValueError):
            f.effect(0, 0, 0)

    def test_same_pair_all_outputs_not_scores_or_row_hash(self):
        def stage(i):
            return dict(
                k=i,
                model=str(i),
                step=200 if i == 2 else 300,
                factors=[i],
                training_record="tr",
                projection=str(i),
                rows_sha256=str(i),
            )

        a = [stage(2), stage(3)]
        b = [dict(s, rows_sha256="different") for s in a]

        def panel(q, n=16000):
            return SimpleNamespace(
                spec={"checkpoints": q, "device_uuid": "x", "budget": n}
            )

        f.same_pair(panel(a), panel(b))
        with self.assertRaises(ValueError):
            f.same_pair(panel(a), panel(b, 128000))
        with self.assertRaises(ValueError):
            f.same_pair(panel(a), panel(a[::-1]))
        b[0]["model"] = "wrong"
        with self.assertRaises(ValueError):
            f.same_pair(panel(a), panel(b))

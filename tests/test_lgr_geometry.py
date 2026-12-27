import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.lgr import geometry as geo


class TestLoopGeometry(unittest.TestCase):
    def test_known_extreme_and_degenerate_cases(self):
        # In an orthonormal frame the gain normal (1,1,0,0) makes a 45° angle
        # with Adam.  The optimum for a penalty on the first axis is e2.
        gain = np.array(
            [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]]
        )
        section = geo.Section(np.tile(np.eye(4), (3, 1, 1)), gain)
        np.testing.assert_allclose(section.angle[:2], [90.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(section.optimum[0], np.sqrt(2))
        result = section.solve(np.tile(np.diag(geo.ADAM), (3, 1, 1)))
        np.testing.assert_allclose(result[0], [0.0, 1.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(result[1:], [geo.ADAM, geo.ADAM])

    def test_selection_does_not_see_held_out_or_future_probes(self):
        rng = np.random.default_rng(101)
        vectors = rng.normal(size=(35, 8, 4))
        costs = vectors[..., None] * vectors[..., None, :]
        section = geo.Section(np.tile(np.eye(4), (35, 1, 1)), rng.normal(size=(35, 4)))
        changed = costs.copy()
        changed[1:, 3] *= 100
        _, loo, prior = geo.directions(section, costs)
        _, other, past = geo.directions(section, changed)
        np.testing.assert_allclose(loo[:, 3], other[:, 3])
        np.testing.assert_allclose(prior[:2], past[:2])
        np.testing.assert_allclose(prior[0], geo.ADAM)
        changed = costs.copy()
        changed[0] *= 100
        np.testing.assert_allclose(geo.directions(section, changed)[2][33:], prior[33:])

    def test_archived_trajectory(self):
        with TemporaryDirectory() as tmp:
            stats = geo.run(output=Path(tmp))
            self.assertEqual(stats["n"], 1599)
            self.assertEqual(stats["excl"], [14326])
            self.assertAlmostEqual(stats["median_angle_deg"], 20.735719, places=5)
            self.assertAlmostEqual(stats["median_room_pct"], 1.659843, places=5)
            with (Path(tmp) / "geometry-response.csv").open() as f:
                totals = [r for r in csv.DictReader(f) if r["period"] == "all"]
            self.assertEqual([int(r["n_steps"]) for r in totals], [1599, 1599, 1598])
            np.testing.assert_allclose(
                [float(r["pooled_pct"]) for r in totals],
                [-28.24903, -2.53625, -7.547],
                atol=0.0005,
            )

import unittest
import numpy as np
from .frontier_plot import efficient, positions


class DrawingTests(unittest.TestCase):
    def test_skip_dominated_and_mixed_points(self):
        pts = np.array(
            [[2, 8], [2, 9], [3, 7], [3, 8], [7, 5], [5, 6], [9, 0], [3, 9], [1, 7]]
        )
        np.testing.assert_array_equal(
            efficient(pts), np.array([[3, 9], [7, 5], [9, 0]])
        )

    def test_tied_and_single(self):
        np.testing.assert_array_equal(efficient([[4, 4], [4, 4], [2, 1]]), [[4, 4]])
        np.testing.assert_array_equal(
            efficient([[0, 1], [0.5, 0.5], [1, 0]]), [[0, 1], [1, 0]]
        )
        self.assertEqual(len(positions), 14)
        self.assertEqual(positions[:4], ["1000", "0100", "0010", "0001"])

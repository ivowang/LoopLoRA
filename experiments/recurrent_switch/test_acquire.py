"""Acquisition is the stage before the chosen task and the stage when it finishes."""

import unittest
import os
from pathlib import Path
from unittest.mock import patch

from . import BUDGETS, TASKS
from . import acquire


class Acquisition(unittest.TestCase):
    def test_own_stage(self):
        for n in BUDGETS:
            for name, pos in zip(TASKS, (2, 3, 6, 8), strict=True):
                stages = acquire.boundary(name, n)
                self.assertEqual(
                    stages, ((pos - 1, n * (pos - 1) // 160), (pos, n * pos // 160))
                )
                self.assertNotEqual(stages[0][0], TASKS[name][1])
        self.assertEqual(acquire.FOUR, ("0000", "1111", "1100", "0011"))
        for k, n in (("x", 16000), ("binary_matrix", 64000)):
            with self.assertRaises(ValueError):
                acquire.boundary(k, n)

    def test_private_root(self):
        with patch.dict(os.environ, OS_ROOT="/private-root"):
            with self.assertRaises(RuntimeError):
                with acquire.private():
                    self.assertEqual(
                        Path(os.environ["OS_ROOT"]), Path("/private-root/acquisition")
                    )
                    raise RuntimeError()
            self.assertEqual(os.environ["OS_ROOT"], "/private-root")

    def test_reject_wrong_source(self):
        arm = dict(
            tag="ouro-crg",
            method="sequential_lora",
            seed=101,
            rank=8,
            budget=16000,
            order="serial",
            optimizer="continuous_adamw",
            outputs={str(100 * j): [16000, j] for j in range(1, 11)},
        )
        self.assertEqual(acquire.check_trajectory(arm, 16000), None)
        for bad in (
            dict(arm, seed=102),
            dict(arm, rank=32),
            dict(arm, outputs={}),
            dict(arm, budget=256000),
        ):
            with self.assertRaises(ValueError):
                acquire.check_trajectory(bad, 16000)


if __name__ == "__main__":
    unittest.main()

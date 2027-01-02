from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from . import (
    frontier as f,
    test_free_run,
    free_run,
    free_results,
    local_controls as ctrl,
)


class FrontierTests(unittest.TestCase):
    def test_sparse_budget(self):
        self.assertEqual(len(list(f.extras("binary_alternation"))), 7)
        self.assertEqual(set(f.extras("binary_matrix")), set(f.ALL) - set(ctrl.FOUR))
        self.assertEqual(len(f.ALL), 23)
        self.assertEqual(f.route("u4"), ("1010", 4))
        self.assertEqual(f.route("1010"), ("1010", None))
        for bad in ("u0", "u8", "0000", "1100", "010"):
            with self.assertRaises(ValueError):
                f.route(bad)

    def setUp(self):
        sample = test_free_run.RunTests()
        sample.setUp()
        self.addCleanup(sample.doCleanups)
        self.panel = sample.panel
        self.packet = deepcopy(sample.packet)
        self.panel.spec["device_uuid"] = "test"
        self.packet["stats"].update(uuid="test", device=ctrl.DEVICE)
        self.d = TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.loc = Path(self.d.name) / "u1"
        self.meta = [dict(t=i, projection=str(i)) for i in range(9)]

    def test_not_routing_across_distinct_updates(self):
        u = f.supplement(self.panel, "u1", self.meta)
        m = f.supplement(self.panel, "1010", self.meta)
        self.assertNotEqual(u.spec, m.spec)
        self.assertEqual(u.spec["frontier"]["projection"], "1")
        self.assertEqual(m.spec["frontier"]["policy"], "1010")
        self.assertEqual(u.spec["frontier"]["arms"], ["1", "1"])
        self.assertNotEqual(m.spec["frontier"]["arms"], u.spec["frontier"]["arms"])
        self.assertNotIn("frontier", self.panel.spec)
        f.record(self.loc, u, "1010", lambda: deepcopy(self.packet))
        free_run.verify(self.loc, u, "1010")
        with self.assertRaises(ValueError):
            free_results.load_mask(self.loc, "1010", m.spec)
        # A sealed run must never be regenerated.
        f.record(self.loc, u, "1010", lambda: self.fail())
        self.packet["stats"].update(uuid="elsewhere")
        with self.assertRaisesRegex(ValueError, "device"):
            f.record(self.loc.parent / "bad", u, "1010", lambda: self.packet)
        self.assertFalse((self.loc.parent / "bad/mask-1010.json.gz").exists())
        with self.assertRaises(FileNotFoundError):
            f.record(self.loc.parent / "absent", u, "1010", None)

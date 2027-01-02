"""A local control may differ from the other device, never from its own replay."""

from copy import deepcopy
import unittest

from experiments.ouro_crg_full_sft.common import digest, read
from . import free_results, free_run, test_free_run, local_run, local_controls


class LocalTests(unittest.TestCase):
    def test_all_interior_panels_require_the_original_observation_first(self):
        for phase in ("later", "acquisition"):
            jobs = list(local_run.plan(phase, None, None, False, False))
            self.assertEqual(jobs[0], ("later", "isomorphic_strings", 16000, True))
            self.assertEqual(len(jobs), 13)
            self.assertEqual(len({item[:3] for item in jobs[1:]}), 12)
            jobs = list(local_run.plan(phase, "binary_matrix", 16000, False, False))
            self.assertEqual(
                jobs,
                [
                    ("later", "isomorphic_strings", 16000, True),
                    (phase, "binary_matrix", 16000, False),
                ],
            )
        self.assertEqual(
            len(
                list(local_run.plan("later", "isomorphic_strings", 16000, False, True))
            ),
            1,
        )
        self.assertEqual(
            len(list(local_run.plan("acquisition", None, None, True, False))), 12
        )

    def test_wrong_card_never_seals_fresh_packet(self):
        with self.assertRaisesRegex(ValueError, "device"):
            local_run.controls(
                self.root, self.panel, self.factory, active_device="not-here"
            )
        self.assertFalse((self.root / "native" / "mask-0000.json.gz").exists())

    def setUp(self):
        original = test_free_run.RunTests()
        original.setUp()
        self.addCleanup(original.doCleanups)
        self.root = original.folder()
        self.panel = original.panel
        self.panel.spec.update(
            phase="later",
            protocol=local_controls.PROTOCOL,
            masks=list(local_controls.MASKS),
        )
        for i, stage in enumerate(self.panel.spec["checkpoints"]):
            stage.update(k=i + 2, projection=str(i))
        self.packet = original.packet
        self.packet["stats"].update(uuid="here", device="NVIDIA A800-SXM4-40GB")
        self.other = deepcopy(self.packet)
        self.other["sequences"][0][0][0] = 3
        self.factory = lambda m, kind: deepcopy(self.other)

    def test_no_cross_device_substitution(self):
        before = deepcopy(self.panel.spec)
        second = deepcopy(self.other)
        second["sequences"][0][1][0] = 3

        def packet(m, kind=None):
            return self.other if m == "0000" else second

        pair = local_run.controls(self.root, self.panel, packet)
        self.assertEqual(self.panel.spec, before)
        self.assertEqual(pair.spec["historical_checkpoints"], before["checkpoints"])
        self.assertNotEqual(before["checkpoints"], pair.spec["checkpoints"])
        self.assertEqual(local_controls.historical(pair.spec), before["checkpoints"])
        self.assertNotEqual(pair.refs["0000"], pair.refs["1111"])
        for i, m in enumerate(free_run.ENDPOINTS):
            self.assertEqual(
                pair.spec["checkpoints"][i]["rows_sha256"],
                digest(pair.refs[m]["primary"]),
            )
            free_run.process(self.root, pair, m, packet)
        same = local_run.controls(self.root, self.panel, None)
        self.assertEqual(same.spec, pair.spec)
        audit = local_controls.audit(self.root, same.spec)
        self.assertEqual(audit["0000"]["changes"], 1)
        self.assertEqual(audit["1111"]["changes"], 2)
        self.assertEqual(audit["same"], 254)
        self.assertEqual(audit["0000"]["lost"], 1)
        self.assertEqual(audit["0000"]["gained"], 0)
        self.assertEqual(audit["0000"]["original"] - audit["0000"]["local"], 1)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            s = deepcopy(same.spec)
            s["checkpoints"][0]["projection"] = "foreign"
            local_controls.historical(s)
        with self.assertRaisesRegex(ValueError, "mask or spec"):
            free_run.verify(self.root, self.panel, "0000")

    def test_different_local_reference_or_device_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "local"):
            local_run.controls(
                self.root,
                self.panel,
                lambda m, kind: self.packet if kind == "native" else self.other,
            )
        with self.assertRaisesRegex(ValueError, "local"):
            local_run.controls(self.root, self.panel, self.factory)
        self.assertFalse((self.root / "mask-0000.json").exists())
        with self.assertRaisesRegex(ValueError, "device"):
            local_run.controls(
                self.root / "new",
                self.panel,
                lambda m, kind: dict(
                    self.other, stats=dict(self.other["stats"], uuid=kind)
                ),
            )
        with self.assertRaisesRegex(ValueError, "device"):
            local_run.controls(
                self.root / "more",
                self.panel,
                lambda m, kind: dict(
                    self.other, stats=dict(self.other["stats"], uuid=m)
                ),
            )

    def test_bad_route_prevents_interior_and_rewrites(self):
        pair = local_run.controls(self.root, self.panel, self.factory)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            free_run.process(self.root, pair, "0000", lambda _: self.packet)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            free_run.process(self.root, pair, "0011", lambda _: self.other)
        self.assertEqual(read(self.root / "mask-0000.json")["status"], "mismatch")
        self.assertFalse((self.root / "mask-0011.json.gz").exists())
        with self.assertRaisesRegex(ValueError, "mismatch"):
            free_results.load_mask(self.root, "0000", pair.spec)

    def test_missing_control_or_disk_damage(self):
        with self.assertRaises(FileNotFoundError):
            local_run.controls(self.root, self.panel, None)
        pair = local_run.controls(self.root, self.panel, self.factory)
        frag = self.root / "native" / "mask-0000.json.gz"
        frag.write_bytes(frag.read_bytes() + b"\0")
        with self.assertRaisesRegex(ValueError, "hash|changed"):
            local_controls.audit(self.root, pair.spec)

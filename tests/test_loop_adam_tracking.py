import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.lgr.tracking import digest, read
from experiments.loop_adam import tracking


class LocalSwanLab:
    """Keep SDK calls offline while exercising the real receipt and CSV audit."""
    Settings = dict

    def __init__(self):
        self.points = {}
        self.state = None

    def init(self, **kwargs):
        self.options = kwargs
        self.id = kwargs["id"]
        self.url = "https://swanlab.cn/@owner/loora/runs/"+self.id
        return self

    def log(self, fields, step):
        if step in self.points:
            raise ValueError("Duplicate step")
        self.points[step] = fields

    def finish(self, state):
        self.state = {"success":"FINISHED", "aborted":"ABORTED"}[state]

    def Api(self):
        return SimpleNamespace(run=lambda path:self)

    def metrics(self, keys, *, all, ignore_timestamp):
        return {"list":[dict(key=k, metrics=[dict(step=g, value=row[k])
                                            for g, row in self.points.items() if k in row]) for k in keys]}


def event(g, **extra):
    return dict(g=g, stage=(g-1)//1600+1, ce=1.5, norm=2., motion=.1, tokens=60,
                rows=16, batch="private", **extra)


class TrackingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.folder = self.base / "lora-adam"
        self.folder.mkdir()
        self.cfg = dict(tag="ouro-crg", seed=101, budget=256000, total_steps=16000,
                        arm="lora-adam", host="lora", mode="adam", sources={"private":1},
                        token="private")
        self.signature = digest(self.cfg)
        self.write("manifest.json", self.cfg)
        self.events = self.folder / "events.jsonl"
        self.disk = self.base / "swanlab" / "loop-adam-lora-adam-256k"
        self.sdk = LocalSwanLab()
        self.enterContext(patch.dict(os.environ, LOOP_ADAM_ROOT=str(self.base)))
        self.enterContext(patch.dict(sys.modules, swanlab=self.sdk))

    def write(self, file, data):
        (self.folder / file).write_text(json.dumps(data))

    def seal(self, rows, complete=False):
        self.events.write_text("".join(json.dumps(r)+"\n" for r in rows))
        tip = dict(signature=self.signature, g=len(rows))
        self.write("tip.json", tip)
        if complete:
            self.write("complete.json", dict(tip, records=digest(rows)))

    def test_only_checkpointed_baseline_steps(self):
        self.events.write_text("{")
        self.assertEqual(tracking.series(self.folder), {})
        self.seal([event(i) for i in range(1, 13)])
        with self.events.open("a") as f:
            f.write(json.dumps(event(13))+"\n{")
        points = tracking.series(self.folder)
        self.assertEqual(list(points), ["step-1", "step-10"])
        self.assertEqual(points["step-1"], {"train/ce":1.5, "train/norm":2., "train/motion":.1,
                                            "train/tokens":60, "train/stage":1})

    def test_history_acceptance_and_rejections_are_numeric(self):
        rows = [event(i, accepted=False, reason="no_history") for i in range(1, 1601)]
        rows += [event(i, accepted=True, reason="accepted", gain_error=1e-7, norm_error=2e-7,
                       movable=.2, split_error=.01, change=-.5) for i in range(1601, 1610)]
        rows.append(event(1610, accepted=False, reason="constraint", proposed_gain_error=.1))
        self.seal(rows)
        self.write("boundary-1.json", dict(signature=self.signature, stage=1, history_energy=10.,
                                          history_questions=1600, history_positions=23, keys="private"))
        points = tracking.series(self.folder)
        self.assertEqual(points["step-1"]["train/rejected"], 0)
        self.assertEqual(points["step-1600"]["history/energy"], 10.)
        self.assertEqual(points["step-1601"]["train/accepted"], 1)
        self.assertEqual(points["step-1601"]["train/gain_error"], 1e-7)
        self.assertEqual(points["step-1610"]["rejection/constraint"], 1)
        self.assertEqual(points["step-1610"]["train/proposed_gain_error"], .1)
        self.assertTrue(all(type(v) in (int, float) for r in points.values() for v in r.values()))
        self.write("boundary-1.json", dict(signature="other", stage=1))
        with self.assertRaises(ValueError):
            tracking.series(self.folder)

    def test_bad_tip_incomplete_and_unordered_journal(self):
        for rows in ([event(1), event(3)], [event(1), event(1)], [event(1, gain_error="private")]):
            self.seal(rows)
            with self.assertRaises(ValueError):
                tracking.series(self.folder)
        self.seal([event(1)])
        for tip in (dict(g=1, signature="other"), dict(g=2, signature=self.signature),
                    dict(g=16001, signature=self.signature), dict(g=-1, signature=self.signature)):
            self.write("tip.json", tip)
            with self.assertRaises(ValueError):
                tracking.series(self.folder)

    def test_completion_requires_full_digest_even_for_skipped_steps(self):
        self.seal([event(1)], complete=True)
        with self.assertRaises(ValueError):
            tracking.series(self.folder)
        rows = [event(i) for i in range(1, 16001)]
        self.seal(rows, complete=True)
        self.assertIn("step-16000", tracking.series(self.folder))
        rows[1]["ce"] = .2
        self.seal(rows)
        with self.assertRaises(ValueError):
            tracking.series(self.folder)

    def test_live_attach_and_private_verification(self):
        rows = [event(i) for i in range(1, 16001)]
        self.seal(rows[:400])
        with patch("time.sleep", side_effect=lambda _:self.seal(rows, complete=True)):
            tracking.run("lora-adam")
        opts = self.sdk.options
        self.assertEqual((opts["project"], opts["group"], opts["experiment_name"]),
                         ("loora", "loop-adam-ouro-crg-101", self.disk.name))
        self.assertFalse(opts["public"])
        self.assertNotIn("private", str(opts["config"]))
        self.assertFalse(any(opts["settings"]["probe"].values()))
        self.assertEqual(self.sdk.state, "FINISHED")
        self.assertEqual(read(self.disk / "complete.json")["records"], 1610)
        self.assertEqual(len(self.sdk.points), 1610)
        with self.assertRaises(ValueError):
            tracking.run("lora-adam")

        skipped = self.sdk.points.pop(16000)
        with self.assertRaises(ValueError):
            tracking.run("lora-adam", verify=True)
        self.assertFalse((self.disk / "verified.json").exists())
        self.sdk.points[16000] = skipped
        with patch("builtins.print"):
            tracking.run("lora-adam", verify=True)
        verified = read(self.disk / "verified.json")
        self.assertEqual((verified["state"], verified["metrics"], verified["scalars"]),
                         ("FINISHED", 5, 1610*5))
        self.assertEqual(verified["signature"], self.signature)
        self.assertEqual(verified["series"], tracking.digest(tracking.series(self.folder)))
        self.assertNotIn("owner", str(verified))

    def test_bad_completion_aborts_live_upload(self):
        self.seal([event(1)])
        with patch("time.sleep", side_effect=lambda _:self.seal([event(1)], complete=True)):
            with self.assertRaises(ValueError):
                tracking.run("lora-adam")
        self.assertEqual(self.sdk.state, "ABORTED")
        self.assertFalse((self.disk / "complete.json").exists())

    def test_wrong_arm_never_starts_a_session(self):
        self.write("manifest.json", dict(self.cfg, host="inflora"))
        with self.assertRaises(ValueError):
            tracking.run("lora-adam")
        self.assertFalse(self.disk.exists())

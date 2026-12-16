"""CPU regression tests. No model, CRG files, or third-party packages needed."""

from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import ACTIVE, PARAMS, TASKS, WEIGHT_SHA, sha

from .audit import archive, check_update, check_weight_metadata, rescore
from .protocol import jobs, load_plan
from .reconstruct import interleave
from .tables import build, endpoint


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans, cls.points = load_plan()

    def test_batch_reconstruction_and_budget(self):
        seq, mix = self.plans["seq"], self.plans["mix"]
        self.assertEqual(Counter(seq), Counter(mix))
        self.assertEqual([b.task for b in mix], list(interleave()))
        for task in TASKS:
            self.assertEqual([b for b in seq if b.task == task], [b for b in mix if b.task == task])
        self.assertEqual(sum(len(b.indices) for b in mix), 48000)
        self.assertEqual(sum(b.tokens for b in seq), 865647)
        self.assertEqual(sum(b.padded for b in mix), 7337792)

    def test_jobs_and_last_exposures(self):
        choices = list(jobs(self.points))
        self.assertEqual(Counter(a for a, _, _ in choices), {"base": 1, "seq": 30, "mix": 39})
        self.assertEqual(sum(len(ts) for _, _, ts in choices) * 256, 66304)
        expected = (2997, 2996, 2992, 2994, 3000, 2978, 2995, 2981, 2998, 2999)
        for i, t in enumerate(TASKS):
            self.assertEqual(self.plans["mix"][expected[i]-1].task, t)
            self.assertEqual(self.plans["mix"][expected[i]-1].local, 300)
            self.assertIn(t, self.points["mix"][expected[i]])

    def test_actual_completion_vs_an_exposure_plateau(self):
        # Give only one task a correct answer at each arm's true last
        # exposure, and different values on the later evaluation grid.
        cells = {(arm, g, t): dict(count=256, correct=0, format_valid=0, generated_tokens=256,
                                   length_stops=0, sha256="stub")
                 for arm, g, names in jobs(self.points) for t in names}
        cells["seq", 300, TASKS[0]]["correct"] = 96
        cells["seq", 3000, TASKS[0]]["correct"] = 32
        cells["mix", 2997, TASKS[0]]["correct"] = 64
        cells["mix", 3000, TASKS[0]]["correct"] = 48
        tables = build(cells)
        self.assertEqual(len(tables.observations), 269)
        self.assertEqual(len(tables.grid), 11)
        self.assertEqual(len(tables.local), 33)
        self.assertEqual(len(tables.final), 11)
        self.assertEqual(tables.final[0]["a_gap_pp"], 12.5)
        self.assertEqual(tables.final[0]["after_gap_pp"], -18.75)
        self.assertEqual(tables.final[0]["gap_pp"], -6.25)
        self.assertEqual(tables.final[-1]["gap_pp"], -0.625)
        self.assertEqual(tables.grid[1]["seq_target_tokens"], 23007)
        self.assertEqual(tables.grid[1]["mix_target_tokens"], 86692)
        self.assertEqual(tables.grid[1]["seq_unique_examples"], 1600)
        self.assertEqual(tables.grid[1]["mix_unique_examples"], 4800)
        self.assertEqual(tables.grid[-1]["mix_unique_examples"], 16000)
        self.assertEqual(tables.grid[-1]["seq_target_tokens"], tables.grid[-1]["mix_target_tokens"])
        self.assertEqual(tables.final[0]["mix_remaining_steps"], 3)
        self.assertEqual(tables.final[-2]["seq_remaining_steps"], 0)
        self.assertEqual(tables.final[4]["mix_remaining_steps"], 0)
        del cells["mix", 2997, TASKS[0]]
        with self.assertRaises(KeyError):
            build(cells)

    def test_signed_changes(self):
        v = endpoint("task", 256, 96, 32, 32, 64)
        self.assertEqual(v["seq_after_pp"], 25)
        self.assertEqual(v["mix_after_pp"], -12.5)
        self.assertEqual(v["a_gap_pp"] + v["after_gap_pp"], v["gap_pp"])

    def test_batch_integrity(self):
        b = self.plans["mix"][4]
        item = dict(task=b.task, local=b.local, tokens=b.tokens, padded=b.padded, step=5,
                    batch_sha256=b.identity, loss=4.0, grad_norm=100, seconds=1.)
        check_update(item, 5, b)
        for key, value in (("batch_sha256", ""), ("loss", float("nan")), ("step", 4), ("local", 999)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_update({**item, key: value}, 5, b)


class RecordTests(unittest.TestCase):
    def test_weight_report_cannot_claim_unverified_or_inconsistent_models(self):
        finals = {"seq": "a"*64, "mix": "b"*64}
        info = dict(dtype="bfloat16", bytes=PARAMS*2+100, changed_tensors=267,
                    parameters=PARAMS, active=ACTIVE, gate_bitwise_unchanged=True, all_finite=True)
        records = {a: dict(info, sha256=h) for a, h in finals.items()}
        valid = dict(weights_checked=True, weights=records, final_sha256=finals)
        check_weight_metadata(valid)
        check_weight_metadata(dict(weights_checked=False))
        for invalid in (dict(weights_checked=True), dict(valid, weights_checked=False),
                        dict(valid, weights={"seq": records["seq"]})):
            with self.assertRaises(ValueError):
                check_weight_metadata(invalid)
        for k, v in (("changed_tensors", 0), ("changed_tensors", 268), ("all_finite", False),
                     ("gate_bitwise_unchanged", False), ("bytes", 0), ("dtype", "float16"),
                     ("sha256", WEIGHT_SHA), ("sha256", finals["mix"])):
            damaged = deepcopy(valid)
            damaged["weights"]["seq"][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                check_weight_metadata(damaged)

    def test_rejudge_and_reject_damaged_records(self):
        rows = [dict(id=str(i), metadata=dict(target_base=2, source_base=10, source_repr="3"))
                for i in range(256)]
        preds = [dict(id=r["id"], prediction="11", finish_reason="stop", generated_tokens=2,
                      format_valid=True, correct=True) for r in rows]
        with TemporaryDirectory() as d:
            p = Path(d)/"preds.gz"

            def judge(items):
                with gzip.open(p, "wt") as f:
                    for x in items:
                        f.write(json.dumps(x) + "\n")
                return rescore("base_conversion", rows, p)

            self.assertEqual(judge(preds)["correct"], 256)
            for key, value in (("id", "9"), ("prediction", "101"), ("finish_reason", "length"),
                               ("generated_tokens", 25), ("correct", False), ("format_valid", False)):
                damaged = deepcopy(preds)
                damaged[0][key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    judge(damaged)
            with self.assertRaises(ValueError):
                judge(preds[:-1])

    def test_deterministic_archive(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            keep, other = root/"result.json", root/"result.jsonl.gz"
            keep.write_text("{}")
            other.write_bytes(gzip.compress(b"test", mtime=0))
            (root/".lock").touch()
            a, b = root/"a.zip", root/"b.zip"
            archive(root, (keep, other), a)
            archive(root, (other, keep), b)
            self.assertEqual(sha(a), sha(b))
            with ZipFile(a) as z:
                self.assertEqual(z.namelist(), [keep.name, other.name])
                self.assertIsNone(z.testzip())


if __name__ == "__main__":
    unittest.main()

"""CPU fixtures for the four-depth extension. No model or data cache is needed."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from ..analysis import SEEDS
from ..audit import Cell
from ..common import digest, sha
from . import compare, crg_records, results, tables, trace_items, trace_layout, trace_records
from .trace_audit import verify_batches, verify_check, verify_point
from .trace_data import DEPTHS, plan, reference
from .trace_io import metrics, write_examples
from .trace_pilot import rank


def fixture(values):
    order = ("x", "y", "z")
    cube = {}
    for d, loss in zip(DEPTHS, values, strict=True):
        def point(t, score):
            return dict(ids_sha256=t, count=1000 if t == "x" else 1, tokens=2000,
                        score=score, trimmed=score, nll=1-score)
        cells = {k: {t: point(t, 0.) for t in order} for k in range(4)}
        cells[1]["x"] = point("x", .6)
        cells[2]["y"] = point("y", .5)
        cells[3] = {t: point(t, value) for t, value in zip(order, (.6-2*loss/100, .5, .1), strict=True)}
        cube[d] = cells
    return order, cube


class Comparisons(unittest.TestCase):
    def test_figure_manifest_binds_benchmark_order_and_bytes(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ("crg", "trace"):
                (root/name).mkdir()
                (root/name/"summary.json").write_text("{}", encoding="utf-8")
            for chart in results.CHARTS:
                for suffix in ("png", "pdf"):
                    (root/f"{chart}.{suffix}").write_bytes(b"file")

            def manifest(*suites):
                return results.figure_manifest(suites, root, report=root)

            baseline = manifest("crg", "trace")
            self.assertNotEqual(baseline, manifest("trace", "crg"))
            self.assertNotEqual(baseline, manifest("crg"))
            with self.assertRaises(ValueError):
                manifest("crg", "crg")
            (root/"crg/summary.json").write_text('{"updated":true}', encoding="utf-8")
            changed = manifest("crg", "trace")
            self.assertNotEqual(baseline, changed)
            (root/"depth.png").write_bytes(b"changed")
            self.assertNotEqual(changed, manifest("crg", "trace"))

    def test_macro_not_pooled_and_signed(self):
        order, cube = fixture((-5, 0, 5, 10))
        stats = compare.analyze_seed(cube, 11, order)
        self.assertTrue(stats["strictly_increasing"])
        s = stats["depths"][1]["metrics"]
        self.assertAlmostEqual(s["forgetting"], -5.)
        self.assertAlmostEqual(s["bwt"], 5.)
        self.assertAlmostEqual(s["average"], 100*1.3/3)
        self.assertAlmostEqual(s["relative"], -5/55*100)
        self.assertAlmostEqual(s["delta_nll"], -.05)
        pair = stats["contrasts"]["4-1"]
        self.assertAlmostEqual(pair["metrics"]["forgetting"], 15.)
        self.assertEqual(set(pair["per_task"]), {"x", "y"})
        self.assertAlmostEqual(pair["leave_one_out"]["x"], 0.)
        self.assertAlmostEqual(pair["leave_one_out"]["y"], 30.)

    def test_ties_and_pairing(self):
        runs = []
        for seed, values in zip(SEEDS, [(0, 2, 3, 4), (6, 7, 7, 10), (12, 5, 7, 16)], strict=True):
            order, cube = fixture(values)
            runs.append(compare.analyze_seed(cube, seed, order))
        grouped = compare.aggregate(runs, order)
        self.assertEqual(grouped["increasing"], 1)
        effect = grouped["contrasts"]["4-1"]
        self.assertAlmostEqual(effect["metrics"]["forgetting"]["sd"], 0.)
        self.assertAlmostEqual(grouped["depths"][1]["metrics"]["forgetting"]["sd"], 6.)
        self.assertEqual(grouped["contrasts"]["3-2"]["direction"]["tied"], 1)
        with self.assertRaises(ValueError):
            compare.aggregate(runs[::-1], order)

    def test_stage_contributions_use_the_final_denominator(self):
        order, cube = fixture((0, 0, 0, 10))
        cube[4][2]["x"]["score"] = .2
        run = compare.analyze_seed(cube, 11, order)
        step = run["depths"][4]["trajectory"]
        self.assertAlmostEqual(step[2]["forgetting"], 40.)
        self.assertAlmostEqual(step[2]["contribution"], 20.)
        self.assertAlmostEqual(step[3]["contribution"], -10.)
        self.assertAlmostEqual(step[3]["forgetting"], 10.)
        self.assertAlmostEqual(run["contrasts"]["4-1"]["by_stage"][2], -10.)
        self.assertAlmostEqual(run["contrasts"]["4-1"]["by_stage"][3], 20.)

    def test_mismatch_and_zero(self):
        order, cube = fixture((0, 0, 0, 0))
        cube[1][1]["x"]["score"] = cube[1][2]["y"]["score"] = 0
        self.assertIsNone(compare.analyze_depth(cube[1], order, 1)["metrics"]["relative"])
        cube[1][1]["x"]["ids_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            compare.analyze_seed(cube, 11, order)

    def test_common_items(self):
        def cell(ids):
            return Cell({}, frozenset(ids), frozenset(range(6)), frozenset())
        cube = {d: {k: {t: cell([]) for t in crg_records.OLD} for k in range(11)} for d in DEPTHS}
        t = crg_records.OLD[0]
        for d in DEPTHS:
            cube[d][1][t] = cell([1, 2, 3, d+6])
            cube[d][10][t] = cell([1, 2] if d == 1 else [3])
        cube[2][0][t] = cell([1])
        all_items = crg_records.common_losses(cube)
        newly = crg_records.common_losses(cube, new_only=True)
        self.assertEqual((all_items["count"], newly["count"], newly["nonempty"]), (3, 2, 1))
        self.assertEqual(all_items["scores"][1]["lost"], 1)
        self.assertEqual(newly["scores"][4]["micro"], 50.)
        rows = list(results.shared_rows(11, dict(common=all_items, common_new=newly)))
        self.assertEqual(len(rows), 2*len(DEPTHS)*len(crg_records.OLD))
        self.assertAlmostEqual(rows[0]["lost_pct"], 100/3)
        self.assertEqual(rows[0]["retained"], 2)
        self.assertIsNone(rows[-1]["lost_pct"])

    def test_common_items_missing_and_paired(self):
        def diagnostic(size, lost):
            hits = {d: {"task": {0: frozenset(), 1: frozenset(range(size)),
                                  2: frozenset(range(size-lost-(d == 4)))}}
                    for d in DEPTHS}
            group = compare.common_items(hits, ("task", "final"))
            return dict(common=group, common_new=group)
        groups = {11: diagnostic(4, 1), 22: diagnostic(4, 2), 33: diagnostic(0, 0)}
        body = "\n".join(tables.coverage(dict(suite="trace", diagnostics=groups)))
        # The two usable seeds have different raw rates but identical paired changes.
        self.assertIn("37.50 ± 17.68", body)
        self.assertIn("62.50 ± 17.68 | 25.00 ± 0.00", body)
        self.assertIn("33 | 0 | 0 | — | — | — | — | —", body)

    def test_direction_of_invalid_format_transitions(self):
        def stage(correct, valid):
            return {t: Cell({}, frozenset(correct), frozenset(valid), frozenset()) for t in crg_records.OLD}
        # 0 is lost to a valid wrong answer, 1 to malformed text. 2 and 3 recover from malformed text.
        cells = {i: stage([0, 1], [0, 1]) for i in range(1, 10)}
        cells[10] = stage([2, 3], [0, 2, 3])
        for point in crg_records.transitions(cells).values():
            self.assertEqual(point, dict(invalid=-1, valid_wrong=1, lost=2, gained=2))


class TraceControls(unittest.TestCase):
    def test_ending_format_uses_four_exact_tasks_and_counts(self):
        counts = {"C-STANCE": 2000, "FOMC": 496, "NumGLUE-cm": 81, "NumGLUE-ds": 325}
        cube = {d: {k: {t: dict(count=n, score=1/n, trimmed=(k-6)/n, trailing_newline=3*d, empty=1)
                         for t, n in counts.items()} for k in (7, 8)} for d in DEPTHS}
        ending = results.ending_format(cube)
        self.assertEqual(ending[2][7], dict(count=2902, correct=4, recovered=0, trailing_newline=24, empty=4))
        self.assertEqual(ending[4][8], dict(count=2902, correct=4, recovered=4, trailing_newline=48, empty=4))
        cube[4][8]["FOMC"]["count"] -= 1
        with self.assertRaises(ValueError):
            results.ending_format(cube)

    def test_protocol(self):
        specs, _ = reference()
        self.assertEqual(len(specs), 8)
        base = verify_check(trace_records.PILOT, 1)
        self.assertTrue(all(verify_check(trace_records.PILOT, d) == base for d in DEPTHS))
        groups = trace_layout.verify()
        cases = trace_layout.load(trace_layout.FILE)["tasks"]
        self.assertEqual(sum(len(g) for g in groups.values()), 201)
        self.assertEqual(sum(x["different_prefixes"] for x in cases.values()), 517)
        self.assertEqual(sum(x["references_over_cap"] for x in cases.values()), 2087)
        self.assertEqual(sum(x["padded_prompts"] for x in cases.values()), 3029405)
        for task, sizes in groups.items():
            verify_batches(task, sizes, specs[task]["splits"]["test"]["count"], 24576)
        with self.assertRaises(ValueError):
            verify_batches("Py150", [[10, 65]], 65, 24576)

    def test_rate_exclusion_and_ties(self):
        entries = [dict(stable=True, score=.5, lr=2e-6, nll=.6),
                   dict(stable=True, score=.5, lr=5e-6, nll=.6),
                   dict(stable=False, score=.8, lr=1e-5, nll=.2)]
        self.assertEqual(rank(entries[::-1]), 2e-6)
        entries[1]["nll"] = .2
        self.assertEqual(rank(entries), 5e-6)
        entries[0]["score"] = .51
        self.assertEqual(rank(entries), 2e-6)
        with self.assertRaises(ValueError):
            rank(entries[2:])

    def test_effective_batch(self):
        rows = [(250+i*15, 1+i) for i in range(37)]
        a, b = [plan(rows, 22, 5, 5, n) for n in (8192, 5120)]
        for k in ("schedule_sha256", "tokens", "updates", "example_exposures"):
            self.assertEqual(a[k], b[k])
        self.assertEqual((a["updates"], a["example_exposures"]), (15, 185))
        self.assertNotEqual(a["step_budgets_sha256"], b["step_budgets_sha256"])

    def test_strict_scores_and_checksums(self):
        refs = [dict(id="a", target="A"), dict(id="b", target="B")]
        raw = [dict(id=r["id"], prediction=r["target"]+"\n", generated_tokens=2, finish_reason="stop",
                    tokens=i+1, nll_sum=1.) for i, r in enumerate(refs)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"task.jsonl.gz"
            point = metrics("FOMC", raw, refs)
            self.assertEqual((point["score"], point["trimmed"]), (0, 1))
            self.assertAlmostEqual(point["nll"], 2/3)
            self.assertEqual(metrics("ScienceQA", raw, refs)["score"], 1)
            spec = dict(count=2, ids_sha256=digest(["a", "b"]), target_sizes_sha256=digest([1, 2]),
                        target_tokens=3)
            entry = dict(predictions_sha256=write_examples(path, raw), batches=[[12, 2]], metrics=point)
            self.assertEqual(verify_point("FOMC", path, entry, spec, refs), point)
            for change in ({"predictions_sha256": "wrong"}, {"batches": [[2048, 2]]},
                           {"metrics": point | {"score": 1}}, {"metrics": point | {"tokens": 4}}):
                with self.assertRaises(ValueError):
                    verify_point("FOMC", path, entry | change, spec, refs)
            with self.assertRaises(ValueError):
                metrics("FOMC", raw, refs[::-1])

    def test_science_only_examines_one_character_after_leading_whitespace(self):
        choices = ["A\nreason", "\nB.", " \tC.", "\u3000D", "", "  ", "The answer is A", " a"]
        refs = [dict(id=i, target=t+"\nExplanation") for i, t in enumerate("ABCDABAA")]
        examples = [dict(id=r["id"], prediction=s) for r, s in zip(refs, choices, strict=True)]
        tags = dict(task="ScienceQA", ids_sha256=digest(list(range(8))),
                    exact=[digest(r["target"][0]) for r in refs])
        tags["trimmed"] = tags["exact"]
        point = dict(ids_sha256=tags["ids_sha256"], score=.125, trimmed=.125)
        correct = trace_items.matches("ScienceQA", examples, point, tags)
        self.assertEqual(correct, {0})
        offline = trace_items.science_format(examples, tags, correct)
        self.assertEqual(offline, trace_items.science_format(examples, tags, correct, refs))
        self.assertEqual(offline, dict(count=8, leading=5, initial_lf=1, initial_space=3,
                                       strict_correct=1, extra_correct=3, adjusted_correct=4))
        with self.assertRaises(ValueError):
            trace_items.science_format(examples[::-1], tags, correct)
        with self.assertRaises(ValueError):
            trace_items.science_format(examples, tags, correct, refs[::-1])

    def test_science_sensitivity_keeps_other_scores(self):
        # A completely artificial three-task trajectory with one exact and one first-letter task.
        order = ("FOMC", "ScienceQA", "end")

        def replay(seed, d, data):
            stages = {k: {t: dict(score=.25, trimmed=.5 if t == "FOMC" else .25, ids_sha256=t,
                                  count=4, tokens=4, nll=.3) for t in order} for k in range(4)}
            science = {k: dict(adjusted_correct=3 if k == 2 else 1) for k in range(4)}
            return stages, [], dict(science=science, layouts={})

        with patch.object(trace_records, "replay", side_effect=replay):
            cube, _, _ = results.load_seed("trace", 11, None)
        self.assertEqual(cube[1][2]["FOMC"]["whitespace5"], .5)
        self.assertEqual(cube[1][2]["ScienceQA"]["whitespace5"], .75)
        for field, expected in (("score", 0), ("trimmed", 0), ("whitespace5", 25)):
            report = compare.analyze_seed(cube, 11, order, field)
            self.assertEqual(report["depths"][1]["metrics"]["forgetting"], expected)

    def test_zip_rejects_extra_members(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"incomplete.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("../other", "unrelated")
            with self.assertRaises(ValueError), trace_records.unpack(path, 11, 1):
                pass

    def test_offline_score_bounds(self):
        point = dict(count=3, score=1/3, trimmed=2/3)
        trace_records.score_invariants("C-STANCE", point)
        for task in ("MeetingBank", "Py150", "20Minuten", "ScienceQA"):
            with self.assertRaises(ValueError):
                trace_records.score_invariants(task, point)
        with self.assertRaises(ValueError):
            trace_records.score_invariants("FOMC", point | {"trimmed": 0.})
        with self.assertRaises(ValueError):
            trace_records.score_invariants("NumGLUE-ds", point | {"score": .1})

    def test_item_hashes(self):
        labels = dict(ids_sha256=digest(["a", "b"]), exact=[digest("A"), digest("B")],
                      trimmed=[digest("A"), digest("B")])
        rows = [dict(id="a", prediction="A"), dict(id="b", prediction="B\n")]
        point = dict(ids_sha256=labels["ids_sha256"], score=.5, trimmed=1.)
        self.assertEqual(trace_items.matches("FOMC", rows, point, labels), {0})
        self.assertEqual(trace_items.matches("ScienceQA", rows, point | {"score": 1.}, labels), {0, 1})
        with self.assertRaises(ValueError):
            trace_items.matches("FOMC", rows[::-1], point, labels)


class MasterRecovery(unittest.TestCase):
    def test_existing_archive_does_not_hide_conflicts(self):
        try:
            from .. import storage
            from . import masters
        except ImportError:
            self.skipTest("NumPy required for compression")
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", LOOPLORA_OURO_SNAPSHOT=folder):
            root = Path(folder)
            stage = root/"seed11/d1"
            stage.mkdir(parents=True)
            (stage/"train-08.json").write_text(json.dumps(dict(seed=11, depth=1, stage=8, sha256="1"*64,
                                                              master_sha256="2"*64)))
            packed = storage.archive_path(root, 11, 1, 8)
            packed.parent.mkdir(parents=True)
            packed.write_bytes(b"prior")
            with patch.object(storage, "decode") as decoder:
                raw = stage/"stage-08.safetensors"
                raw.write_bytes(b"inconsistent")
                with self.assertRaisesRegex(ValueError, "differ"):
                    storage.operate(root, 11, 1, 8, "pack")
                self.assertEqual(raw.read_bytes(), b"inconsistent")
                self.assertEqual(packed.read_bytes(), b"prior")
                decoder.assert_not_called()
            raw.unlink()
            with self.assertRaisesRegex(ValueError, "Restore the final BF16"):
                masters.process(root, root/"masters", 11, 1, 8, "verify")
            self.assertFalse(raw.exists())

    @unittest.skipUnless(shutil.which("zstd"), "zstd required for exact master restore")
    def test_halfway_and_corruption(self):
        try:
            import numpy as np
            from . import masters
        except ImportError:
            self.skipTest("NumPy required for compression")
        # Exact ties can round up OR down. Include sign changes and values close to zero.
        bits = np.array([0, 0x80000000, 1, 0x3f808000, 0xbf818000, 0x3800ffff], dtype="<u4")
        high = (bits >> 16).astype("<u2")
        ref = (high+(((bits & 65535)+32767+(high & 1)) >> 16)).astype("<u2")

        def stream(dtype, payload):
            tensor = dict(dtype=dtype, shape=[len(bits)], data_offsets=[0, len(payload)])
            head = json.dumps({"a": tensor}).encode()
            return len(head).to_bytes(8, "little")+head+payload

        with tempfile.TemporaryDirectory() as folder:
            src, base, packed, recovered = [Path(folder)/n for n in ("src", "base", "zstd", "out")]
            src.write_bytes(stream("F32", bits.tobytes()))
            base.write_bytes(stream("BF16", ref.tobytes()))
            masters.encode(src, base, packed)
            with recovered.open("wb") as fp:
                masters.decode(packed, base, sha(src), fp)
            self.assertEqual(src.read_bytes(), recovered.read_bytes())
            with self.assertRaises(ValueError):
                masters.decode(packed, base, "0"*64)


if __name__ == "__main__":
    unittest.main()

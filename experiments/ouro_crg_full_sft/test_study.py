"""Small fixtures for the full-SFT study. These tests never load a GPU or checkpoint."""

import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import audit
from .analysis import SEEDS, across_seeds, common_subset, outcomes, percent, pool, summarize
from .audit import Cell, audit_cell, check_selection
from .common import DEPTHS, HERE, STAGES, TASKS, digest, prefix_length, read, sha, stage_file, write


def sample(ok=(), valid=(0, 1, 2, 3), nll=1.0):
    return Cell(dict(count=4, ids_sha256="same", score=len(ok)/4, nll=nll),
                frozenset(ok), frozenset(valid), frozenset())


def toy_cube():
    # A net gain of one item, a swap, and a net loss of one, respectively.
    data = {d: {k: {t: sample() for t in TASKS} for k in STAGES} for d in DEPTHS}
    for d in DEPTHS:
        data[d][1][TASKS[0]] = sample((0, 1))
        data[d][10][TASKS[-1]] = sample((0, 1, 2, 3))
    data[2][10][TASKS[0]] = sample((0, 1, 2))
    data[3][10][TASKS[0]] = sample((0, 2))
    data[4][10][TASKS[0]] = sample((0,), (0, 3), nll=1.9)
    return data


class MetricTest(unittest.TestCase):
    def test_absolute_and_relative(self):
        r = summarize(11, toy_cube())
        self.assertTrue(r["strictly_increasing"])
        self.assertEqual(r["contrasts"]["4-2"]["net_lost_delta"], 2)
        self.assertEqual(r["contrasts"]["4-2"]["leave_one_out"][TASKS[0]], 0)
        self.assertAlmostEqual(r["contrasts"]["3-2"]["delta"], 100/36)
        self.assertEqual(r["depths"][2]["old"]["relative"], -50)
        self.assertEqual(r["depths"][3]["old"]["lost_pct"], 50)
        self.assertAlmostEqual(r["depths"][4]["old"]["delta_nll"], 0.1)
        self.assertAlmostEqual(r["depths"][4]["metrics"]["average"], 12.5)
        self.assertAlmostEqual(r["depths"][4]["metrics"]["bwt"], -100/36)
        self.assertEqual(r["depths"][4]["old"]["lost_invalid_pct"], 100)
        self.assertEqual(r["depths"][4]["trajectory"][2]["count"], 4)
        self.assertEqual(r["common"]["count"], 2)
        self.assertEqual(r["common"]["nonempty"], 1)
        self.assertEqual(r["common"]["scores"][4]["micro"], 50)

    def test_common_uses_the_right_questions_and_nonempty_denominators(self):
        c = toy_cube()
        c[2][0][TASKS[0]] = sample((0,))
        for d in DEPTHS:
            c[d][2][TASKS[1]] = sample((1,)) if d == 2 else sample((0, 1, 2))
        r = summarize(11, c)
        self.assertEqual(r["common"]["count"], 3)
        self.assertEqual(r["common_new"]["count"], 2)
        self.assertEqual(r["common"]["scores"][2]["macro"], 50)
        self.assertAlmostEqual(r["common"]["scores"][2]["micro"], 100/3)
        self.assertIsNone(r["common"]["by_task"][TASKS[5]]["scores"][3]["lost_pct"])

    def test_ties_and_zero_denominators(self):
        c = toy_cube()
        c[3][10][TASKS[0]] = c[2][10][TASKS[0]]
        self.assertFalse(summarize(11, c)["strictly_increasing"])
        self.assertIsNone(percent(0, 0))
        self.assertIsNone(pool([outcomes(sample(), sample((0,)))])["relative"])
        self.assertIsNone(common_subset(c, [TASKS[5]])["scores"][3]["macro"])

    def test_seed_level_pairing(self):
        rs = [summarize(s, toy_cube()) for s in SEEDS]
        with self.assertRaises(ValueError):
            across_seeds(rs[:2])
        self.assertEqual(across_seeds(rs)["contrasts"]["4-2"]["sd"], 0)
        c = toy_cube()
        c[2], c[4] = c[4], c[2]
        rs[2] = summarize(33, c)
        overall = across_seeds(rs)
        self.assertEqual(overall["increasing_count"], 2)
        self.assertAlmostEqual(overall["contrasts"]["4-2"]["mean"], 200/108)
        self.assertAlmostEqual(overall["contrasts"]["4-2"]["sd"], 2*200/36/math.sqrt(3))

    def test_summary_serializes_and_paired_mean_tie(self):
        rs = [summarize(seed, toy_cube()) for seed in SEEDS]
        for r, delta in zip(rs, [5, 1, -6], strict=True):
            json.dumps(r, sort_keys=True, allow_nan=False)
            r["contrasts"]["3-2"].update(delta=percent(delta, 36), net_lost_delta=delta)
        grouped = across_seeds(rs)
        json.dumps(grouped, sort_keys=True, allow_nan=False)
        self.assertEqual(grouped["contrasts"]["3-2"]["mean"], 0)
        self.assertFalse(grouped["increasing_mean"])

    def test_stage_means_and_posthoc_omissions(self):
        results = [summarize(seed, toy_cube()) for seed in SEEDS]
        grouped = across_seeds(results)
        series = grouped["trajectory"]
        self.assertEqual(series[2]["count"], 4)
        self.assertEqual(series[2]["positive"]["4-2"], 0)
        self.assertEqual(series[10]["positive"]["4-2"], 3)
        effect = grouped["contrasts"]["4-2"]
        self.assertAlmostEqual(series[10]["means"][4] - series[10]["means"][2], effect["mean"])
        changes = effect["paired_changes"]
        self.assertAlmostEqual(changes["immediate"]["mean"] - changes["final"]["mean"], effect["mean"])
        self.assertEqual(changes["common_micro"]["values"], [50., 50., 50.])
        omissions = effect["leave_two_out"]
        self.assertEqual(len({tuple(x["omitted"]) for x in omissions}), 36)
        for x in omissions:
            self.assertAlmostEqual(x["mean"], 0 if TASKS[0] in x["omitted"] else 200/28)

    def test_paired_changes_empty_overlap(self):
        cube = toy_cube()
        cube[3][1][TASKS[0]] = sample()
        grouped = across_seeds([summarize(seed, cube) for seed in SEEDS])
        changes = grouped["contrasts"]["3-2"]["paired_changes"]
        for key in ("common_micro", "common_macro", "relative"):
            self.assertEqual(changes[key]["n"], 0)
            self.assertIsNone(changes[key]["mean"])
        self.assertEqual(changes["immediate"]["n"], 3)

    def test_mismatched_ids_rejected_by_repo_metric(self):
        c = toy_cube()
        c[4][1][TASKS[0]].stats["ids_sha256"] = "different"
        with self.assertRaises(ValueError):
            summarize(11, c)


class MatrixTest(unittest.TestCase):
    def test_net_recovery_is_signed(self):
        from .matrix_analysis import net_changes

        def cases(text):
            return [dict(correct=x == "C", format_valid=x != "I") for x in text]
        before, end = cases("CCCIIV"), cases("IIVCCV")
        self.assertEqual(net_changes(before, end), dict(invalid=0, valid_wrong=1, net=1))
        self.assertEqual(net_changes(end, before), dict(invalid=0, valid_wrong=-1, net=-1))
        self.assertEqual(net_changes(cases("IC"), cases("CC"))["invalid"], -1)

    def test_first_row_is_exact_and_requires_eos(self):
        from .matrix_analysis import row_stops
        data = [dict(prediction=pred, finish_reason=stop) for pred, stop in [
            ("1 2", "stop"), ("1 2", "length"), ("1 2 ", "stop"), ("1 2\n3 4", "stop")]]
        self.assertEqual(row_stops(data, [digest("1 2")]*4, range(4)), 1)

    def test_probabilities_are_not_argmax_rates(self):
        from .matrix_analysis import probabilities
        data = [dict(p_eos=.4, p_newline=.6, eos_minus_newline=-.405, argmax=198),
                dict(p_eos=.8, p_newline=.2, eos_minus_newline=1.386, argmax=0)]
        value = probabilities(data, [0, 1])
        self.assertEqual(value["greedy_eos"], 50)
        self.assertAlmostEqual(value["eos"], 60)
        self.assertIsNone(probabilities(data, [])["newline"])


class IntegrityTest(unittest.TestCase):
    def test_html_matrices_and_figure_embedding(self):
        import csv
        import re
        try:
            from .export_html import render
        except ModuleNotFoundError as exc:
            if exc.name == "markdown_it":
                self.skipTest("Optional HTML export requires markdown-it-py")
            raise
        doc = render(HERE/"report", "looplora/ouro-crg-full-sft-depth")
        self.assertEqual(doc.count("data:image/png;base64,"), 2)
        self.assertEqual(doc.count("<details "), 4)
        cells = re.findall(r'background:rgb[^"]+">(<strong>)?([\d.]+)', doc)
        expected = []
        for s in SEEDS:
            with (HERE/f"report/seed{s}/matrix.csv").open(encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    diag = int(row["stage"]) == TASKS.index(row["task"])+1
                    expected.append(("<strong>" if diag else "", f'{float(row["pass_at_1_pct"]):.2f}'))
        self.assertEqual(cells, expected)

    def test_pilot_records_and_gradient_coverage(self):
        from .verify_pilot import gradient_check, verify
        with patch("experiments.ouro_crg_full_sft.verify_pilot.log") as log:
            verify()
            self.assertEqual(log.call_args.kwargs["correct"], [773, 814, 730])
        item = read(HERE/"preflight/bptt-d4.json")["audit"]
        item["gradient_parameters"] -= 1
        with self.assertRaises(ValueError):
            gradient_check(item)

    def test_pilot_prediction_tamper(self):
        from .verify_pilot import predictions
        cell = read(HERE/"preflight/selection.json")["candidates"][0]["cells"][0]
        with self.assertRaisesRegex(ValueError, "Changed dev predictions"):
            predictions(b"[]", TASKS[0], cell, None)

    def test_preflight_input_tamper(self):
        from .verify_pilot import controls
        folder = HERE/"preflight"
        expected = read(folder/"selection.json")["identity"]["inputs"]
        for name in ("d2.json", "greedy-d2.json", "bptt-d2.json"):
            def modified(path):
                record = read(path)
                if path.name == name:
                    (record.get("device") or record["environment"])["inputs"]["weights"] = "changed"
                return record
            with self.subTest(name=name), patch("experiments.ouro_crg_full_sft.verify_pilot.read", modified):
                with self.assertRaises(ValueError):
                    controls(folder, 2, expected)

    def test_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertEqual(prefix_length(p), 0)
            stage_file(p, 1).touch()
            self.assertEqual(prefix_length(p), 1)
            stage_file(p, 10).touch()
            with self.assertRaises(ValueError):
                prefix_length(p)

    def test_pilot_lock(self):
        path = HERE/"preflight"/"selection.json"
        self.assertEqual(check_selection(path), 5e-6)
        with tempfile.TemporaryDirectory() as tmp:
            corrupted = Path(tmp)/"selection.json"
            write(corrupted, {**read(path), "lr": 2e-6})
            with self.assertRaises(ValueError):
                check_selection(corrupted)

    def test_audit_rejects_wrong_order_and_bad_scores(self):
        task = TASKS[0]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"toy.gz"
            ids = [str(i) for i in range(400)]
            cases = [dict(id=i, prediction="0", generated_tokens=1, finish_reason="stop",
                          correct=True, format_valid=True, tokens=2, nll_sum=4.) for i in ids]
            def save():
                with gzip.open(p, "wt") as stream:
                    for row in cases:
                        stream.write(json.dumps(row)+"\n")
                return sha(p)
            point = dict(predictions_sha256=save(), count=400, ids_sha256=digest(ids),
                         score=1., correct=400, format_valid=400, lengths=0, generated_tokens=400,
                         nll=2., tokens=800, cap=24)
            evidence = {task: dict(test_tokens=800, test_target_sizes_sha256=digest([2]*400))}
            with patch.object(audit, "split", return_value=point), patch.object(
                    audit, "input_evidence", return_value=evidence):
                self.assertEqual(len(audit_cell(task, p, point)[0].correct), 400)
                with self.assertRaisesRegex(ValueError, "aggregate"):
                    audit_cell(task, p, dict(point, correct=399))
                cases.reverse()
                point["predictions_sha256"] = save()
                with self.assertRaisesRegex(ValueError, "sample"):
                    audit_cell(task, p, point)
                p.write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "changed"):
                    audit_cell(task, p, point)

    def test_archive_round_trip(self):
        from .records import members, pack, unpack
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = list(members(11))
            self.assertEqual(len(paths), 727)
            self.assertFalse(any(p.suffix == ".safetensors" for p in paths))
            for p in paths:
                (root/p).parent.mkdir(exist_ok=True, parents=True)
                (root/p).write_text(p.as_posix())
            pack(root, 11, root/"records.zip")
            pack(root, 11, root/"copy.zip")
            self.assertEqual(sha(root/"records.zip"), sha(root/"copy.zip"))
            with unpack(root/"records.zip", 11) as output:
                self.assertTrue(all((output/p).read_text() == p.as_posix() for p in paths))
            with self.assertRaises(ValueError), unpack(root/"records.zip", 22):
                pass

    def test_storage_keeps_header_and_all_data_bits(self):
        from io import BytesIO
        try:
            from . import storage
        except ModuleNotFoundError as exc:
            self.skipTest(f"NumPy missing: {exc.name}")

        def file(header, data):
            return len(header).to_bytes(8, "little") + header + data

        base = file(b"{}", bytes(range(30)))
        data = file(b"{}      ", bytes(range(61, 91)))
        with patch.object(storage, "BLOCK", 8):
            packed = b"".join(storage.transform(BytesIO(data), BytesIO(base), recover=False))
            self.assertNotEqual(packed, data)
            decoded = b"".join(storage.transform(BytesIO(packed), BytesIO(base), recover=True))
            self.assertEqual(data, decoded)
            with self.assertRaises(ValueError):
                list(storage.transform(BytesIO(packed[:-1]), BytesIO(base), recover=True))
            with self.assertRaises(ValueError):
                list(storage.transform(BytesIO(packed+b"x"), BytesIO(base), recover=True))

    def test_storage_zstd_and_bad_digest(self):
        import shutil
        from io import BytesIO
        if not shutil.which("zstd"):
            self.skipTest("Optional zstd CLI missing")
        try:
            from . import storage
        except ModuleNotFoundError as exc:
            self.skipTest(f"NumPy missing: {exc.name}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b, packed = root/"stage", root/"base", root/"difference.zst"
            header = (2).to_bytes(8, "little") + b"{}"
            a.write_bytes(header + b"abcd"*13)
            b.write_bytes(header + b"zyxw"*13)
            storage.encode(a, b, packed)
            output = BytesIO()
            storage.decode(packed, b, sha(a), output)
            self.assertEqual(output.getvalue(), a.read_bytes())
            with self.assertRaisesRegex(ValueError, "differ"):
                storage.decode(packed, b, sha(b))

    def test_caps_and_eos_against_live_generation(self):
        try:
            from looplora.run import EVAL_TOKENS
            from .decode import truncate
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional ML runtime missing: {exc.name}")
        self.assertEqual(audit.CAPS, {t: EVAL_TOKENS[t] for t in TASKS})
        self.assertEqual(truncate([0, 0, 0], 0), ([0], "stop"))
        self.assertEqual(truncate([1, 2, 0], 0), ([1, 2, 0], "stop"))
        self.assertEqual(truncate([1, 2, 3], 0), ([1, 2, 3], "length"))


if __name__ == "__main__":
    unittest.main()

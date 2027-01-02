from contextlib import redirect_stderr
from copy import deepcopy
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.ouro_crg_full_sft.common import digest, read, sha, write
from experiments.peft_replication import native_generation as native
from . import MASKS, ROWS, free_data, free_results, free_run
from .test_examples import Tokenizer


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        rows = [dict(prompt="P", id=i, target="0", metadata={"string": "01"}) for i in range(ROWS)]
        task = "binary_alternation"
        parts = free_data.plan(self.tok, task, rows)
        sequences = [[[2, 0] for _ in part.index] for part in parts]
        layouts = [dict(native.layout(p.signature, len(p.ids[0]), p.index, 2), physical_calls=192)
                   for p in parts]
        self.packet = dict(sequences=sequences, layouts=layouts, stats=dict(seconds=2.))
        spec = dict(task=task, budget=16000, batch=50, cap=12, ids_sha256="ids")
        items = free_data.reconstruct(self.tok, task, rows, parts, sequences)
        spec["checkpoints"] = [dict(rows_sha256=digest(items)) for _ in range(2)]
        refs = {m: dict(primary=items, replay=deepcopy(items)) for m in ("0000", "1111")}
        self.panel = free_run.Panel(self.tok, spec, rows, parts, refs)

    def test_cli_selects_multiple_immutable_cells_and_masks(self):
        args = free_run.arguments(["--budget", "16000", "128000", "--task", "binary_matrix",
                                   "isomorphic_strings", "--mask", "0011", "1100", "--verify"])
        self.assertEqual(args.mask, ["0011", "1100"])
        self.assertEqual(args.budget, [16000, 128000])
        self.assertEqual(set(free_run.arguments([]).mask), set(MASKS))
        self.assertEqual(tuple(free_run.arguments([]).mask[:2]), ("0000", "1111"))
        ordered = free_run.arguments(["--mask", "1010", "1111", "0000"]).mask
        self.assertEqual(list(ordered), ["0000", "1111", "1010"])
        with redirect_stderr(io.StringIO()):
            for case in (["--task", "other"], ["--mask", "101"], ["--budget", "1000"],
                         ["--verify", "--check-inputs"]):
                with self.assertRaises(SystemExit):
                    free_run.arguments(case)

    def test_token_only_change_detected_separately_from_scoring_or_stop(self):
        self.panel.refs["0000"]["replay"][19]["token_ids"] = [2, 2]
        _, report = free_run.analyze(self.panel, "0000", self.packet)
        self.assertFalse(report["differences"]["primary"])
        changed, = report["differences"]["replay"]
        self.assertEqual(changed["index"], 19)
        self.assertEqual(changed["fields"], ["token_ids"])

    def test_layout_matters_even_when_text_is_unchanged(self):
        self.packet["layouts"][4]["kv_length"] += 1
        with self.assertRaisesRegex(ValueError, "layout"):
            free_run.analyze(self.panel, "0010", self.packet)

    def folder(self):
        if not os.environ.get("OS_ROOT"):
            self.skipTest("local output root required")
        root = Path(os.environ["OS_ROOT"]) / "switch-generation"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name) / "16000/binary_alternation"

    def test_interrupted_raw_recovers_and_completed_mask_never_runs_twice(self):
        path = self.folder()
        free_results.save_raw(path, "0000", self.panel.spec, self.packet)
        with self.assertRaises(FileNotFoundError):
            free_run.process(path, self.panel, "0000", None)
        for _ in range(2):
            free_run.process(path, self.panel, "0000", lambda _: self.fail("repeated generation"))
        free_run.process(path, self.panel, "0000", None)
        self.assertEqual(read(path / "mask-0000.json")["status"], "passed")

    def test_verify_recomputes_scores_from_tokens_even_if_file_hash_was_updated(self):
        path = self.folder()
        for mask in ("0000", "1111"):
            free_run.process(path, self.panel, mask, lambda _: self.packet)
        free_run.process(path, self.panel, "0001", lambda _: self.packet)
        file = path / "mask-0001.npz"
        with np.load(file, allow_pickle=False) as raw:
            values = dict(raw)
        values["correct"][0] = False
        np.savez_compressed(file, **values)
        receipt = path / "mask-0001.json"
        write(receipt, dict(read(receipt), array_sha256=sha(file)))
        with self.assertRaisesRegex(ValueError, "scores"):
            free_run.process(path, self.panel, "0001", None)

    def test_custom_masks_need_both_valid_endpoints_even_with_warm_cache(self):
        for endpoint in ("0000", "1111"):
            for problem in ("missing", "raw_only", "wrong_spec", "changed_tokens", "changed_report"):
                with self.subTest(endpoint=endpoint, problem=problem):
                    path = self.folder()
                    for mask in ("0000", "1111", "1100"):
                        free_run.process(path, self.panel, mask, lambda _: self.packet)
                    receipt = path / f"mask-{endpoint}.json"
                    raw = path / f"mask-{endpoint}.json.gz"
                    meta = read(receipt)
                    if problem in ("missing", "raw_only"):
                        receipt.unlink()
                        (path / f"mask-{endpoint}.npz").unlink()
                        if problem == "missing":
                            raw.unlink()
                    elif problem == "wrong_spec":
                        write(receipt, dict(meta, spec=dict(meta["spec"], budget=128000)))
                    elif problem == "changed_tokens":
                        raw.write_bytes(raw.read_bytes() + b"changed")
                    else:
                        write(receipt, dict(meta, report=dict(meta["report"], correct=0)))
                    with self.assertRaises(ValueError):
                        free_run.process(path, self.panel, "0011", lambda _: self.fail("bypassed endpoints"))
                    with self.assertRaises(ValueError):
                        free_run.process(path, self.panel, "1100", None)

    def test_validated_endpoints_are_replayed_only_once_per_cell(self):
        from unittest.mock import patch
        path = self.folder()
        for mask in ("0000", "1111"):
            free_run.process(path, self.panel, mask, lambda _: self.packet)
        cold = free_run.Panel(self.tok, self.panel.spec, self.panel.rows, self.panel.parts, self.panel.refs)
        with patch.object(free_run, "analyze", wraps=free_run.analyze) as analyze:
            for mask in ("0011", "1100"):
                free_run.process(path, cold, mask, lambda _: self.packet)
                free_run.process(path, cold, mask, None)
        for endpoint in ("0000", "1111"):
            self.assertEqual(sum(c.args[1] == endpoint for c in analyze.call_args_list), 1)

    def test_bad_endpoint_saves_all_sequences_and_blocks_later_generation(self):
        path = self.folder()
        self.packet["sequences"][3][0] = [3, 0]
        with self.assertRaisesRegex(ValueError, "endpoint"):
            free_run.process(path, self.panel, "1111", lambda _: self.packet)
        receipt = read(path / "mask-1111.json")
        self.assertEqual(receipt["status"], "mismatch")
        for kind in ("primary", "replay"):
            changes, = receipt["report"]["differences"][kind]
            self.assertEqual(changes["index"], 150)
            self.assertEqual(set(changes["fields"]), {"token_ids", "prediction", "correct"})
        self.assertEqual(free_results.raw(path, "1111", self.panel.spec), self.packet)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            free_run.process(path, self.panel, "0011", lambda _: self.fail("ignored bad endpoint"))
        with self.assertRaisesRegex(ValueError, "endpoint"):
            free_run.process(path, self.panel, "1111", None)


if __name__ == "__main__":
    unittest.main()

import os
from pathlib import Path
import unittest

import numpy as np

from . import BUDGETS, TASKS, archive, examples, free_data
from .test_examples import Tokenizer


SOURCE = Path(os.environ.get("WORK", Path.home() / "looplm-scaling")) / "source"


class FreeDataTests(unittest.TestCase):
    def test_batching_uses_only_prompts_and_stable_length_sort(self):
        rows = [dict(prompt="P" * (1 + j % 3)) for j in range(256)]
        parts = free_data.plan(Tokenizer(), "isomorphic_strings", rows)
        self.assertEqual([len(x.index) for x in parts], [50] * 5 + [6])
        expected = sorted(range(256), key=lambda i: len(rows[i]["prompt"]))
        self.assertEqual([i for p in parts for i in p.index], expected)
        for part in parts:
            for i, ids, mask in zip(part.index, part.ids, part.attention, strict=True):
                n = len(rows[i]["prompt"])
                self.assertEqual(ids[-n-1:], [0] + [1] * n)
                self.assertEqual(mask, [0] * (len(ids) - n - 1) + [1] * (n + 1))
        with self.assertRaisesRegex(ValueError, "task"):
            free_data.plan(Tokenizer(), "other", rows)
        rows[4]["prompt"] = "P" * 2048
        with self.assertRaisesRegex(ValueError, "prefix"):
            free_data.plan(Tokenizer(), "isomorphic_strings", rows)

    def test_matrix_accuracy_uses_only_exact_dimensions_and_nonnegative_integers(self):
        row = {"target": "1 0\n0 1", "metadata": {"matrix": [[1, 0], [0, 1]], "num_rotations": 0}}
        texts = ["1 0\n0 1", "[[1,1],[0,1]]", "1 0 1", "1 0\n0 -1", "[[true,0],[0,1]]"]
        saved = [dict(prediction=t, finish_reason="stop", generated_tokens=9) for t in texts]
        out = free_data.metrics("rotate_matrix", [row] * 5, saved)
        self.assertEqual(out["correct"].tolist(), [True, False, False, False, False])
        self.assertEqual(out["aligned"].tolist(), [True, True, False, False, False])
        self.assertEqual(out["n_elements"].tolist(), [4] * 5)
        self.assertEqual(out["element_correct"].tolist(), [4, 3, -1, -1, -1])
        np.testing.assert_allclose(out["element_fraction"], [1, .75, np.nan, np.nan, np.nan])
        with self.assertRaisesRegex(ValueError, "target"):
            free_data.metrics("rotate_matrix", [dict(row, target="0 1\n1 0")], saved[:1])

    def test_binary_labels_include_invalid_outputs_and_cap_stops(self):
        rows = [{"target": str(same), "metadata": {"words": ["xx", "yy" if same else "yz"]}}
                for same in (True, False, False, True)]
        texts = [" True\n", "False", "True", "1"]
        saved = [dict(prediction=t, finish_reason="length" if i == 2 else "stop", generated_tokens=12)
                 for i, t in enumerate(texts)]
        out = free_data.metrics("isomorphic_strings", rows, saved)
        self.assertEqual(out["gold"].tolist(), [1, 0, 0, 1])
        self.assertEqual(out["choice"].tolist(), [1, 0, 1, -1])
        self.assertEqual(out["format_valid"].tolist(), [True, True, True, False])
        self.assertEqual(out["correct"].tolist(), [True, True, False, False])
        self.assertEqual(out["stop"].tolist(), [True, True, False, True])

    def test_reconstruct_removes_only_padding_after_eos_and_validates_batch_width(self):
        rows = [dict(prompt="P", id=i, target="0", metadata={"string": "01"}) for i in range(256)]
        parts = free_data.plan(Tokenizer(), "binary_alternation", rows)
        sequences = [[[2, 0, 0] if k else [8, 3, 0] for k in part.index] for part in parts]
        for seq in sequences[1:]:
            for row in seq:
                row.pop()
        items = free_data.reconstruct(Tokenizer(), "binary_alternation", rows, parts, sequences)
        self.assertEqual(items[0]["token_ids"], [8, 3, 0])
        self.assertEqual(items[1]["token_ids"], [2, 0])
        self.assertTrue(items[1]["correct"])
        sequences[0][1][-1] = 3
        with self.assertRaisesRegex(ValueError, "padding"):
            free_data.reconstruct(Tokenizer(), "binary_alternation", rows, parts, sequences)
        sequences[0][1][-1] = 0
        sequences[0][0] = [2, 0, 0]
        with self.assertRaisesRegex(ValueError, "termination"):
            free_data.reconstruct(Tokenizer(), "binary_alternation", rows, parts, sequences)

    @unittest.skipUnless((SOURCE / "series/transfer.sha256").is_file(), "local handoff unavailable")
    def test_all_historical_primary_and_replay_answers_are_sealed_and_rescored(self):
        from transformers import AutoTokenizer
        from experiments.peft_replication import native_generation as native
        from . import free_results, free_run

        tok = AutoTokenizer.from_pretrained(SOURCE / "ouro", local_files_only=True)
        for task in TASKS:
            rows, ids = examples.dev(SOURCE, task)
            parts = free_data.plan(tok, task, rows)
            for budget in BUDGETS:
                pair = archive.checkpoints(SOURCE, budget, task, ids)
                for mask, stage in zip(free_results.ENDPOINTS, pair, strict=True):
                    refs = free_data.history(SOURCE, tok, task, budget, stage, rows, parts)
                    self.assertEqual(set(refs), {"primary", "replay"})
                    self.assertEqual(refs["primary"], refs["replay"])
                    self.assertEqual(len(refs["primary"]), 256)
                    spec = dict(task=task, budget=budget, cap=free_data.EVAL_TOKENS[task], batch=50)
                    panel = free_run.Panel(tok, spec, rows, parts, {mask: refs})
                    blocks, layouts = [], []
                    for part in parts:
                        tokens = [refs["primary"][i]["token_ids"] for i in part.index]
                        steps = max(map(len, tokens))
                        blocks.append([ids + [0] * (steps - len(ids)) for ids in tokens])
                        layout = native.layout(part.signature, len(part.ids[0]), part.index, steps)
                        layouts.append(dict(layout, physical_calls=steps * 96))
                    scores, report = free_run.analyze(panel, mask, dict(sequences=blocks, layouts=layouts, stats={}))
                    self.assertEqual(report["rows_sha256"], stage["rows_sha256"])
                    self.assertEqual(report["differences"], dict(primary=[], replay=[]))
                    free_results.validate(scores, spec)
                    np.testing.assert_array_equal(scores["correct"], [r["correct"] for r in refs["primary"]])


if __name__ == "__main__":
    unittest.main()

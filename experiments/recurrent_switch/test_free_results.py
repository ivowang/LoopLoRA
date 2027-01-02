import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.ouro_crg_full_sft.common import digest, read, write
from . import MASKS, ROWS, free_results as results


def classification(i):
    gold = np.arange(ROWS) % 2
    choice = np.where(np.arange(ROWS) < i, 1 - gold, gold)
    return dict(index=np.arange(ROWS), choice=choice, gold=gold, correct=choice == gold,
                format_valid=np.ones(ROWS, bool), stop=np.ones(ROWS, bool),
                generated_tokens=np.full(ROWS, 2))


def spec(task="isomorphic_strings"):
    return dict(task=task, budget=16000, cap=12, batch=50, ids_sha256="same-id-order",
                checkpoints=[dict(rows_sha256=digest(m)) for m in ("0000", "1111")])


class ValidationTests(unittest.TestCase):
    def test_wrong_choice_code_or_invalid_length_cannot_pass(self):
        for key, value, error in (("choice", 2, "choice"), ("generated_tokens", 0, "length"),
                                  ("stop", False, "length"), ("index", 2, "index")):
            data = classification(0)
            data[key][0] = value
            with self.assertRaisesRegex(ValueError, error):
                results.validate(data, spec())

    def test_matrix_nan_is_reserved_for_unaligned_answers(self):
        data = classification(0)
        del data["choice"], data["gold"]
        data.update(aligned=np.ones(ROWS, bool), n_elements=np.full(ROWS, 4),
                    element_correct=np.full(ROWS, 4), element_fraction=np.ones(ROWS))
        matrix = dict(spec("binary_matrix"), cap=160)
        results.validate(data, matrix)
        for key in ("correct", "format_valid", "aligned"):
            data[key][0] = False
        data["element_correct"][0] = -1
        with self.assertRaisesRegex(ValueError, "element"):
            results.validate(data, matrix)
        data["element_fraction"][0] = np.nan
        results.validate(data, matrix)
        data["element_correct"][1] = 3
        with self.assertRaisesRegex(ValueError, "element"):
            results.validate(data, matrix)


@unittest.skipUnless(os.environ.get("OS_ROOT"), "local output root required")
class LocalFiles(unittest.TestCase):
    def setUp(self):
        root = Path(os.environ["OS_ROOT"]) / "switch-generation"
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "16000/isomorphic_strings"

    def save(self, mask, mismatch=False):
        data = classification(int(mask, 2))
        diffs = dict(primary=[], replay=[]) if mask in ("0000", "1111") else {}
        if mismatch:
            diffs["primary"].append(dict(index=2, fields=["token_ids"]))
        results.save_raw(self.folder, mask, spec(), {"sequences": [[2, 0]]})
        results.seal(self.folder, mask, spec(), data, dict(differences=diffs, rows_sha256=digest(mask)))

    def test_read_cell_stacks_in_binary_order_and_preserves_static_labels(self):
        for mask in reversed(MASKS):
            self.save(mask)
        out = results.read_cell(self.folder)
        self.assertEqual(out["correct"].shape, (ROWS, 16))
        np.testing.assert_array_equal(out["gold"], np.arange(ROWS) % 2)
        np.testing.assert_array_equal(out["correct"].sum(0), ROWS - np.arange(16))

    def test_failed_endpoint_retains_raw_and_receipt_and_cannot_be_overwritten(self):
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.save("0000", mismatch=True)
        receipt = read(self.folder / "mask-0000.json")
        self.assertEqual(receipt["status"], "mismatch")
        self.assertTrue(receipt["report"]["differences"]["primary"])
        self.assertEqual(results.raw(self.folder, "0000", spec())["sequences"], [[2, 0]])
        with self.assertRaisesRegex(ValueError, "endpoint"):
            results.load_mask(self.folder, "0000", spec())
        with self.assertRaisesRegex(ValueError, "existing"):
            self.save("0000")

    def test_missing_mask_changes_to_tokens_or_cross_cell_receipts_fail(self):
        self.save("0000")
        with self.assertRaises(FileNotFoundError):
            results.read_cell(self.folder)
        with self.assertRaisesRegex(ValueError, "spec"):
            results.load_mask(self.folder, "0000", dict(spec(), budget=128000))
        path = self.folder / "mask-0000.json.gz"
        path.write_bytes(path.read_bytes() + b"tampered")
        with self.assertRaisesRegex(ValueError, "hash"):
            results.load_mask(self.folder, "0000", spec())

    def test_endpoint_needs_two_real_lists_and_correct_historical_row_hash(self):
        for mask in ("0000", "1111"):
            self.save(mask)
            file = self.folder / f"mask-{mask}.json"
            meta = read(file)
            for invalid in (dict(primary=None, replay=0), dict(primary=[], replay=""), []):
                write(file, dict(meta, report=dict(meta["report"], differences=invalid)))
                with self.assertRaisesRegex(ValueError, "endpoint"):
                    results.load_mask(self.folder, mask, spec())
            other = "1111" if mask == "0000" else "0000"
            write(file, dict(meta, report=dict(meta["report"], rows_sha256=digest(other))))
            with self.assertRaisesRegex(ValueError, "endpoint"):
                results.load_mask(self.folder, mask, spec())


if __name__ == "__main__":
    unittest.main()

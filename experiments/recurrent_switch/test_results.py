from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.ouro_crg_full_sft.common import read, write
from . import BATCH, CHUNK, MASKS, ROWS, results


class ResultTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name) / "16000/binary_matrix"
        self.spec = dict(task="binary_matrix", budget=16000, ids_sha256="ids", masks=list(MASKS),
                         code="version-one", batch=BATCH)
        self.order = np.random.default_rng(101).permutation(ROWS)

    def data(self, chunk):
        index = self.order[chunk * CHUNK:(chunk + 1) * CHUNK]
        value = -index[:, None].astype(float) - np.arange(16)[None, :]
        n = np.ones(CHUNK, dtype=int)
        return dict(index=index, n_answer=3*n, n_digit=2*n, n_syntax=n,
                    answer_logp=value, target_logp=value, eos_logp=value,
                    digit_logp=value, syntax_logp=value)

    def save_all(self):
        for j in range(4):
            results.save_chunk(self.dest, j, self.spec, self.data(j), dict(seconds=1.))

    def test_restore_full_original_row_order_with_numeric_masks_unchanged(self):
        self.save_all()
        out = results.read_cell(self.dest)
        np.testing.assert_array_equal(out["index"], np.arange(ROWS))
        np.testing.assert_array_equal(out["answer_logp"][:, 12], -np.arange(ROWS)-12)
        self.assertFalse(any(v.dtype.hasobject for v in out.values()))

    def test_mismatched_source_or_indices_cannot_resume(self):
        self.save_all()
        with self.assertRaisesRegex(ValueError, "spec"):
            results.load_chunk(self.dest, 2, dict(self.spec, code="different"))
        with self.assertRaisesRegex(ValueError, "index"):
            results.load_chunk(self.dest, 0, self.spec, self.data(1)["index"])
        with self.assertRaisesRegex(ValueError, "existing"):
            results.save_chunk(self.dest, 0, self.spec, self.data(0), dict(seconds=1.))

    def test_missing_or_duplicated_chunk_cannot_be_assembled(self):
        for j in range(3):
            results.save_chunk(self.dest, j, self.spec, self.data(j), {})
        with self.assertRaises(FileNotFoundError):
            results.read_cell(self.dest)
        results.save_chunk(self.dest, 3, self.spec, self.data(1), {})
        with self.assertRaisesRegex(ValueError, "order"):
            results.read_cell(self.dest)

    def test_modified_array_or_missing_null_check_is_rejected(self):
        self.save_all()
        file = self.dest / "chunk-3.npz"
        file.write_bytes(file.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "hash"):
            results.read_cell(self.dest)
        meta = self.dest / "chunk-0.json"
        write(meta, dict(read(meta), null_rows=0))
        with self.assertRaisesRegex(ValueError, "parity"):
            results.read_cell(self.dest)

    def test_nonfinite_values_and_inconsistent_splits_are_rejected(self):
        for invalid in (np.nan, np.inf, 1.):
            data = self.data(0)
            data["answer_logp"][0, 0] = invalid
            with self.assertRaisesRegex(ValueError, "logp"):
                results.validate(data, self.spec)
        data = self.data(0)
        data["syntax_logp"] = data["syntax_logp"] - 1
        with self.assertRaisesRegex(ValueError, "split"):
            results.validate(data, self.spec)
        data = self.data(0)
        data["n_answer"][0] += 1
        with self.assertRaisesRegex(ValueError, "count"):
            results.validate(data, self.spec)

    def test_choice_accuracy_and_ties_are_recomputed(self):
        data = self.data(0)
        for key in ("digit_logp", "syntax_logp", "n_digit", "n_syntax"):
            del data[key]
        data["n_answer"][:] = 1
        margin = np.zeros((CHUNK, len(MASKS)))
        data.update(margin=margin, choice_correct=margin > 0, choice_tie=margin == 0)
        spec = dict(self.spec, task="isomorphic_strings")
        results.validate(data, spec)
        data["choice_correct"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "choice"):
            results.validate(data, spec)


if __name__ == "__main__":
    unittest.main()

from contextlib import redirect_stderr
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import BATCH, CHUNK, MASKS, ROWS, examples, run
from .test_examples import Tokenizer
from .test_intervention import Trace


class RunTests(unittest.TestCase):
    def setUp(self):
        self.items = [examples.prepare(Tokenizer(), "binary_alternation",
                                       dict(prompt="P" * (11 - j % 11), target="0"))
                      for j in range(ROWS)]

    def test_only_locked_cells_can_be_requested(self):
        args = run.arguments(["--task", "rotate_matrix", "--budget", "256000", "--chunk", "2"])
        self.assertEqual((args.task, args.budget, args.chunk), ("rotate_matrix", 256000, 2))
        with redirect_stderr(io.StringIO()):
            for invalid in (["--task", "other"], ["--budget", "64000"], ["--chunk", "4"],
                            ["--verify", "--check-inputs"]):
                with self.assertRaises(SystemExit):
                    run.arguments(invalid)

    def test_unrelated_analysis_code_does_not_invalidate_inference_receipts(self):
        from tempfile import NamedTemporaryFile
        expected = run.code_id()
        with NamedTemporaryFile(dir=Path(__file__).parent, suffix=".py"):
            self.assertEqual(run.code_id(), expected)

    def test_batches_are_sorted_and_every_index_occurs_once(self):
        parts = run.partition(self.items)
        self.assertEqual(parts.shape, (4, CHUNK))
        flat = parts.flatten()
        self.assertEqual(flat.tolist(), sorted(range(ROWS), key=lambda j: len(self.items[j].encoded.ids)))
        with self.assertRaisesRegex(ValueError, "row"):
            run.partition(self.items[:-1])

    def test_measure_once_and_skip_verified_chunks_on_resume(self):
        backend = Trace()
        original = tuple(getattr(t.parent, t.attribute) for t in backend.targets())
        arms = [deepcopy(original) for _ in range(3)]
        for i, group in enumerate(arms):
            for module in group:
                module.weight.fill_(float(i == 1))
        spec = dict(task="binary_alternation", budget=16000, masks=list(MASKS), batch=BATCH)
        ix = run.partition(self.items)[3]
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            dest = Path(folder) / "16000/binary_alternation"
            def measure():
                return run.measure(backend, arms, self.items, ix, "cpu")
            run.process(dest, 3, spec, ix, measure)
            self.assertEqual(len(backend.layers[0].calls), 19 * 4 * (CHUNK // BATCH))
            run.process(dest, 3, spec, ix, lambda: self.fail("recomputed a verified chunk"))
            run.process(dest, 3, spec, ix, None)
            with self.assertRaises(FileNotFoundError):
                run.process(dest, 0, spec, run.partition(self.items)[0], None)
            with np.load(dest / "chunk-3.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["index"], ix)
                self.assertEqual(data["answer_logp"].shape, (CHUNK, len(MASKS)))


if __name__ == "__main__":
    unittest.main()

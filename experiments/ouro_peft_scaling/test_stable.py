"""Force non-convergence on selected batch members, without altering training data."""

from unittest import TestCase

import torch

from looplora.fisher import _principal_rows
from .stable import principal, svd_rows


class StableSketch(TestCase):
    def test_unmodified_path(self):
        x = torch.randn(4, 48, 256, generator=torch.Generator().manual_seed(7))
        out = principal(_principal_rows, x, 24, lambda *_: self.fail("Unexpected recovery"))
        self.assertTrue(torch.equal(out, _principal_rows(x, 24)))

    def test_only_reported_matrices_fall_back(self):
        x = torch.randn(6, 72, 256, generator=torch.Generator().manual_seed(11))
        original = x.clone()
        expected = _principal_rows(x, 24)
        events = []

        def fail_twice(rows, rank):
            if len(events) < 2:
                i = (4, 1)[len(events)]
                raise torch.linalg.LinAlgError(f"linalg.eigh: (Batch element {i}): failed")
            return _principal_rows(rows, rank)

        actual = principal(fail_twice, x, 24, lambda a, b, m: events.append(m))
        self.assertTrue(torch.equal(x, original))
        self.assertEqual([m["index"] for m in events], [4, 1])
        for i in (0, 2, 3, 5):
            self.assertTrue(torch.equal(expected[i], actual[i]))
        for i in (4, 1):
            _, left = torch.linalg.eigh(x[i].double() @ x[i].double().T)
            ref = left[:, -24:].T @ x[i].double()
            y = actual[i].double()
            torch.testing.assert_close(y.T @ y, ref.T @ ref, atol=5e-6, rtol=5e-6)

    def test_degenerate_and_invalid(self):
        zeros = torch.zeros(48, 64)
        y, meta = svd_rows(zeros, 24)
        self.assertFalse(torch.count_nonzero(y))
        self.assertEqual(meta["retained"], 0)
        tiny = torch.full((48, 64), 1e-23)
        y, _ = svd_rows(tiny, 24)
        torch.testing.assert_close(y.double().T @ y.double(), tiny.double().T @ tiny.double(),
                                   rtol=1e-6, atol=0)
        zeros[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            svd_rows(zeros, 24)

    def test_never_masks_other_failures(self):
        def other(*args):
            raise torch.linalg.LinAlgError("other failure")

        with self.assertRaisesRegex(torch.linalg.LinAlgError, "other failure"):
            principal(other, torch.zeros(2, 48, 64), 24, self.fail)

    def test_saved_covariance_and_error(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from .stable import save
        from .weights import check_svd

        with TemporaryDirectory() as tmp:
            f = Path(tmp)/"example.pt"
            x = torch.randn(72, 2048, generator=torch.Generator().manual_seed(41))
            y, entry = svd_rows(x, 24)
            entry.update(rank=24, shape=list(x.shape), sha256=save(f, dict(input=x, output=y)),
                         input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
            self.assertLess(check_svd(f, entry)["relative_squared_error_gap"], 1e-8)
            # Permuting coordinates keeps the captured trace, but generally
            # destroys optimality of the reconstructed covariance.
            entry["sha256"] = save(f, dict(input=x, output=y.roll(1, dims=-1)))
            with self.assertRaisesRegex(ValueError, "Suboptimal"):
                check_svd(f, entry)

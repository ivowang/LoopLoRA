"""Use small CPU fixtures to distinguish exact replay from a one-ULP change."""
import pytest
import torch

from . import fallback_threads as probe


def capture(folder):
    matrix = torch.diag(torch.tensor([3., 2., 1.]))
    kept, _ = probe.svd_rows(matrix, 2)
    path = folder / "capture.pt"
    torch.save(dict(matrix=matrix, kept=kept), path)
    return dict(file=path.name, sha256=probe.sha(path), rank=2, index=1, call=2,
                input_sha256=probe.checksum(matrix), output_sha256=probe.checksum(kept))


def test_thread_probe_reports_neighbor(tmp_path, monkeypatch):
    entry = capture(tmp_path)
    exact = probe.measure(tmp_path, entry)
    assert exact["output_sha256"] == entry["output_sha256"]
    assert exact["unequal"] == 0 and exact["mismatch"] == []
    solve = probe.svd_rows

    def neighbor(matrix, rank):
        kept, stats = solve(matrix, rank)
        kept[0, 0] = torch.nextafter(kept[0, 0], torch.tensor(0.))
        return kept, stats

    monkeypatch.setattr(probe, "svd_rows", neighbor)
    changed = probe.measure(tmp_path, entry)
    assert changed["output_sha256"] != entry["output_sha256"]
    assert changed["unequal"] == 1 and changed["entries"] == 6
    assert changed["max_abs"] > 0 and changed["relative_frobenius"] > 0
    first, = changed["mismatch"]
    assert first["neighbor"] and first["row"] == first["column"] == 0


@pytest.mark.parametrize("key", ["sha256", "input_sha256", "output_sha256"])
def test_thread_probe_rejects_detached_capture(tmp_path, key):
    entry = capture(tmp_path)
    entry[key] = "0" * 64
    with pytest.raises(ValueError, match="Changed"):
        probe.measure(tmp_path, entry)


@pytest.mark.parametrize("omp,mkl,effective", [(1, 3, 3), (3, 2, 2), (3, 3, 1), (2, 2, 2)])
def test_reference_thread_setup(monkeypatch, omp, mkl, effective):
    monkeypatch.setenv("OMP_NUM_THREADS", str(omp))
    monkeypatch.setenv("MKL_NUM_THREADS", str(mkl))
    monkeypatch.setattr(torch, "get_num_threads", lambda: effective)
    with pytest.raises(ValueError, match="Use the original"):
        probe.run("ouro-trace", "cl256", 7)

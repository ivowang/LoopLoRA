"""An archive-only call has no bias kernels to validate. An actual measurement must still run them."""

from contextlib import contextmanager
from importlib import import_module
from types import SimpleNamespace

import pytest


def test_routes_read_only_resume_raises_on_damaged_receipt_without_entering_runtime(monkeypatch, tmp_path):
    dispatch = import_module("experiments.cross-loop-prediction-seed11.route_jobs")
    r = dispatch.routes
    pair = SimpleNamespace(model="inkling", bench="trace", i=5)
    (tmp_path / "route.json").touch()
    monkeypatch.setattr(r, "destination", lambda _: tmp_path)
    monkeypatch.setattr(r.resolution, "original", lambda _: ({"flags": [True] * 4}, None, None, None, None))
    called = []
    monkeypatch.setattr(r, "verify", lambda pair, _: called.append(pair.i))
    monkeypatch.setattr(r.worker, "runtime", lambda _: pytest.fail("Verification used the model"))
    dispatch.execute([pair])
    assert called == [5]

    def reject(*args):
        raise ValueError("hash mismatch")

    monkeypatch.setattr(r, "verify", reject)
    with pytest.raises(ValueError, match="hash mismatch"):
        dispatch.execute([pair])


def test_routes_partial_replay_lazily_shares_one_guarded_runtime(monkeypatch, tmp_path):
    dispatch = import_module("experiments.cross-loop-prediction-seed11.route_jobs")
    r = dispatch.routes
    for i in (1, 2, 3):
        (tmp_path / str(i)).mkdir()
    (tmp_path / "1" / "route.json").touch()
    seq = []

    @contextmanager
    def runtime(model):
        assert model == "inkling"
        seq.append("begin")
        yield SimpleNamespace(model=SimpleNamespace(eval=lambda: seq.append("eval"))), {}
        seq.append("guard")
        raise ValueError("guard still enforced")

    monkeypatch.setattr(r, "destination", lambda p: tmp_path / str(p.i))
    monkeypatch.setattr(r.worker, "runtime", runtime)
    monkeypatch.setattr(r.worker, "Checkpoints", lambda be: "gpu")
    monkeypatch.setattr(r, "study", lambda state, pair: seq.append((pair.i, state)))
    pairs = [SimpleNamespace(model="inkling", bench="trace", i=i) for i in (1, 2, 3)]
    with pytest.raises(ValueError, match="guard still enforced"):
        dispatch.execute(pairs)
    assert seq == [(1, None), "begin", "eval", (2, "gpu"), (3, "gpu"), "guard"]


def test_launcher_serializes_the_check_and_model_start_for_the_same_switch(monkeypatch, tmp_path):
    dispatch = import_module("experiments.cross-loop-prediction-seed11.route_jobs")
    r = dispatch.routes
    monkeypatch.setattr(r, "destination", lambda _: tmp_path)
    monkeypatch.setattr(
        r.worker, "runtime", lambda _: pytest.fail("Concurrent launch should not load Inkling")
    )
    with r.lease(tmp_path / "launch.lock") as own, pytest.raises(RuntimeError, match="already"):
        assert own
        dispatch.execute([SimpleNamespace(model="inkling", bench="trace", i=5)])

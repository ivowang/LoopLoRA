from importlib import import_module
from unittest.mock import patch

import pytest

z = import_module("experiments.cross-loop-prediction-seed11.resolution_decode")


def test_recheck_has_a_new_zero_and_only_measured_amplitudes(tmp_path):
    js = tmp_path / "tf-paired.json"
    js.write_text("test")
    sig = dict(flags=[True] * 4, anchor="anchor")
    originals = (sig, None, None, None, None)
    with patch.object(
        z.r,
        "verify",
        return_value=(
            dict(matches=[dict(alpha=x, fold=i) for i, x in enumerate([0.0, 2.0**-31, 0.0002, None])]),
            {},
        ),
    ) as verify:
        x = z.identity(tmp_path, "zero", originals, ("evidence", "engine"))
        assert x["alphas"] == [0.0] * 4
        verify.assert_not_called()
        y = z.identity(tmp_path, "paired", originals, ("evidence", "engine"))
        assert y["alphas"] == [0.0, 2.0**-31, 0.0002, None]
        assert x["original"] == sig == y["original"]
        assert x["curve"] is None and y["curve"] == z.inp.sha(js)
        with pytest.raises(ValueError):
            z.identity(tmp_path, "unsupported", originals, ("evidence", "engine"))


def test_no_inference_without_reproduction_checks(tmp_path):
    from json import dumps

    old = dict(flags=[True] * 4, anchor="anchor")
    proof = dict(identity=old, anchor={"0": "ref"}, zero_exact=True, repeat_exact=1 / 32, probes="weights")

    def check():
        z.check(tmp_path, old, {"0": "ref"}, "weights")

    with pytest.raises(FileNotFoundError):
        check()
    f = tmp_path / "check.json"
    f.write_text(dumps(proof))
    check()
    for key in proof:
        f.write_text(dumps(proof | {key: None}))
        with pytest.raises(ValueError):
            check()


def test_interrupted_switches_cannot_mix_processes(tmp_path):
    sig = {"zero": {"params": 11}}
    (tmp_path / "predictions").mkdir()
    (tmp_path / "gen-zero.json").write_text("unfinished")
    assert not z.finished(tmp_path, sig)
    fresh = z.fresh(tmp_path)
    assert fresh.parent == tmp_path and (tmp_path / "gen-zero.json").read_text() == "unfinished"
    assert not (fresh / "gen-zero.json").exists()
    files = ["gen-zero.json", "half-zero.json"]
    for f in files:
        (fresh / f).write_text(f)
    z.finish(tmp_path, fresh, sig)
    assert z.finished(tmp_path, sig) == fresh
    with pytest.raises(ValueError):
        z.finished(tmp_path, {"zero": {}})
    (fresh / "half-zero.json").write_text("changed")
    with pytest.raises(ValueError):
        z.finished(tmp_path, sig)


def test_engine_reuse_checks_graded_settings(monkeypatch):
    from types import SimpleNamespace

    cfg = SimpleNamespace(**{k: 3 for k in z.SETTINGS})
    stub = SimpleNamespace(config=cfg)
    monkeypatch.setattr(z.inp, "config", lambda *a: SimpleNamespace(**{k: 3 for k in z.SETTINGS}))
    pair = SimpleNamespace(model="inkling", bench="crg")
    z.check_config(stub, pair)
    stub.config.max_new_tokens = 24
    with pytest.raises(ValueError):
        z.check_config(stub, pair)

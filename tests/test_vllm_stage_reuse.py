from importlib import import_module
from types import SimpleNamespace

import pytest

from looplora.run import Config, write_json


reuse = import_module("experiments.trace-native-ce-seed11.vllm_stage_reuse")
dispatch = import_module("experiments.trace-native-ce-seed11.dispatch_vllm")


def test_reuse_requires_identical_archived_answers_and_scores():
    expected = {"FOMC": {"score": 0.5, "predictions_sha256": "reference", "seconds": 16.0}}
    observed = {"FOMC": expected["FOMC"] | {"seconds": 11.0}}

    reuse.verify_reuse(expected, observed, stage=2)

    with pytest.raises(ValueError, match="stage 2.*FOMC"):
        reuse.verify_reuse(expected, {"FOMC": observed["FOMC"] | {"predictions_sha256": "changed"}}, stage=2)
    with pytest.raises(ValueError, match="stage 2.*FOMC"):
        reuse.verify_reuse(expected, {"FOMC": observed["FOMC"] | {"score": 0.4}}, stage=2)
    with pytest.raises(ValueError, match="stage 2.*FOMC"):
        reuse.verify_reuse(expected, {}, stage=2)


def test_request_batch_probe_counts_changed_answers_and_restores_settings(tmp_path, monkeypatch):
    task = "string_manipulation"
    settings = Config(manifest=str(tmp_path / "manifest.json"), run_dir=str(tmp_path), order="test",
                      model="inkling", train_depth=3, eval_batch=64, vllm_max_num_seqs=128)
    prompts = [{"id": "1"}, {"id": "2"}]
    write_json(tmp_path / f"{task}.json", [{"prediction": value, "finish_reason": "stop"} for value in ("A", "B")])
    monkeypatch.setattr(reuse, "evaluation_records", lambda *_: prompts)
    run = SimpleNamespace(config=settings, manifest=tmp_path, plans={2: {3: [task]}}, predictions=lambda *_: tmp_path)
    engine = SimpleNamespace(config=settings)
    engine.predict_details = lambda *_: (["A", "B" if engine.config.eval_batch == 64 else "C"], ["stop", "stop"])

    result = reuse.probe_batches(engine, run, 2, task)

    assert engine.config is settings
    assert result["batches"]["64"]["matches"] == [2, 2]
    assert result["batches"]["128"]["matches"] == [1, 1]
    assert result["batches"]["64"]["exact_parity"]
    assert not result["batches"]["128"]["exact_parity"]


def test_stage_range_stops_at_missing_or_already_evaluated_checkpoint():
    ready = SimpleNamespace(complete=lambda: False, missing_inputs=lambda: ())
    missing = SimpleNamespace(complete=lambda: False, missing_inputs=lambda: ("stage-3.pt",))
    complete = SimpleNamespace(complete=lambda: True, missing_inputs=lambda: ())

    assert dispatch.ready_stages({1: ready, 2: ready, 3: missing, 4: ready}, 1, 4) == [ready, ready]
    assert dispatch.ready_stages({1: ready, 2: complete, 3: ready}, 1, 4) == [ready]


def test_inkling_trace_reuse_uses_the_native_trace_study(tmp_path):
    config = Config(manifest=str(tmp_path / "manifest.json"), run_dir=str(tmp_path), order="order1", model="inkling")
    trace = import_module("experiments.trace-native-ce-seed11.inkling")

    study, worker_env, extra = dispatch.study_for(config, "trace")

    assert study is trace
    assert worker_env(2)["CUDA_VISIBLE_DEVICES"] == "2"
    assert extra["LOOPLORA_INKLING_SNAPSHOT"] == str(trace.BASE.MODEL_SNAPSHOT)

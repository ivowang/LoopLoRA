from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from looplora.run import Config, write_json


reuse = import_module("experiments.trace-native-ce-seed11.vllm_stage_reuse")
dispatch = import_module("experiments.trace-native-ce-seed11.dispatch_vllm")


@pytest.mark.parametrize("model,bench", [("ouro", "trace"), ("inkling", "trace"), ("inkling", "crg")])
@pytest.mark.parametrize("arm", ["hide-prompt", "coda-prompt"])
def test_grouped_prompts_use_the_sealed_native_range_command(tmp_path, model, bench, arm):
    study, _, _ = dispatch.study_for(SimpleNamespace(model=model), bench)
    directory = tmp_path / bench / arm
    jobs = [j for j in study.planned_jobs(tmp_path)
            if j.log.parent == directory and j.log.stem in {"eval-2", "eval-3", "eval-4"}]
    command = dispatch.prompt_command(jobs, directory / "config.json", 2, 4)
    assert tuple(command[1:4]) == ("-m", "looplora.prompt_evaluation", "evaluate")
    assert command[command.index("--first") + 1] == "2"
    assert command[command.index("--last") + 1] == "4"
    assert Path(command[command.index("--queries") + 1]) == directory.parent / "frozen-queries.pt"
    with pytest.raises(ValueError):
        dispatch.prompt_command(jobs[::2], directory / "config.json", 2, 4)
    with pytest.raises(ValueError):
        dispatch.prompt_command(jobs, directory / "other.json", 2, 4)
    with pytest.raises(ValueError):
        dispatch.prompt_command(list(reversed(jobs)), directory / "config.json", 2, 4)


def test_prompt_range_requires_the_correct_two_stage_terminal_preflight():
    config = SimpleNamespace(model="inkling", train_depth=3)
    tasks = ["a", "b"]
    common = {"method": "hide-prompt", "length": 32, "training": {
        "model": "inkling", "train_depth": 3, "eval_split": "dev", "stage_limit": 2,
        "eval_backend": "vllm", "auxiliary_depth_weight": 0.}}
    result = {"meta": {"order": tasks, "config": common, "source_sha256": "sealed"},
              "scores": {s: {"3": {k: {"count": 2} for k in tasks}} for s in ("1", "2")}}
    dispatch.verify_prompt_proof(result, config, "hide-prompt", 32, "sealed", tasks)
    for name, length, sha, order in [("coda-prompt", 32, "sealed", tasks),
                                     ("hide-prompt", 16, "sealed", tasks),
                                     ("hide-prompt", 32, "stale", tasks),
                                     ("hide-prompt", 32, "sealed", list(reversed(tasks)))]:
        with pytest.raises(ValueError):
            dispatch.verify_prompt_proof(result, config, name, length, sha, order)
    common["training"]["auxiliary_depth_weight"] = .2
    with pytest.raises(ValueError):
        dispatch.verify_prompt_proof(result, config, "hide-prompt", 32, "sealed", tasks)
    common["training"]["auxiliary_depth_weight"] = 0.
    del result["scores"]["2"]["3"]["a"]
    with pytest.raises(ValueError):
        dispatch.verify_prompt_proof(result, config, "hide-prompt", 32, "sealed", tasks)


def test_grouped_evaluation_rejects_interrupted_or_mixed_storage(tmp_path):
    path = tmp_path / "frozen-storage.json"
    dispatch.verify_storage(tmp_path, "config", [1, 2], None)
    started = {"config_sha256": "config", "gpu": 0, "status": "started"}
    write_json(path, started)
    with pytest.raises(ValueError):
        dispatch.verify_storage(tmp_path, "config", [1, 2], lambda _: ())
    with pytest.raises(ValueError):
        dispatch.verify_storage(tmp_path, "config", [1, 2], lambda _: (0, 1))
    dispatch.verify_storage(tmp_path, "config", [1, 2], lambda _: (0,))
    with pytest.raises(ValueError):
        dispatch.verify_storage(tmp_path, "changed", [1, 2], lambda _: (0,))
    outputs = {}
    for stage in (1, 2):
        file = tmp_path / f"stage-{stage}.pt"
        file.write_bytes(bytes([stage]))
        outputs[file.name] = dispatch.dataset_hash(file)
    write_json(path, started | {"status": "complete", "outputs": outputs})
    dispatch.verify_storage(tmp_path, "config", [1, 2], lambda _: ())
    (tmp_path / "stage-2.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        dispatch.verify_storage(tmp_path, "config", [1, 2], lambda _: ())


def test_evaluation_handles_the_last_writer_exiting_between_sidecar_and_lease_reads(tmp_path):
    path = tmp_path / "frozen-storage.json"
    started = {"config_sha256": "config", "gpu": 2, "status": "started"}
    write_json(path, started)
    file = tmp_path / "stage-1.pt"
    file.write_bytes(b"stage")

    def finished(lease):
        assert lease == tmp_path / "train.gpu.lock"
        write_json(path, started | {"status": "complete", "outputs": {file.name: dispatch.dataset_hash(file)}})
        return ()

    dispatch.verify_storage(tmp_path, "config", [1], finished)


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

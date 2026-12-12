from importlib import import_module
from types import SimpleNamespace

from looplora import run


def test_crg_evaluation_preserves_binary_scores_and_raw_predictions(tmp_path, monkeypatch):
    task = "base_conversion"
    task_dir = tmp_path / task
    task_dir.mkdir()
    (task_dir / "test.jsonl").write_text(
        '{"id":"one","prompt":"example one","target":"1"}\n'
        '{"id":"two","prompt":"example two","target":"10"}\n', encoding="utf-8")
    monkeypatch.setattr(run, "score_crg_example", lambda task, text, row: (text.isdigit(), text == row["target"]))
    config = run.Config(str(tmp_path / "manifest.json"), str(tmp_path), "algorithmic", panel_cap=0)
    sidecars = tmp_path / "predictions"
    scores = run.evaluate_scores(config, tmp_path / "manifest.json", {4: [task]},
                                 lambda *_: (["1", "text"], ["stop", "length"]), prediction_dir=sidecars)
    score = scores["4"][task]
    assert (score["score"], score["count"], score["format_valid"], score["correct"]) == (0.5, 2, 1, 1)
    path = sidecars / f"{task}.json"
    assert score["predictions_sha256"] == run.dataset_hash(path)
    assert run.json.loads(path.read_text()) == [
        {"id": "one", "prediction": "1", "finish_reason": "stop", "format_valid": True, "correct": True},
        {"id": "two", "prediction": "text", "finish_reason": "length", "format_valid": False, "correct": False},
    ]


def test_crg_vllm_prediction_keeps_finish_reason(monkeypatch):
    from looplora import vllm_backend

    class Engine:
        def generate(self, rows, params, use_tqdm):
            return [SimpleNamespace(prompt_token_ids=row["prompt_token_ids"],
                                    outputs=[SimpleNamespace(token_ids=[3], finish_reason="stop")]) for row in rows]

    model = vllm_backend.VLLMBackend.__new__(vllm_backend.VLLMBackend)
    model.config = SimpleNamespace(max_new_tokens=0, max_length=2048)
    model.depth = 4
    model.tokenizer = SimpleNamespace(decode=lambda ids, **_: "1")
    model.sampling_params = lambda **kw: kw
    model.engine = Engine()
    monkeypatch.setattr(vllm_backend, "prompt_ids", lambda *_: [9])
    inputs = [{"prompt": "example"}]
    assert model.predict(inputs, 4, "base_conversion") == ["1"]
    assert model.predict_details(inputs, 4, "base_conversion") == (["1"], ["stop"])


def test_crg_recipes_restore_best_spectral_rank_and_share_readout(tmp_path):
    study = import_module("experiments.crg-algorithmic-seed11.runner")
    configs = study.recipes(tmp_path, tmp_path / "manifest.json", tmp_path / "cache")
    assert set(configs) == {"looplora", "inflora", "o_lora", "sd_lora"}
    assert {name: config.rank for name, config in configs.items()} == {
        "looplora": 32, "inflora": 8, "o_lora": 8, "sd_lora": 8,
    }
    assert configs["looplora"].spectral_fisher_depths == (2, 4)
    assert configs["looplora"].strength == .1
    for config in configs.values():
        config.validate()
        assert config.depths == (4,) and config.train_depth == 4 and config.auxiliary_depth_weight == 0
        assert config.order == "algorithmic" and config.seed == 11
        assert config.epochs == 3 and config.train_cap == 1600 and config.effective_batch == 16
        assert config.eval_backend == "vllm" and config.full_task_grid and config.panel_cap == 0


def test_crg_scheduler_waits_for_complete_task_grids(tmp_path):
    from looplora.crg_scoring import CRG_TASKS

    study = import_module("experiments.crg-algorithmic-seed11.runner")
    checks, dev, formal = study.planned_jobs(tmp_path)
    evaluations = [job for job in formal if isinstance(job, study.Evaluation)]
    assert len(checks) == 4 and len(dev) == 21 and len(evaluations) == 20
    assert len({path for job in evaluations for path in job.outputs}) == 40
    assert all(len(job.checkpoints) == 2 and all(path.suffix == ".pt" for path in job.checkpoints)
               for job in evaluations)
    job = evaluations[0]
    job.outputs[0].parent.mkdir(parents=True)
    for path in job.outputs:
        run.write_json(path, {"4": {task: {} for task in CRG_TASKS[:-1]}})
    assert not job.complete()
    for path in job.outputs:
        run.write_json(path, {"4": {task: {} for task in CRG_TASKS}})
    assert job.complete()

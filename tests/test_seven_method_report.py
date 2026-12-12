from dataclasses import asdict, replace
from importlib import import_module
import json

import pytest

from looplora.deferred import _sample_identity
from looplora.metrics import summarize_run
from looplora.prompt_runtime import PromptConfig
from looplora.run import Config, dataset_hash, measured_score, signature_for_evaluation, write_json


def report():
    return import_module("experiments.trace-crg-seven-methods-seed11.report")


def test_stage_grid_requires_every_task_even_before_training():
    tasks = ["C-STANCE", "FOMC"]
    first = {"score": .4, "count": 2, "ids_sha256": "a" * 64}
    second = {"score": .7, "count": 3, "ids_sha256": "b" * 64}
    identities = {tasks[0]: (2, "a" * 64), tasks[1]: (3, "b" * 64)}
    complete = {"1": dict(zip(tasks, (first, second))), "2": dict(zip(tasks, (first, second)))}
    report().validate_grid(complete, identities, "TRACE test")

    incomplete = {"1": {tasks[0]: first}, "2": complete["2"]}
    with pytest.raises(ValueError, match="task coverage"):
        report().validate_grid(incomplete, identities, "TRACE test")
    with pytest.raises(ValueError, match="stage coverage"):
        report().validate_grid({"1": complete["1"]}, identities, "TRACE test")


@pytest.mark.parametrize("field, value, message", [
    ("score", float("nan"), "Nonfinite"),
    ("score", 1.01, "outside"),
    ("ids_sha256", "b" * 64, "sample IDs"),
    ("count", True, "sample count"),
])
def test_stage_grid_rejects_invalid_score_or_identity(field, value, message):
    point = {"score": .4, "count": 1, "ids_sha256": "a" * 64}
    point[field] = value
    with pytest.raises(ValueError, match=message):
        report().validate_grid({"1": {"Py150": point}}, {"Py150": (1, "a" * 64)}, "TRACE test")


def test_prediction_audit_checks_hash_ids_and_rescored_value(tmp_path):
    examples = [{"id": "0", "target": "bullish"}, {"id": "1", "target": "bearish"}]
    predictions = [{"id": "0", "prediction": "bullish", "finish_reason": "stop"},
                   {"id": "1", "prediction": "neutral", "finish_reason": "length"}]
    path = tmp_path / "FOMC.json"
    path.write_text(json.dumps(predictions), encoding="utf-8")
    point = measured_score("FOMC", examples, [row["prediction"] for row in predictions])
    point["predictions_sha256"] = dataset_hash(path)
    assert report().audit_predictions(path, "FOMC", examples, point) == point["predictions_sha256"]

    with pytest.raises(ValueError, match="Rescored"):
        report().audit_predictions(path, "FOMC", examples, point | {"score": 1.})
    with pytest.raises(ValueError, match="sample IDs"):
        report().audit_predictions(path, "FOMC", examples[::-1], point)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        report().audit_predictions(path, "FOMC", examples, point | {"predictions_sha256": "b" * 64})


def test_frozen_and_trained_evaluator_share_the_same_runtime():
    archived = {"backend": "vllm", "packages": {"vllm": {"version": "0.18.0"}}, "source_sha256": "a" * 64}
    current = archived | {"source_sha256": "b" * 64}
    report().verify_evaluator(current, archived, "test")
    with pytest.raises(ValueError, match="evaluator identity"):
        report().verify_evaluator(current | {"packages": {"vllm": {"version": "0.18.1"}}}, archived, "test")


def test_continual_metrics_use_the_shared_frozen_row():
    tasks = ["C-STANCE", "FOMC"]
    counts, ids_sha = _sample_identity([{"id": "sample0"}])

    def row(scores):
        return {task: {"score": score, "count": counts, "ids_sha256": ids_sha}
                for task, score in zip(tasks, scores, strict=True)}

    frozen = row([.1, .2])
    scores = {"1": row([.7, .3]), "2": row([.5, .8])}
    result = report().metrics(scores, frozen, tasks)
    assert result["average"] == pytest.approx(.65)
    assert result["immediate"] == pytest.approx(.75)
    assert result["bwt"] == pytest.approx(-.2)
    assert result["bwt_trace"] == pytest.approx(-.1)
    assert result["forward_transfer"] == pytest.approx(.1)


@pytest.fixture
def prompt_run(tmp_path):
    tasks = ["C-STANCE", "FOMC"]
    directory = tmp_path / "coda-prompt"
    directory.mkdir()
    (directory / "evaluation").mkdir()
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"orders": {"order1": tasks}})
    frozen_path = tmp_path / "frozen-reference.json"
    training = Config(manifest=str(manifest), run_dir=str(directory), order="order1", method="lora",
                      depths=(4,), train_cap=2, epochs=1, auxiliary_depth_weight=.2, eval_batch=128,
                      panel_cap=0, eval_backend="vllm", full_task_grid=True, deferred_evaluation=True,
                      calibration_cap=2, frozen_reference=str(frozen_path))
    config = asdict(PromptConfig(training, "coda-prompt", .002))
    write_json(directory / "config.json", config)
    config = json.loads((directory / "config.json").read_bytes())
    digest = dataset_hash(manifest)
    source = "a" * 64
    config_meta = {"source_sha256": source, "manifest_sha256": digest, "config": config, "order": tasks}
    evaluator = {"backend": "vllm", "packages": {"vllm": {"version": "0.18.0"}}, "source_sha256": source}
    query_cache = tmp_path / "frozen-queries.pt"
    query_cache.write_bytes(b"frozen query features")
    examples, frozen_scores = {}, {}
    for task in tasks:
        examples[task] = [{"id": task + "/0", "target": "A"}]
        frozen_scores[task] = measured_score(task, examples[task], ["B"])
    frozen = {"meta": {"evaluation": signature_for_evaluation(replace(training, eval_batch=64), digest),
                       "evaluator": evaluator | {"source_sha256": "b" * 64}},
              "scores": {"0": {"4": frozen_scores}}}
    write_json(frozen_path, frozen)
    benchmark = {"name": "trace", "order_name": "order1", "order": tasks, "train_cap": 2, "epochs": 1,
                 "auxiliary_depth_weight": .2, "manifest_sha256": digest, "frozen": frozen,
                 "frozen_sha256": dataset_hash(frozen_path), "history": {}, "examples": examples,
                 "identities": {task: _sample_identity(rows) for task, rows in examples.items()},
                 "samples": {task: {"train_count": 2} for task in tasks}}
    steps, scores = {}, dict(frozen["scores"])
    for stage, task in enumerate(tasks, 1):
        step = {"task": task, "train_examples": 2, "updates": 1, "tokens": 2,
                "trainable_parameters": 8, "adapter_state_tensor_bytes": 16}
        steps[str(stage)] = step
        checkpoint_path = directory / f"stage-{stage}.pt"
        checkpoint_path.write_bytes(f"checkpoint stage {stage}".encode())
        row = {}
        for target in tasks:
            path = directory / "predictions" / f"stage-{stage}" / f"{target}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, [{"id": examples[target][0]["id"], "prediction": "A", "finish_reason": "stop"}])
            row[target] = measured_score(target, examples[target], ["A"]) | {"predictions_sha256": dataset_hash(path)}
        scores[str(stage)] = {"4": row}
        write_json(directory / "evaluation" / f"stage-{stage}.json", {
            "stage": stage, "depth": 4, "source_sha256": source, "manifest_sha256": digest,
            "config_sha256": dataset_hash(directory / "config.json"), "query_cache_sha256": dataset_hash(query_cache),
            "checkpoint_sha256": dataset_hash(checkpoint_path),
            "evaluator": evaluator | {"input_mode": "soft_prompt_embeddings", "max_model_len": 2080}, "scores": row,
        })
    write_json(directory / "training.json", {"done": len(tasks), "meta": config_meta, "steps": steps})
    write_json(directory / "results.json", {"meta": config_meta, "steps": steps, "scores": scores,
                                            "summary": summarize_run(scores, tasks, [4], 4)})
    return directory, benchmark, query_cache


def test_prompt_report_validates_embedding_runtime_and_finalized_scores(prompt_run):
    directory, benchmark, query_cache = prompt_run
    observed = report().read_prompt(directory, "coda-prompt", benchmark)
    assert observed["metrics"]["average"] == 1
    assert observed["artifacts"]["query_cache_sha256"] == dataset_hash(query_cache)
    assert set(observed["artifacts"]["checkpoints"]) == {"1", "2"}
    assert "results.json" in observed["artifacts"]["files_sha256"]


def test_prompt_report_rejects_an_unbound_query_cache(prompt_run):
    directory, benchmark, query_cache = prompt_run
    query_cache.write_bytes(b"different frozen query features")
    with pytest.raises(ValueError, match="query cache"):
        report().read_prompt(directory, "coda-prompt", benchmark)

from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import json

import pytest


TASKS = [
    "base_conversion", "binary_alternation", "binary_matrix", "caesar_cipher", "cryptarithm",
    "isomorphic_strings", "jugs", "rotate_matrix", "string_manipulation", "ab",
]
METHODS = {"looplora": "looplora_spectral", "o_lora": "o_lora", "sd_lora": "sd_lora", "inflora": "inflora"}


def _report():
    return import_module("experiments.crg-algorithmic-seed11.report")


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":")).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _ids_sha256(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def study(tmp_path, monkeypatch):
    from looplora.metrics import summarize_run
    from looplora.reproduce import saved_settings
    from looplora.run import Config, signature_for_evaluation

    ids = {task: [f"{task}/{index}" for index in range(10)] for task in TASKS}
    manifest_path = tmp_path / "data" / "manifest.json"
    digests = {}
    for task, sample_ids in ids.items():
        path = manifest_path.parent / task / "test.jsonl"
        path.parent.mkdir(parents=True)
        raw = "".join(json.dumps({"id": sample_id}) + "\n" for sample_id in sample_ids).encode()
        path.write_bytes(raw)
        digests[task] = sha256(raw).hexdigest()

    def synthetic_score(task, text, row):
        assert row["id"] in ids[task]
        return text in ("right", "wrong"), text == "right"

    monkeypatch.setattr("looplora.crg_scoring.score_crg_example", synthetic_score)
    manifest_sha = _write(manifest_path, {
        "suite": "crg",
        "orders": {"algorithmic": TASKS},
        "tasks": {task: {"splits": {
            "train": {"count": 4},
            "test": {"count": 10, "ids_sha256": _ids_sha256(ids[task]), "sha256": digests[task]},
        }} for task in TASKS},
    })
    shared = dict(manifest=str(manifest_path), order="algorithmic", depths=(4,), primary_depths=(4,),
                  panel_cap=0, deferred_evaluation=True, full_task_grid=True, effective_batch=2,
                  epochs=3, eval_backend="vllm", frozen_reference=str(tmp_path / "frozen-reference.json"))
    protocol = signature_for_evaluation(Config(run_dir="frozen", **shared), manifest_sha)
    evaluator = {"backend": "vllm"}

    def score_row(directory, stage, shift=0):
        scores = {}
        for index, task in enumerate(TASKS, start=1):
            if stage == 0:
                correct = 2
            elif stage == index:
                correct = 7 + shift
            elif stage == 10:
                correct = 5 + shift
            elif stage == index - 1:
                correct = 3
            else:
                correct = 4
            path = directory / "predictions" / f"stage-{stage}-depth-4" / f"{task}.json"
            predictions_sha = _write(path, [
                {"id": sample_id, "prediction": "right" if row < correct else "wrong" if row < 8 else "invalid",
                 "finish_reason": "stop" if row < 9 else "length",
                 "format_valid": row < 8, "correct": row < correct}
                for row, sample_id in enumerate(ids[task])
            ])
            scores[task] = {"score": correct / 10, "count": 10, "ids_sha256": _ids_sha256(ids[task]),
                            "correct": correct, "format_valid": 8, "predictions_sha256": predictions_sha}
        return {"4": scores}

    frozen = score_row(tmp_path, 0)
    _write(tmp_path / "frozen-reference.json", {
        "meta": {"evaluation": protocol, "evaluator": evaluator}, "scores": {"0": frozen},
    })
    for directory_name, method in METHODS.items():
        directory = tmp_path / "train" / "algorithmic" / directory_name
        config = Config(run_dir=str(directory), method=method, rank=32 if directory_name == "looplora" else 8,
                        continuation="zero" if directory_name == "looplora" else "last", **shared)
        _write(directory / "config.json", asdict(config))
        meta = {"config": saved_settings(config), "evaluation": protocol, "order": TASKS}
        steps, scores = {}, {"0": frozen}
        for stage, task in enumerate(TASKS, start=1):
            stage_key = str(stage)
            scores[stage_key] = score_row(directory, stage, shift=int(directory_name == "o_lora"))
            checkpoint_sha = sha256(f"{method}/{stage}".encode()).hexdigest()
            _write(directory / f"evaluation-{stage}-depth-4.json", scores[stage_key] | {"_meta": {
                "config": meta["config"], "evaluation": protocol, "evaluator": evaluator,
                "stage": stage, "depth": 4, "checkpoint_sha256": checkpoint_sha,
            }})
            step = {"task": task, "updates": 6, "tokens": 36, "padded_tokens": 108, "train_examples": 4,
                    "seconds": 2.0, "trainable_parameters": 30 + stage, "adapter_state_tensor_bytes": 200 * stage,
                    "peak_bytes": 1024, "epochs": [{"epoch": n, "target_tokens": 12} for n in range(1, 4)]}
            if method == "looplora_spectral":
                step["calibration"] = {"tokens": 12, "seconds": 1.0, "tokens_by_depth": {"2": 12, "4": 12}}
            if method == "inflora":
                step["inflora"] = {"initialize_tokens": 10, "initialize_seconds": 0.5,
                                   "memory_tokens": 10, "memory_seconds": 0.5, "min_rank": 8, "max_rank": 8}
            steps[stage_key] = step
        _write(directory / "training.json", {"meta": meta, "done": 10, "steps": steps, "scores": {"0": frozen}})
        _write(directory / "results.json", {"meta": meta | {"evaluator": evaluator}, "steps": steps,
                                            "scores": scores, "summary": summarize_run(scores, TASKS, [4], 4)})
    return tmp_path


def test_report_audits_all_stages_and_recomputes_crg_metrics(study):
    summary = _report().build_report(study)
    assert summary["order"] == TASKS
    assert summary["coverage"] == {
        "methods": 4, "stages_per_method": 10, "trained_shards": 40, "score_cells": 410, "generations": 4100,
    }
    assert summary["frozen"]["metrics"]["pass_at_1_macro"] == pytest.approx(.2)
    assert set(summary["methods"]) == METHODS.keys()
    run = summary["methods"]["looplora"]
    expected = {"final_macro": .52, "immediate": .7, "tlg": .41, "bwt": -.2, "fwt": .1,
                "format_valid_macro": .8, "format_valid_count": 80}
    assert {metric: run["metrics"][metric] for metric in expected} == pytest.approx(expected)
    assert summary["methods"]["o_lora"]["metrics"]["final_macro"] == pytest.approx(.62)
    assert set(run["matrix"]) == {str(stage) for stage in range(1, 11)}
    point = run["matrix"]["1"][TASKS[0]]
    assert point["finish_reasons"] == {"stop": 9, "length": 1}
    assert (study / point["predictions_path"]).is_file()
    assert run["training"]["1"]["example_exposures"] == 12
    assert run["training"]["1"]["calibration"]["tokens_by_depth"] == {"2": 12, "4": 12}
    assert run["training"]["10"]["adapter_state_tensor_bytes"] == 2000
    assert _read(study / "report" / "summary.json") == summary
    markdown = (study / "report" / "summary.md").read_text()
    assert "TLG" in markdown and "FWT" in markdown
    assert "Frozen stage 0" in markdown and "Target tokens" in markdown and "Calibration s" in markdown
    assert markdown.count("10 · ab |") == 4


def test_report_rejects_a_partial_stage_grid(study):
    path = study / "train/algorithmic/sd_lora/evaluation-4-depth-4.json"
    shard = _read(path)
    del shard["4"][TASKS[-1]]
    _write(path, shard)
    with pytest.raises(ValueError, match="task coverage"):
        _report().summarize(study)


def test_report_rejects_score_sample_ids_that_disagree_with_manifest(study):
    path = study / "train/algorithmic/inflora/evaluation-2-depth-4.json"
    shard = _read(path)
    shard["4"][TASKS[2]]["ids_sha256"] = "b" * 64
    _write(path, shard)
    with pytest.raises(ValueError, match="sample IDs"):
        _report().summarize(study)


def test_report_checks_raw_prediction_sha256(study):
    path = study / "predictions" / "stage-0-depth-4" / f"{TASKS[2]}.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        _report().summarize(study)


def test_report_rescores_raw_text_even_when_outcomes_and_digest_agree(study):
    task = TASKS[0]
    path = study / "predictions" / "stage-0-depth-4" / f"{task}.json"
    rows = _read(path)
    rows[0]["prediction"] = "invalid"
    reference = study / "frozen-reference.json"
    scores = _read(reference)
    scores["scores"]["0"]["4"][task]["predictions_sha256"] = _write(path, rows)
    _write(reference, scores)
    with pytest.raises(ValueError, match="Rescored CRG outcomes"):
        _report().summarize(study)


def test_report_checks_prediction_rows_against_manifest_even_with_matching_checksum(study):
    directory = study / "train/algorithmic/looplora"
    path = directory / "predictions" / "stage-1-depth-4" / f"{TASKS[0]}.json"
    records = _read(path)
    records[0]["id"] = "unrelated-id"
    digest = _write(path, records)
    shard_path = directory / "evaluation-1-depth-4.json"
    shard = _read(shard_path)
    shard["4"][TASKS[0]]["predictions_sha256"] = digest
    _write(shard_path, shard)
    with pytest.raises(ValueError, match="sample IDs"):
        _report().summarize(study)


def test_swanlab_records_crg_counts_and_continual_metrics(study):
    from experiments import swanlab_tracking

    directory = study / "train/algorithmic/looplora"
    points, done = swanlab_tracking.collect(study, directory, TASKS, (4,), benchmark="crg")
    assert done
    frozen = next(point for point in points if (point.stream, point.step) == ("depth_4", 0))
    assert frozen.values["eval/depth_4/pass_at_1_correct"] == 20
    assert frozen.values["eval/depth_4/format_valid_count"] == 80
    assert frozen.values["eval/depth_4/format_valid_macro"] == pytest.approx(80)
    final = next(point for point in points if point.stream == "final")
    assert final.values["final/pass_at_1_macro"] == pytest.approx(52)
    assert final.values["final/tlg"] == pytest.approx(41)
    assert final.values["final/fwt"] == pytest.approx(10)
    assert "final/trace_macro" not in final.values

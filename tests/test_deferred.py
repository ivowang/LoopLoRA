from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch

from looplora.backends import load_backend
from looplora.run import Config, configuration_settings, dataset_hash, eval_plan, evaluate
from looplora.run import run, signature_for_evaluation, write_json, write_weights
from looplora.training import AdapterBank, METHODS


@pytest.fixture
def completed_training(tmp_path):
    order = ["C-STANCE", "FOMC"]
    for task in order:
        data = tmp_path / task
        data.mkdir()
        rows = [{"id": f"{task}-x", "prompt": "one", "target": "x"},
                {"id": f"{task}-y", "prompt": "two", "target": "y"}]
        (data / "test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"orders": {"order1": order}})
    root = tmp_path / "run"
    root.mkdir()
    reference = tmp_path / "frozen.json"
    config = Config(str(manifest), str(root), "order1", model="toy", method="sd_lora", train_depth=4,
                    depths=(2, 4), primary_depths=(4,), rank=2, max_length=24, max_new_tokens=1,
                    eval_batch=2, panel_cap=1, device="cpu", dtype="float32",
                    frozen_reference=str(reference), deferred_evaluation=True)
    settings = json.loads(json.dumps(configuration_settings(config)))
    protocol = signature_for_evaluation(config, dataset_hash(manifest))
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life)
    frozen = evaluate(bank, config, manifest, eval_plan(config, order, 0), fold=False)
    write_json(reference, {"meta": {"evaluation": protocol}, "scores": {"0": frozen}})
    meta = {"config": settings, "evaluation": protocol, "order": order}
    steps = {}
    for stage, task in enumerate(order, start=1):
        bank.start_task(config.rank)
        with torch.no_grad():
            bank.parts()[0].branches[-1].c.fill_(0.1 * stage)
        bank.finish_task()
        steps[str(stage)] = {"task": task, "updates": stage}
        write_weights(root / f"stage-{stage}.pt", dict(config=settings, evaluation=protocol, done=stage,
                                                         bank=bank.export(), scores={}, steps=steps))
    write_json(root / "training.json", dict(meta=meta, done=len(order), scores={}, steps=steps))
    return config, root


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_archived_checkpoints_replay_in_a_relocated_run(completed_training, tmp_path):
    from looplora.deferred import evaluate_depth, finalize

    original, archive = completed_training
    root = tmp_path / "relocated"
    root.mkdir()
    config = replace(original, run_dir=str(root))
    training = _read(archive / "training.json")
    original_settings = training["meta"]["config"]
    stages = {str(i): {"file": f"stage-{i}.pt", "sha256": dataset_hash(archive / f"stage-{i}.pt")}
              for i in (1, 2)}
    descriptor = {"directory": str(archive), "config": original_settings, "stages": stages}
    write_json(root / "replay.json", descriptor)
    training["meta"]["config"] = json.loads(json.dumps(configuration_settings(config)))
    write_json(root / "training.json", training)
    with pytest.raises(ValueError, match="Archived configuration"):
        evaluate_depth(replace(config, eval_seed=333), 2)

    evaluate_depth(config, 2)
    evaluate_depth(config, 4)
    assert finalize(config)["summary"]["2"]["depth_comparison"] == "panel"
    assert not list(root.glob("*.pt"))
    assert not (archive / "evaluation-1-depth-2.json").exists()
    assert _read(root / "evaluation-1-depth-2.json")["_meta"]["checkpoint_sha256"] == stages["1"]["sha256"]
    descriptor["stages"]["1"]["sha256"] = "0" * 64
    write_json(root / "replay.json", descriptor)
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate_depth(config, 2)
    with pytest.raises(ValueError, match="SHA-256"):
        finalize(config)


def test_replay_expands_depths_with_the_original_checkpoint_protocol(completed_training, tmp_path):
    from looplora.deferred import evaluate_depth, finalize

    original, archive = completed_training
    root = tmp_path / "all-depths"
    root.mkdir()
    reference = root / "frozen.json"
    config = replace(original, run_dir=str(root), frozen_reference=str(reference),
                     depths=(2, 3, 4), primary_depths=(2, 3, 4), full_task_grid=True)
    training = _read(archive / "training.json")
    original_meta = training["meta"].copy()
    stages = {str(i): {"file": f"stage-{i}.pt", "sha256": dataset_hash(archive / f"stage-{i}.pt")}
              for i in (1, 2)}
    descriptor = {"directory": str(archive), "config": original_meta["config"], "stages": stages,
                  "evaluation": original_meta["evaluation"]}
    write_json(root / "replay.json", descriptor)
    manifest = Path(config.manifest)
    signature = signature_for_evaluation(config, dataset_hash(manifest))
    training["meta"].update(config=configuration_settings(config), evaluation=signature)
    write_json(root / "training.json", training)
    backend = load_backend("toy", "cpu", torch.float32)
    bank = AdapterBank(backend, METHODS[config.method], config.train_depth, config.half_life)
    scores = evaluate(bank, config, manifest, eval_plan(config, original_meta["order"], 0), fold=False)
    write_json(reference, {"meta": {"evaluation": signature}, "scores": {"0": scores}})

    for depth in config.depths:
        evaluate_depth(config, depth)
    final = finalize(config)
    assert final["meta"]["evaluation"] == signature
    for stage in final["scores"].values():
        assert stage.keys() == {"2", "3", "4"}
        assert {row["C-STANCE"]["ids_sha256"] for row in stage.values()} == {scores["2"]["C-STANCE"]["ids_sha256"]}
        assert stage["3"]["C-STANCE"]["count"] == 2
    assert _read(archive / "training.json")["meta"] == original_meta

    with pytest.raises(ValueError, match="Archived configuration"):
        evaluate_depth(replace(config, rank=4), 3)
    write_json(root / "replay.json", descriptor | {"evaluation": signature})
    with pytest.raises(ValueError, match="archived evaluation protocol"):
        evaluate_depth(config, 3)


def test_two_depths_resume_partial_scores_and_finalize_full_and_panel(completed_training, monkeypatch):
    from looplora.deferred import evaluate_depth, finalize, main

    config, root = completed_training
    evaluate_depth(config, 4, first_stage=1, last_stage=1)
    assert not (root / "evaluation-2-depth-4.json").exists()
    stage_one = root / "evaluation-1-depth-4.json"
    partial = _read(stage_one)
    partial["4"]["C-STANCE"]["seconds"] = 1234
    del partial["4"]["FOMC"]
    write_json(stage_one, partial)
    evaluate_depth(config, 4, first_stage=1, last_stage=1)
    evaluate_depth(config, 4, first_stage=2)
    assert _read(stage_one)["4"]["C-STANCE"]["seconds"] == 1234
    assert set(_read(stage_one)["4"]) == {"C-STANCE", "FOMC"}

    with pytest.raises(FileNotFoundError, match="evaluation-1-depth-2"):
        finalize(config)
    assert not (root / "results.json").exists()

    config_path = root / "config.json"
    write_json(config_path, asdict(config))
    monkeypatch.setattr("sys.argv", ["deferred", "evaluate", "--config", str(config_path), "--depth", "2"])
    main()
    monkeypatch.setattr("sys.argv", ["deferred", "finalize", "--config", str(config_path)])
    main()
    result = _read(root / "results.json")
    assert set(result["scores"]) == {"0", "1", "2"}
    assert set(result["steps"]) == {"1", "2"}
    assert result["scores"]["0"] == _read(Path(config.frozen_reference))["scores"]["0"]
    assert result["scores"]["2"]["4"]["C-STANCE"]["count"] == 2
    assert result["scores"]["2"]["2"]["C-STANCE"]["count"] == 1
    assert result["summary"]["2"]["depth_comparison"] == "panel"
    assert result["meta"]["evaluator"] == _read(stage_one)["_meta"]["evaluator"]


def test_resume_rejects_an_incompatible_journal_before_skipping_scores(completed_training):
    from looplora.deferred import evaluate_depth

    config, root = completed_training
    evaluate_depth(config, 2)
    journal = root / "evaluation-1-depth-2.json"
    payload = _read(journal)
    payload["_meta"]["evaluation"]["eval_seed"] = 0
    write_json(journal, payload)
    with pytest.raises(ValueError, match="protocol"):
        evaluate_depth(config, 2)


def test_finalizer_rejects_wrong_row_identity_even_when_the_count_matches(completed_training):
    from looplora.deferred import evaluate_depth, finalize

    config, root = completed_training
    evaluate_depth(config, 2)
    evaluate_depth(config, 4)
    journal = root / "evaluation-2-depth-4.json"
    payload = _read(journal)
    payload["4"]["FOMC"]["ids_sha256"] = "0" * 64
    write_json(journal, payload)
    with pytest.raises(ValueError, match="sample IDs.*FOMC"):
        finalize(config)
    assert not (root / "results.json").exists()


def test_finalize_and_resume_require_the_recorded_evaluator_identity(completed_training):
    from looplora.deferred import evaluate_depth, finalize

    config, root = completed_training
    evaluate_depth(config, 2)
    evaluate_depth(config, 4)
    journal = root / "evaluation-1-depth-2.json"
    payload = _read(journal)
    payload["_meta"]["evaluator"]["torch_version"] = "different"
    write_json(journal, payload)
    with pytest.raises(ValueError, match="evaluator identity"):
        evaluate_depth(config, 2)
    with pytest.raises(ValueError, match="evaluator identity"):
        finalize(config)


def test_evaluator_identity_covers_the_local_ouro_weights(tmp_path, monkeypatch):
    from looplora.deferred import _evaluator_identity

    monkeypatch.setenv("LOOPLORA_OURO_SNAPSHOT", str(tmp_path))
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    weights = tmp_path / "model.safetensors"
    config = Config("manifest.json", "run", "order1", model="ouro")
    weights.write_bytes(b"first weight blob")
    original = _evaluator_identity(config)
    assert original["hf_snapshot_weights_sha256"] == dataset_hash(weights)

    weights.write_bytes(b"another weight blob")
    changed = _evaluator_identity(config)
    assert changed["hf_snapshot_weights_sha256"] == dataset_hash(weights)
    assert changed["hf_snapshot_weights_sha256"] != original["hf_snapshot_weights_sha256"]
    assert changed["hf_snapshot_implementation_sha256"] == original["hf_snapshot_implementation_sha256"]


def test_manifest_checksum_detects_changes_with_the_same_ids(completed_training):
    from looplora.deferred import evaluate_depth, finalize

    config, _ = completed_training
    manifest_path = Path(config.manifest)
    split = manifest_path.parent / "C-STANCE" / "test.jsonl"
    manifest = _read(manifest_path)
    manifest["tasks"] = {"C-STANCE": {"splits": {"test": {"sha256": dataset_hash(split)}}}}
    write_json(manifest_path, manifest)
    split.write_text(split.read_text(encoding="utf-8").replace("one", "new prompt"), encoding="utf-8")

    with pytest.raises(ValueError, match="Split file differs from its manifest.*C-STANCE/test.jsonl"):
        evaluate_depth(config, 2)
    with pytest.raises(ValueError, match="Split file differs from its manifest.*C-STANCE/test.jsonl"):
        finalize(config)


def test_worker_reports_missing_stage_after_training_has_ended(completed_training):
    from looplora.deferred import evaluate_depth

    config, root = completed_training
    (root / "stage-1.pt").unlink()
    with pytest.raises(FileNotFoundError, match="stage-1.pt"):
        evaluate_depth(config, 2, poll_seconds=.01)


def test_worker_can_start_before_the_training_process_publishes_stages(completed_training, tmp_path):
    from looplora.deferred import evaluate_depth, finalize

    config, _ = completed_training
    root = tmp_path / "live-run"
    config = replace(config, run_dir=str(root))
    for task in ("C-STANCE", "FOMC"):
        directory = Path(config.manifest).parent / task
        (directory / "train.jsonl").write_bytes((directory / "test.jsonl").read_bytes())
    config_path, log_path = tmp_path / "live-config.json", tmp_path / "worker.log"
    write_json(config_path, asdict(config))
    with log_path.open("w", encoding="utf-8") as log:
        worker = subprocess.Popen([sys.executable, "-m", "looplora.deferred", "evaluate", "--config",
                                   str(config_path), "--depth", "4", "--poll-seconds", "0.01"],
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20
            while (worker.poll() is None and time.monotonic() < deadline and
                   "deferred_stage_waiting" not in log_path.read_text(encoding="utf-8")):
                time.sleep(.02)
            assert "deferred_stage_waiting" in log_path.read_text(encoding="utf-8")
            assert not (root / "stage-1.pt").exists()
            assert run(config)["done"] == 2
            assert worker.wait(timeout=20) == 0, log_path.read_text(encoding="utf-8")
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=10)

    evaluate_depth(config, 2)
    assert finalize(config)["summary"]["2"]["depth_comparison"] == "panel"

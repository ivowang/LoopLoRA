"""Janitors for stale, swapped or incomplete evaluation artifacts."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from looplora import run

PACKAGE = "experiments.fisher-paths-seed11"
audit = import_module(PACKAGE + ".audit")


def test_rescoring_rejects_panel_or_prediction_mismatch(tmp_path):
    path = tmp_path / "C-STANCE.json"
    records = [{"id": str(i), "target": str(i)} for i in range(5)]
    responses = [{"id": str(i), "prediction": str(i), "finish_reason": "stop"} for i in range(5)]
    run.write_json(path, responses)
    cfg = SimpleNamespace(panel_cap=2, eval_seed=3417)
    full = run.measured_score("C-STANCE", records, [str(i) for i in range(5)])
    indices = run.panel_indices(records, cfg.panel_cap, cfg.eval_seed)
    panel = run.measured_score("C-STANCE", [records[i] for i in indices], [str(i) for i in indices])
    cell = full | {"panel": panel, "predictions_sha256": run.dataset_hash(path)}
    assert audit.rescore(cfg, path, "C-STANCE", records, cell) == run.dataset_hash(path)
    with pytest.raises(ValueError):
        audit.rescore(cfg, path, "C-STANCE", records, cell | {"panel": panel | {"score": 0.4}})
    run.write_json(path, responses[::-1])
    with pytest.raises(ValueError):
        audit.rescore(cfg, path, "C-STANCE", records, cell | {"predictions_sha256": run.dataset_hash(path)})


def test_journal_requires_current_config_checkpoint_and_evaluator(tmp_path):
    cfg = SimpleNamespace(train_depth=3)
    head = dict(config={"model": "inkling"}, evaluation={"depths": [3]}, evaluator={"version": "engine"})
    cells = {"trial": {"score": 1.0}}
    path = tmp_path / "evaluation-1-depth-3.json"
    meta = head | {"stage": 1, "depth": 3, "checkpoint_sha256": "abc"}
    run.write_json(path, {"_meta": meta, "3": cells})
    audit.check_journal(cfg, path, 1, "abc", head, cells)
    for bad in (dict(checkpoint_sha256="wrong"), dict(depth=4), dict(config=None), dict(evaluator={})):
        run.write_json(path, {"_meta": meta | bad, "3": cells})
        with pytest.raises(ValueError):
            audit.check_journal(cfg, path, 1, "abc", head, cells)


def test_generation_dependency_graph_covers_every_snapshot():
    runner = audit.runner
    ev = import_module(PACKAGE + ".evaluation")
    work = []
    for key in runner.PRIORITY:
        model, bench, arm = key
        before = runner.task(runner.ROOT, *key, False, "train")
        blocks = ev.blocks(*key)
        assert [i for start, end in blocks for i in range(start, end + 1)] == list(
            range(1, len(runner.BASE.TASKS[bench]) + 1)
        )
        assert all((end == start) == ((model, bench) == runner.RENEW) for start, end in blocks)
        assert all(j.inputs == before.outputs and j.cards == 1 for j in blocks.values())
        assert ev.score_job(*key).inputs == tuple(item for j in blocks.values() for item in j.outputs)
        assert ev.score_job(*key).cards == 0
        assert ev.report(*key) in ev.score_job(*key).outputs
        work += [*blocks.values(), ev.score_job(*key)]
    assert len({j.log for j in work}) == len(work)


def test_published_comparison_configs_are_all_normalized_to_same_tasks():
    ev = import_module(PACKAGE + ".evaluation")
    for model in ("ouro", "inkling"):
        for bench in ("trace", "crg"):
            cfg = audit.runner.recipe(audit.runner.ROOT, model, bench, "multi-local")
            ref = ev.reference(model, bench, cfg)
            assert len(ref["order"]) == (8 if bench == "trace" else 10)
            with pytest.raises(ValueError):
                ev.reference(model, bench, audit.runner.replace(cfg, seed=22))


def test_reuse_cannot_omit_reference_rows():
    ev = import_module(PACKAGE + ".evaluation")
    reference = {
        "exact_parity": True,
        "differences": {},
        "model": "ouro",
        "depth": 4,
        "stages": [7, 8],
        "reference_journals_sha256": {},
        "predictions_compared": 15588,
        "evaluation": {},
        "evaluator": {},
    }
    cfg = SimpleNamespace(train_depth=4)
    session = SimpleNamespace(config=cfg, protocol={}, evaluator={})
    with pytest.raises(ValueError):
        ev.validate_proof(reference, "ouro", session, 7794)
    reference["reference_journals_sha256"] = {"7": "a", "8": "b"}
    ev.validate_proof(reference, "ouro", session, 7794)
    with pytest.raises(ValueError):
        ev.validate_proof(reference, "ouro", session, 7793)


def test_recheck_binds_every_record_to_disk_and_journal(tmp_path):
    ev = import_module(PACKAGE + ".evaluation")
    base = tmp_path / "predictions/stage-1-depth-4"
    base.mkdir(parents=True)
    cfg = SimpleNamespace(train_depth=4, run_dir=str(tmp_path))
    record = {"files": {}, "journals": {}, "checkpoints": {}, "rescored_predictions": {}}
    for key in ev.FILES:
        run.write_json(tmp_path / key, {"key": key})
        record["files"][key] = run.dataset_hash(tmp_path / key)
    stage = tmp_path / "stage-1.pt"
    stage.write_bytes(b"checkpoint")
    record["checkpoints"]["1"] = {"file": stage.name, "sha256": run.dataset_hash(stage), "bytes": 10}
    sample = base / "A.json"
    run.write_json(sample, ["tested"])
    record["rescored_predictions"][str(sample.relative_to(tmp_path))] = run.dataset_hash(sample)
    journal = tmp_path / "evaluation-1-depth-4.json"
    run.write_json(journal, ["complete"])
    record["journals"][journal.name] = run.dataset_hash(journal)
    matrix = {"1": {"A": {"predictions_sha256": run.dataset_hash(sample)}}}
    ev.check_files(cfg, ["A"], record, matrix)
    for key in record:
        with pytest.raises(ValueError):
            ev.check_files(cfg, ["A"], record | {key: {}}, matrix)
    with pytest.raises(ValueError):
        ev.check_files(cfg, ["A"], record, {"1": {"A": {"predictions_sha256": "wrong"}}})
    for path in (sample, stage, journal, tmp_path / "train.log"):
        old = path.read_bytes()
        path.write_bytes(old + b"!")
        with pytest.raises(ValueError):
            ev.check_files(cfg, ["A"], record, matrix)
        path.write_bytes(old)


def test_budget_replay_rejects_changed_penalty_or_spectrum(tmp_path, monkeypatch):
    ev = import_module(PACKAGE + ".evaluation")
    cfg = SimpleNamespace(run_dir=str(tmp_path), epochs=5)
    original = {"order": ["x"]}
    training = {"steps": {"1": {"mean_weighted_regularizer": 0.2}}}
    monkeypatch.setattr(ev.BASE.MAIN, "encoded_train_counts", lambda path: {"x": 12})
    monkeypatch.setattr(
        ev.BASE.MAIN, "training_budget", lambda *args, **kwargs: {"1": {"calibration": {"trace_sum": 17.0}}}
    )
    actual = {"1": {"calibration": {"trace_sum": 17.0}, "mean_weighted_regularizer": 0.2}}
    ev.recheck_budget(cfg, original, training, actual)
    for override in ({"mean_weighted_regularizer": 0.21}, {"calibration": {"trace_sum": 18.0}}):
        with pytest.raises(ValueError):
            ev.recheck_budget(cfg, original, training, {"1": actual["1"] | override})

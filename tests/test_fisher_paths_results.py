"""Reconstruct published results independently of checkpoints, including old reference scores."""

from copy import deepcopy
from importlib import import_module

import pytest

pkg = "experiments.fisher-paths-seed11"
results = import_module(pkg + ".results")


@pytest.mark.parametrize("model,bench", results.GROUPS)
def test_existing_arms_rebuild_published_budgets_and_scores(model, bench):
    for arm in results.ARCHIVED:
        data = results.existing(model, bench, arm)
        metrics = results.check_grid(data, model, bench, arm)
        assert metrics["average"] == data["run"]["metrics"]["average"]
        assert len(metrics["per_task"]) == (8 if bench == "trace" else 10)
        results.check_exposure(data, model, bench, arm)


def test_wrong_scores_order_token_budget_and_ids_are_rejected():
    data = results.existing("ouro", "crg", results.MAIN)
    for key in ("score", "order", "count", "budget"):
        broken = deepcopy(data)
        if key == "budget":
            broken["run"]["training"]["1"]["tokens"] += 1
            with pytest.raises(ValueError):
                results.check_exposure(broken, "ouro", "crg", results.MAIN)
            continue
        if key == "order":
            broken["order"].reverse()
        else:
            broken["run"]["matrix"]["1"][broken["order"][0]][key] += 1
        with pytest.raises(ValueError):
            results.check_grid(broken, "ouro", "crg", results.MAIN)


def test_development_file_chain():
    proof = results.development()
    assert len(proof["runs"]) == 12
    assert sum(sum(x["counts"]) for x in proof["runs"].values()) == 240


def test_historical_hash_is_strict_on_the_original_training_files(tmp_path):
    import shutil
    receipt = results.read(results.PRE / 'preparation.json')
    snapshot = results.read(results.PRE / 'training-sources.json')
    for name in snapshot['modules']:
        shutil.copyfile(results.BASE.REPO / 'looplora' / name, tmp_path / name)
    (tmp_path / 'later_module.py').write_text('# new experiment')
    assert results.archived_hash(tmp_path) == receipt['source_sha256']
    with (tmp_path / 'training.py').open('a') as changed:
        changed.write('# changed')
    with pytest.raises(ValueError):
        results.archived_hash(tmp_path)
    (tmp_path / 'training.py').unlink()
    with pytest.raises(ValueError):
        results.archived_hash(tmp_path)


def test_history_uses_training_updates_not_average_of_stages():
    stage = {"task": "a", "updates": 2, "seconds": 3.2, "mean_weighted_regularizer": 0.0}
    cal = {"trace_sum": 3.0, "captured_trace_sum": 2.0, "tokens": 8, "seconds": 1.0}
    steps = {
        "1": stage | {"calibration": cal},
        "2": stage
        | {"updates": 6, "mean_weighted_regularizer": 1.0, "calibration": cal | {"captured_trace_sum": 1.0}},
        "3": stage | {"mean_weighted_regularizer": 2.0, "calibration": cal},
    }
    h = results.history(steps)
    assert h["regularizer"] == 1.25
    assert h["trace"] == 3.0 and h["retained"] == pytest.approx(5 / 9)
    assert h["calibration_seconds"] == 3.0
    assert results.history({"1": stage, "2": stage})["trace"] is None


def test_stage_journal_hash_is_rebuilt_including_an_unseen_task():
    data = results.existing("ouro", "trace", results.MAIN)
    r = data["run"]
    cfg = results.protocol.config(r)
    row = r["matrix"]["1"]
    j = {"evaluation": {"manifest_sha256": "hash"}, "evaluator": {"torch_version": "check"}}
    meta = j | dict(
        config=results.runner.configuration_settings(cfg), checkpoint_sha256="checkpoint", stage=1, depth=4
    )
    h = results.file_hash({"_meta": meta, "4": row})
    results.journal(cfg, j, 1, row, "checkpoint", h)
    changed = deepcopy(row)
    changed[data["order"][-1]]["score"] += 0.01
    with pytest.raises(ValueError):
        results.journal(cfg, j, 1, changed, "checkpoint", h)


def test_reporting_manifest_binds_logs_raw_results_and_summary(tmp_path):
    manifest = import_module(pkg + ".manifest")
    path = tmp_path / "report"
    path.mkdir()
    files = manifest.files(path)
    assert len(files) == 21
    for p in files:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    manifest.seal(path)
    manifest.verify(path)
    for p in files:
        p.write_text("changed")
        with pytest.raises(ValueError):
            manifest.verify(path)
        p.write_text("{}")

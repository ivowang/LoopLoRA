"""Pairing and provenance of historical-checkpoint diagnostics."""

from importlib import import_module
from pathlib import Path

import pytest

package = "experiments.fisher-paths-seed11"
drift = import_module(package + ".drift")
runner = drift.runner


@pytest.mark.parametrize("model,bench", [(m, b) for m in ("ouro", "inkling") for b in ("trace", "crg")])
def test_drift_inputs_hold_reference_panel_constant(model, bench):
    data, original = runner.protocol.archive(model, bench, runner.MAIN)
    tasks = {t: {k: v[k] for k in ("ids_sha256", "count", "test_sha256")} for t, v in data["samples"].items()}
    panel = {
        "tasks": tasks,
        "model": model,
        "bench": bench,
        "order": data["order"],
        "runs": {},
        "manifest_sha256": "abc",
    }
    arm = "multi-local"
    cfg = runner.recipe(runner.ROOT, model, bench, arm)
    archive = {
        "arm": arm,
        "model": model,
        "benchmark": bench,
        "samples": data["samples"],
        "order": data["order"],
        "evaluation": {"manifest_sha256": "abc"},
        "run": original
        | {"config": runner.as_json(runner.configuration_recipe(cfg)), "estimator": runner.specification(cfg, arm)},
    }
    meta = drift.inputs_for(panel, arm, archive)
    assert meta["original_inputs_sha256"] == runner.protocol.digest(panel)
    assert meta["tasks"] == panel["tasks"] and set(meta["runs"]) == {arm}
    assert len(meta["runs"][arm]["checkpoints"]) == len(data["order"])
    for invalid in (
        {"model": "other"},
        {"order": archive["order"][::-1]},
        {"samples": {}},
        {"arm": "prediction-only"},
        {"evaluation": {"manifest_sha256": "other"}},
    ):
        with pytest.raises(ValueError):
            drift.inputs_for(panel, arm, archive | invalid)
    with pytest.raises(ValueError):
        drift.inputs_for(panel, arm, archive | {"run": original})


def test_generation_and_drift_share_the_single_card_pool():
    pipeline = import_module(package + ".pipeline")
    jobs = pipeline.plan()
    seen = set()
    for item in jobs:
        assert item.cards in (0, 1) and item.config.is_relative_to(runner.ROOT)
        assert item.log not in seen
        seen.add(item.log)
    for key in runner.PRIORITY:
        evaluation = drift.evaluation.score_job(*key)
        measure = drift.job(*key)
        assert all(path in measure.inputs for path in evaluation.outputs)
        assert measure in jobs and evaluation in jobs
        assert all(path.is_relative_to(runner.ROOT / "drift") for path in measure.outputs)
        assert Path(measure.config).is_relative_to(runner.ROOT)


def test_combined_queue_schedules_training_before_test_work():
    pipeline = import_module(package + ".pipeline")
    training = runner.jobs(runner.ROOT, False)
    jobs = pipeline.plan(include_training=True)
    assert jobs[: len(training)] == training
    assert jobs[len(training) :] == pipeline.plan()
    assert len({p for j in jobs for p in j.outputs}) == sum(len(j.outputs) for j in jobs)
    assert len({j.lease for j in jobs}) == len(jobs)


def test_replay_includes_all_reference_positions():
    rows = [[1], [2, 3], [4, 5, 6], [7]]
    replay = {"positions_per_checkpoint": 7, "reference_positions": 5}
    assert drift.replay_lengths(replay, rows, [0, 1, 2, 3], [0, 2, 3])
    for key in replay:
        assert not drift.replay_lengths(replay | {key: 4}, rows, [0, 1, 2, 3], [0, 2, 3])


def test_runtime_bound_to_generation_worker_not_reporting_machine():
    evaluator = {
        "hf_snapshot_weights_sha256": "weights",
        "hf_snapshot_implementation_sha256": "hf",
        "torch_version": "matched",
        "source_sha256": "code",
    }
    runtime = {"native_identity": runner.protocol.digest(evaluator)}
    meta = {"torch": "matched"}
    drift.check_identity(meta, runtime, evaluator)
    for key in evaluator:
        with pytest.raises(ValueError):
            drift.check_identity(meta, runtime, evaluator | {key: "other"})
    with pytest.raises(ValueError):
        drift.check_identity({"torch": "other"}, runtime, evaluator)

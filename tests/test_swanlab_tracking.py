from io import StringIO
import json

import pytest

from experiments import swanlab_tracking as tracker


TASKS = ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten")


def test_training_points_keep_optimizer_axis_and_retry_history():
    events = [
        {"event": "training", "stage": 1, "update": 10, "loss": 2.0, "task": "C-STANCE"},
        {"event": "training", "stage": 1, "update": 10, "loss": 2.0, "epoch_end": True},
        {"event": "training", "stage": 2, "update": 1, "loss": 1.4, "regularizer": 0.01},
        {"event": "training", "stage": 2, "update": 1, "loss": 1.5, "regularizer": 0.02},
    ]
    log = StringIO("ordinary worker output\n" + "\n".join(map(json.dumps, events)) + "\n" + json.dumps(events[0]))
    points = list(tracker.training_points(log, {"1": {"updates": 15}}))
    assert [point.step for point in points] == [2, 4, 5]
    assert [point.values["train/optimizer_update"] for point in points] == [10, 16, 16]
    assert points[-1].values["train/regularizer"] == 0.02
    assert "train/task" not in points[0].values


def test_evaluation_points_wait_for_complete_stage_prefix(tmp_path):
    points = {task: {"score": 0.5, "count": 2, "ids_sha256": "a" * 64} for task in TASKS}

    def shard(stage, depth, scores):
        (tmp_path / f"evaluation-{stage}-depth-{depth}.json").write_text(
            json.dumps({"_meta": {"stage": stage, "depth": depth}, str(depth): scores})
        )

    shard(2, 8, points)
    shard(1, 8, {TASKS[0]: points[TASKS[0]]})
    shard(1, 4, points)
    ready, complete = tracker.evaluation_points(tmp_path, TASKS, (4, 8))
    assert complete == 2 and not ready
    frozen = {"4": points, "8": points}
    ready, complete = tracker.evaluation_points(tmp_path, TASKS, (4, 8), frozen)
    assert [(point.stream, point.step) for point in ready] == [("depth_4", 0), ("depth_4", 1), ("depth_8", 0)]

    shard(1, 8, points)
    ready, complete = tracker.evaluation_points(tmp_path, TASKS, (4, 8), frozen)
    assert complete == 3
    depth_eight = [point for point in ready if point.stream == "depth_8"]
    assert [point.step for point in depth_eight] == [0, 1, 2]
    assert depth_eight[0].values["eval/depth_8/trace_macro"] == 50.0
    assert depth_eight[0].values["eval/depth_8/pass_at_1_correct"] == 5


def test_stage_points_record_committed_fisher_diagnostics():
    step = {"loss": 1.4, "calibration": {"trace_sum": 8.0, "captured_trace_sum": 6.0,
                                       "tokens_by_depth": {"2": 16, "3": 16, "4": 16}},
            "private_path": "/private/trace"}
    [point] = tracker.stage_points({"1": step})
    assert point.step == 1
    assert point.values["stage/loss"] == 1.4
    assert point.values["fisher/captured_trace_fraction"] == 0.75
    assert point.values["fisher/calibration_tokens_depth_4"] == 16
    assert "stage/private_path" not in point.values


def test_evaluation_points_reject_different_samples_from_frozen_reference(tmp_path):
    frozen = {task: {"score": 0.5, "count": 2, "ids_sha256": "a" * 64} for task in TASKS}
    wrong = frozen | {"ScienceQA": frozen["ScienceQA"] | {"ids_sha256": "b" * 64}}
    (tmp_path / "evaluation-1-depth-8.json").write_text(
        json.dumps({"_meta": {"stage": 1, "depth": 8}, "8": wrong})
    )
    with pytest.raises(ValueError, match="sample"):
        tracker.evaluation_points(tmp_path, TASKS, (8,), {"8": frozen})

import json
from experiments.working_memory.tracking import points


def test_tracking_skips_partial_json_and_waits_for_preceding_evaluations(tmp_path):
    (tmp_path / "updates.jsonl").write_text('{"stage":1,"update":1,"loss":2.0}\n{"stage":')
    config = {"order": ["first", "second"]}
    for i in (1, 2):
        (tmp_path / f"stage-{i}.json").write_text(json.dumps({"statistics": {"updates": 1}}))
    (tmp_path / "evaluation").mkdir()
    row = {"scores": {"first": {"score": .4}, "second": {"score": .6}}}
    (tmp_path / "evaluation/stage-2.json").write_text(json.dumps(row))
    data, done = points(tmp_path, config)
    assert not done and len(data) == 3
    (tmp_path / "training.json").write_text('{}')
    (tmp_path / "evaluation/stage-1.json").write_text(json.dumps(row))
    data, done = points(tmp_path, config)
    assert done and data["eval-2"]["eval/mean"] == 50.
    assert data["train-1"]["train/loss"] == 2



def test_compare_recorded_metrics_on_their_own_step_axes():
    from experiments.working_memory.tracking_audit import point_list
    data = {"train-10": {"train/grad": 2.}, "stage-1": {"stage/updates": 10},
            "eval-1": {"test/task": 50.}}
    expected = point_list(data, 3)
    assert [(p.stream, p.step) for p in expected] == [("train", 10), ("stage", 1), ("eval", 1)]
    assert expected[-1].values == {"test/task": 50.}
    import pytest
    with pytest.raises(ValueError):
        point_list(data, 4)

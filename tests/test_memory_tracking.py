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


from importlib import import_module
import json

import pytest


def test_mixed_swanlab_uses_budget_axis_and_omits_transfer(tmp_path):
    tracking = import_module("experiments.mixed-lora-seed11.tracking")
    cfg = {"depths": [4], "train_depth": 4}
    meta = {"budget_cuts": [1, 3], "order": ["a", "b"]}
    scores = {task: {"count": 1, "ids_sha256": task, "score": val} for task, val in [("a", .4), ("b", .8)]}
    frozen = {"4": scores}
    data = {"meta": meta, "rows": [{"update": u, "target_tokens": 10, "batch_loss": u} for u in range(1, 4)]}
    (tmp_path / "training.json").write_text(json.dumps(data))
    for i in (2, 1):
        shard = {"_meta": {"stage": i, "depth": 4}, "4": scores}
        (tmp_path / f"evaluation-{i}-depth-4.json").write_text(json.dumps(shard))
        points, done = tracking.collect(tmp_path, cfg, frozen, "trace")
        assert not done
        assert [p.step for p in points if p.stream == "depth_4"] == ([0] if i == 2 else [0, 1, 3])
    (tmp_path / "results.json").write_text(json.dumps({"final": scores}))
    points, done = tracking.collect(tmp_path, cfg, frozen, "trace")
    assert done
    final, = [p for p in points if p.stream == "final"]
    assert final.values["final/trace_macro"] == pytest.approx(60.)
    assert not any("bwt" in k or "immediate" in k for k in final.values)

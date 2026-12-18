"""Do not mix up identically named online runs across the two backbones."""

from importlib import import_module
import json

import pytest

tracking = import_module("experiments.fisher-paths-seed11.tracking")


def test_receipts_select_only_public_run_metadata(tmp_path):
    path = tmp_path / "project.log"
    directory = tmp_path / "inkling/trace/final-local"
    rid = "looplora_" + tracking.sha256(str(directory).encode()).hexdigest()[:20]
    fields = {"id": rid, "project": "loora", "mode": "online", "url": f"https://swanlab.cn/@me/loora/runs/{rid}"}
    row = fields | {"trajectory": "trace/final-local", "logdir": "private-sdk-folder"}
    path.write_text("logs\n" + json.dumps(row) + "\n")
    assert tracking.receipt(path, directory) == fields
    with pytest.raises(ValueError):
        tracking.receipt(path, tmp_path / "ouro/trace/final-local")
    path.write_text(json.dumps(row | {"trajectory": "trace/prediction-only"}))
    with pytest.raises(ValueError):
        tracking.receipt(path, directory)


def test_binding_both_repeat_sequences_without_resealing_the_main_panel(tmp_path):
    paths = [tmp_path / f"{m}-{b}/terminal.json" for m, b in tracking.GROUPS]
    for path in paths:
        path.parent.mkdir()
        path.write_text('{"two_passes": true}')
    tracking.manifest.seal_retests(tmp_path)
    tracking.manifest.verify_retests(tmp_path)
    paths[1].write_text('{"two_passes": false}')
    with pytest.raises(ValueError):
        tracking.manifest.verify_retests(tmp_path)


def test_swanlab_distinguishes_repeats_from_official_scores():
    arm = "prediction-only"
    group = {"arms": {arm: {"scores": {"A": 43.0}}}}
    data = {
        arm: {
            k: {"official": 0.43, "repeat": v, "totals": {"text": i, "finish": 0}}
            for k, v, i in (("forward", 0.435, 3), ("reverse", 0.432, 4))
        }
    }
    data[arm]["between"] = {"totals": {"text": 5, "finish": 1}}
    fields = tracking.repeat_metrics(group, data)
    assert fields[f"terminal_score_official/{arm}"] == 43.0
    assert fields[f"terminal_score_forward/{arm}"] == 43.5
    assert fields[f"terminal_score_reverse/{arm}"] == 43.2
    assert fields[f"terminal_between_text/{arm}"] == 5
    data[arm]["reverse"]["official"] = 0.432
    with pytest.raises(ValueError):
        tracking.repeat_metrics(group, data)

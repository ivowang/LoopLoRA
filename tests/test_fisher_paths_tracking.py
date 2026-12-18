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

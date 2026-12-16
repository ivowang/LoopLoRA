from importlib import import_module
import json

import pytest

from looplora.deferred import _sample_identity
from looplora.run import dataset_hash

audit = import_module("experiments.trace-native-ce-seed11.first_stage")


def test_first_stage_compares_text_and_stop_reason_separately(tmp_path):
    rows = [{"id": "1", "prediction": "A", "finish_reason": "stop"},
            {"id": "2", "prediction": "B", "finish_reason": "stop"}]
    path = tmp_path / "examples.json"
    path.write_text(json.dumps(rows))
    count, ids = _sample_identity(rows)
    point = {"predictions_sha256": dataset_hash(path), "count": count, "ids_sha256": ids}
    actual = audit.read_predictions(path, point)
    changed = [rows[0] | {"prediction": "A\n"}, rows[1] | {"finish_reason": "length"}]
    assert audit.differences(actual, changed) == {"count": 2, "different_text": 1, "different_finish_reason": 1}
    with pytest.raises(ValueError):
        audit.differences(actual, changed[::-1])
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        audit.read_predictions(path, point)
    with pytest.raises(ValueError):
        audit.read_predictions(path, point | {"predictions_sha256": dataset_hash(path), "count": 1})


def test_check_shared_projection_fingerprints():
    ref = {"stage1_factors_sha256": "a" * 64, "cpu_fold_sha256": "b" * 64}
    audit.check_equal([ref, ref | {"different_text": 11}])
    for field in ref:
        with pytest.raises(ValueError):
            audit.check_equal([ref, ref | {field: "c" * 64}])

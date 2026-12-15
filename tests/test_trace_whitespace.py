from importlib import import_module

import pytest

from looplora.run import dataset_hash, measured_score, write_json


diagnostic = import_module("experiments.trace-native-ce-seed11.trace_whitespace")


def test_exact_match_diagnostic_changes_only_surrounding_whitespace(tmp_path):
    path = tmp_path / "C-STANCE.json"
    examples = [{"id": f"C-STANCE:test:{index}", "target": "A"} for index in range(4)]
    predictions = ["A", " A\n", "A .", "Answer: A\n"]
    write_json(path, [{"id": example["id"], "prediction": prediction, "finish_reason": "stop"}
                      for example, prediction in zip(examples, predictions, strict=True)])
    digest = dataset_hash(path)
    strict = measured_score("C-STANCE", examples, predictions) | {"predictions_sha256": digest}

    adjusted, counts = diagnostic.rescore_exact_match(path, "C-STANCE", examples, strict)

    assert adjusted["score"] == 0.50
    assert counts == {"strict_correct": 1, "trimmed_correct": 2, "trailing_linefeed": 2}
    assert adjusted["ids_sha256"] == strict["ids_sha256"]
    assert dataset_hash(path) == digest
    with pytest.raises(ValueError, match="strict score"):
        diagnostic.rescore_exact_match(path, "C-STANCE", examples, strict | {"score": 0.50})
    with pytest.raises(ValueError, match="exact-match task"):
        diagnostic.rescore_exact_match(path, "ScienceQA", examples, strict)

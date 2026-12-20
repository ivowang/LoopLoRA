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
    assert counts == {"strict_correct": 1, "trimmed_correct": 2, "leading_space": 1, "trailing_linefeed": 2,
                      "choices": {"count": 4, "strict": 1, "trimmed": 2, "at_limit": 0}}
    assert adjusted["ids_sha256"] == strict["ids_sha256"]
    assert dataset_hash(path) == digest
    with pytest.raises(ValueError, match="strict score"):
        diagnostic.rescore_exact_match(path, "C-STANCE", examples, strict | {"score": 0.50})
    with pytest.raises(ValueError, match="exact-match task"):
        diagnostic.rescore_exact_match(path, "ScienceQA", examples, strict)


def test_choice_coverage_counts_wrong_but_valid_labels_and_keeps_the_original_score(tmp_path):
    path = tmp_path / "FOMC.json"
    predictions = ["A", " B\n", "A.", "C", "D", "", "B C", "a"]
    rows = [{"id": f"FOMC:test:{i}", "target": "A"} for i in range(len(predictions))]
    write_json(path, [{"id": r["id"], "prediction": p, "finish_reason": "length" if p == "B C" else "stop"}
                      for r, p in zip(rows, predictions, strict=True)])
    point = measured_score("FOMC", rows, predictions) | {"predictions_sha256": dataset_hash(path)}
    adjusted, counts = diagnostic.rescore_exact_match(path, "FOMC", rows, point)
    assert counts["choices"] == {"count": 8, "strict": 2, "trimmed": 3, "at_limit": 1}
    assert point["score"] == adjusted["score"] == 1 / 8
    assert counts["strict_correct"] == counts["trimmed_correct"] == 1
    numeric = measured_score("NumGLUE-cm", rows, predictions) | {"predictions_sha256": dataset_hash(path)}
    assert "choices" not in diagnostic.rescore_exact_match(path, "NumGLUE-cm", rows, numeric)[1]


def test_choice_tables_show_frozen_and_all_eight_stages_by_model():
    def counts(n):
        return {t: {"choices": {"count": 10, "trimmed": n}} for t in ("C-STANCE", "FOMC")}
    strict = {"average": .5, "bwt": 0., "immediate": .5, "acquisition": .46, "forward_transfer": -.02}
    run = {"strict": strict, "trimmed": strict | {"acquisition": .39, "forward_transfer": .06},
           "counts": {str(i): counts(i) for i in range(8, 0, -1)}}
    result = diagnostic.render({"ouro": {"frozen_counts": counts(9), "runs": {"coda-prompt": run}},
                                "inkling": {"runs": {}}})
    assert result.count("| Ouro-1.4B | CODA-Prompt | 90.00 | 10.00 | 20.00 | 30.00 | 40.00 | 50.00"
                        " | 60.00 | 70.00 | 80.00 |") == 2
    assert "| Ouro-1.4B | CODA-Prompt | 50.00 | 50.00 | +46.00 | +39.00 | -2.00 | +6.00 |" in result


def test_inkling_format_tables_include_the_independent_readout_trajectories():
    from looplora.deferred import _read_json
    directory = diagnostic.BUNDLE / "report"
    comparison = _read_json(directory / "trace-whitespace.json")["models"]
    extra = _read_json(directory.parents[1] / "inkling-fisher-ablation-seed11/report/trace-whitespace.json")
    text = (directory / "trace-whitespace.md").read_text()
    assert diagnostic.render(comparison) == text
    assert "22 / 22" in text
    reversed_models = {model: data | {"runs": dict(reversed(data["runs"].items()))}
                       for model, data in reversed(comparison.items())}
    assert diagnostic.render(reversed_models) == text
    assert len(comparison["inkling"]["runs"]) == 11
    for arm in ("without-fisher", "fisher2", "final-fisher"):
        assert comparison["inkling"]["runs"][arm] == extra[arm]
        expected = extra[arm]["strict"]["average"]
        assert f"| Inkling 2 Mini Base | {diagnostic.LABELS[arm]} | {expected*100:.2f} |" in text

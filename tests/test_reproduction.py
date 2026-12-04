from copy import deepcopy

import pytest

from looplora.reproduce import BUNDLE, compare_results, read_bundle


def test_archived_trace_evidence_and_score_grid_are_consistent():
    index, runs = read_bundle(BUNDLE)
    assert len(index["original_source_commit"]) == 40
    for name, (_, reference) in runs.items():
        assert len(index["methods"][name]["stages"]) == 8
        assert compare_results(reference, reference) == 81


def test_replay_comparison_allows_relocated_paths_and_checks_panel_identity():
    _, runs = read_bundle(BUNDLE)
    reference = runs["looplora"][1]
    actual = deepcopy(reference)
    actual["meta"]["config"]["run_dir"] = "/another/results/path"
    actual["scores"]["1"]["4"]["C-STANCE"]["seconds"] = 0
    assert compare_results(actual, reference) == 81
    actual["scores"]["1"]["4"]["C-STANCE"]["panel"]["ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stage 1, depth 4, C-STANCE"):
        compare_results(actual, reference)


def test_replay_comparison_checks_training_counts():
    _, runs = read_bundle(BUNDLE)
    reference = runs["sd-lora"][1]
    actual = deepcopy(reference)
    actual["steps"]["2"]["updates"] -= 1
    with pytest.raises(ValueError, match="Training counters differ at stage 2"):
        compare_results(actual, reference)

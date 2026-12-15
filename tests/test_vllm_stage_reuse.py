from importlib import import_module

import pytest


reuse = import_module("experiments.trace-native-ce-seed11.vllm_stage_reuse")


def test_reuse_requires_identical_archived_answers_and_scores():
    expected = {"FOMC": {"score": 0.5, "predictions_sha256": "reference", "seconds": 16.0}}
    observed = {"FOMC": expected["FOMC"] | {"seconds": 11.0}}

    reuse.verify_reuse(expected, observed, stage=2)

    with pytest.raises(ValueError, match="stage 2.*FOMC"):
        reuse.verify_reuse(expected, {"FOMC": observed["FOMC"] | {"predictions_sha256": "changed"}}, stage=2)
    with pytest.raises(ValueError, match="stage 2.*FOMC"):
        reuse.verify_reuse(expected, {"FOMC": observed["FOMC"] | {"score": 0.4}}, stage=2)
    with pytest.raises(ValueError, match="stage 2.*FOMC"):
        reuse.verify_reuse(expected, {}, stage=2)

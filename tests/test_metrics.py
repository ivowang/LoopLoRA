import pytest

from looplora.metrics import summarize_depth


def point(score, digest="same-items"):
    return {"score": score, "count": 10, "ids_sha256": digest}


def test_forgetting_and_acquisition_use_same_tasks_and_fixed_depth():
    scores = {"0": {"4": {"a": point(0.2), "b": point(0.3)}},
              "1": {"4": {"a": point(0.8), "b": point(0.4)}},
              "2": {"4": {"a": point(0.7), "b": point(0.9)}}}
    metrics = summarize_depth(scores, ["a", "b"], 4)
    assert metrics["bwt"] == pytest.approx(-0.1)
    assert metrics["average"] == pytest.approx(0.8)
    assert metrics["acquisition"] == pytest.approx(0.55)
    assert metrics["forward_transfer"] == pytest.approx(0.1)
    scores["1"]["4"]["a"] = point(0.8, "different-items")
    with pytest.raises(ValueError, match="sample"):
        summarize_depth(scores, ["a", "b"], 4)

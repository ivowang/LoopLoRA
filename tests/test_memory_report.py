
import pytest
import torch

from experiments.working_memory.protocol import reference
from experiments.working_memory.report import metrics, frozen, regrade, check_drift, render_matrix
from looplora.memory.controller import History
from looplora.run import measured_score


@pytest.mark.parametrize("model,bench", [("ouro", "trace"), ("ouro", "crg"), ("inkling", "trace"),
                                         ("inkling", "crg")])
def test_published_scores_can_be_recomputed(model, bench):
    data, ref = reference(model, bench, "inflora")
    expected = ref["metrics"]
    result = metrics(data["order"], frozen(data), ref["matrix"])
    for key in ("average", "immediate", "acquisition", "bwt", "forward_transfer"):
        assert result[key] == pytest.approx(expected[key], abs=1e-12)
    rendered = render_matrix(data["order"], ref["matrix"])
    assert len(rendered.splitlines()) == len(data["order"]) + 2


def test_post_training_drift_is_anchored_once_per_task():
    torch.manual_seed(193)
    weight = torch.zeros(12, 7)
    hist = History.zeros(weight)
    records = []
    for i in range(1, 5):
        weight += .0001
        keys = torch.randn(5 + i, weight.size(1))
        hist.add(weight, keys)
        state = {"controller": weight, "history": hist.export()}
        out = check_drift(state, records, keys)
        assert out["cumulative_rms"] < .02
        assert len(out["rms_by_task"]) == i
        assert out["rms_by_task"][-1] == 0.
        assert len(records) == i
    state["history"]["c"] += 1.
    with pytest.raises(ValueError):
        check_drift(state, records[:-1], keys)


def test_item_regrade_is_strict_including_whitespace():
    samples = [{"id": "1", "target": "A"}, {"id": "2", "target": "B"}]
    pred = [{"id": "1", "prediction": "A\n", "finish_reason": "stop"},
            {"id": "2", "prediction": "B", "finish_reason": "length"}]
    expected = measured_score("C-STANCE", samples, ["A\n", "B"])
    assert expected["score"] == .5
    assert regrade("C-STANCE", samples, pred, expected)["count"] == 2
    with pytest.raises(ValueError):
        regrade("C-STANCE", samples, list(reversed(pred)), expected)
    with pytest.raises(ValueError):
        regrade("C-STANCE", samples, pred, expected | {"score": 1.})



def test_summary_rows_separate_acquisition_from_backward_transfer():
    from experiments.working_memory.report import decomposition
    first = {"average": .53, "immediate": .60, "bwt": -.08}
    base = {"average": .50, "immediate": .64, "bwt": -.16}
    diff = decomposition(first, base, 8)
    assert diff["average"] == pytest.approx(3.)
    assert diff["immediate"] == pytest.approx(-4.)
    assert diff["subsequent"] == pytest.approx(7.)
    with pytest.raises(ValueError):
        decomposition(first, base, 10)


def test_preflight_summary_counts_each_development_prompt_once():
    from experiments.working_memory.report import diagnostic_row
    report = {"changed": 6, "greedy_changed": 2, "rank_delta_cosine": .93,
              "zero": {"top1": 8, "topk": 8, "total": 8}, "nonzero": {"top1": 7, "topk": 8, "total": 8},
              "details": {"zero": {"second_total": 8, "second_top10": 8},
                          "nonzero": {"second_total": 7, "second_top10": 6}}}
    row = diagnostic_row([report] * 3)
    assert row["top1"] == 15 and row["total"] == 16
    assert row["second_top10"] == 14 and row["second_total"] == 15
    with pytest.raises(ValueError):
        diagnostic_row([report, report, report | {"greedy_changed": 0}])


def test_full_table_teacher_independent_principal_fields():
    from experiments.working_memory.report import overview, flat_results
    from experiments.working_memory.protocol import MODELS, BENCHES, ARMS
    cases = {}
    for model in MODELS:
        for bench in BENCHES:
            data, ref = reference(model, bench, "lora")
            for arm in ARMS:
                cases[model, bench, arm] = {
                    "metrics": ref["metrics"], "order": data["order"], "matrix": ref["matrix"],
                    "predictions": sum(r["count"] for row in ref["matrix"].values() for r in row.values()),
                    "stages": {k: {"training": v} for k, v in ref["training"].items()},
                }
    flat = flat_results(cases)
    assert len(flat) == 12
    assert {r["arm"] for r in flat} == set(ARMS)
    assert sum(r["predictions"] for r in flat) == 614112
    assert sum(r["target_tokens"] for r in flat) == 17921316
    page = overview(cases)
    assert "Ours + InfLoRA" in page and "Ours + LoRA" in page and "614,112" in page
    cases.popitem()
    with pytest.raises(ValueError):
        flat_results(cases)

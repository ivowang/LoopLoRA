import pytest
import torch

from experiments.shared_loop.evaluate import verify_rows
from experiments.shared_loop.probe import checks, prefix_readout, states


def test_evaluation_id_and_generation_guards():
    rows = {"a": {"score": .87, "ids_sha256": "abcd", "count": 4}}
    counts = {"a": dict(tokens=7, forwards=2, projections=48)}
    verify_rows(rows, rows, counts, 48)
    for key, bad in [("ids_sha256", "bad"), ("count", 3), ("score", float("nan"))]:
        with pytest.raises(ValueError):
            verify_rows(rows, {"a": rows["a"] | {key:bad}}, counts, 48)
    with pytest.raises(ValueError):
        verify_rows(rows, rows, counts, 24)
    with pytest.raises(ValueError):
        verify_rows(rows, rows, {"a": {}}, 48)
    verify_rows(rows, rows, {"a": {}}, 0)


def test_same_prefix_comparison_counts_all_decisions_and_flags_outliers():
    gold = torch.arange(8)
    logits = torch.eye(12)[:8]*3.
    record = prefix_readout(logits, gold.tolist())
    s = checks([record])
    assert s["top1"] == s["top10"] == s["n"] == 8
    logits[1, 1] = -1
    record = prefix_readout(logits, gold.tolist())
    s = checks([record])
    assert s["n"] == 8 and s["top1"] == 7 and s["outside_top10"] == 1 and s["max_gap"] == 1


def test_nonzero_intervention_is_independent_of_training():
    values = {k: torch.ones(2, 2) for k in ("a", "b0", "b1")}
    state = {"shared": {"layers": {"core.1.v_proj": values}}, "bank": None}
    variants = dict(states(state, controls=True))
    assert set(variants) == {"zero", "nonzero", "trained"}
    for k in ("b0", "b1"):
        assert not variants["zero"]["shared"]["layers"]["core.1.v_proj"][k].count_nonzero()
        assert variants["nonzero"]["shared"]["layers"]["core.1.v_proj"][k].count_nonzero() > 0
        assert torch.equal(variants["trained"]["shared"]["layers"]["core.1.v_proj"][k], torch.ones(2, 2))

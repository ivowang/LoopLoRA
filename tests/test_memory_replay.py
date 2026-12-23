import pytest
import torch

from experiments.working_memory.replay import add_updates, groups, compare_predictions


def test_eager_checks_reuse_exactly_the_existing_ouro_interventions():
    seen = [(bench, adapter, s) for bench, adapter, stages in groups() for s in stages]
    assert len(seen) == len(set(seen)) == 36
    for name in ("lora", "inflora"):
        assert sorted(s for b, a, s in seen if a == name and b == "trace") == list(range(1, 9))
        assert sorted(s for b, a, s in seen if a == name and b == "crg") == list(range(1, 11))


def test_reconstruct_committed_qv_weights_via_an_independent_path():
    torch.manual_seed(51)
    weight = torch.randn(4, 3).bfloat16()
    a, b = torch.randn(2, 3), torch.randn(4, 2)
    branch = {"a": a, "b": b}
    merged = add_updates(weight, {"all": {"branches": [branch]}}, "lora")
    assert torch.equal(merged, (weight.float() + b @ a).bfloat16())
    updates = [(a, b), (a, b * 3)]
    expected = (weight.float() + (b @ a + (3*b) @ a)).bfloat16()
    assert torch.equal(add_updates(weight, {"updates": updates}, "inflora"), expected)
    assert not torch.equal(weight, merged)


def test_count_changed_generations_using_exact_identity():
    saved = [{"id": 1, "prediction": "yes"}, {"id": 2, "prediction": "no"}]
    observed = [{"id": 1, "prediction": "yes "}, {"id": 2, "prediction": "no"}]
    assert compare_predictions(saved, observed) == 1
    with pytest.raises(ValueError):
        compare_predictions(saved, list(reversed(observed)))


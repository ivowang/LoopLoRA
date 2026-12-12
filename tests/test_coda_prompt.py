import io
import math

import pytest
import torch
from torch.nn import functional as F

from looplora.coda_prompt import CodaPrompt


def _start(bank, seed=11, embedding_std=0.2):
    bank.begin_stage(seed=seed, embedding_std=embedding_std)
    return bank.stages[-1]


def _factors(stage):
    return stage.p.flatten(1), stage.k, stage.a


def _compose(query, stage):
    weights = F.cosine_similarity(query[:, None, :] * stage.a, stage.k, dim=-1)
    return torch.einsum("bm,mph->bph", weights, stage.p)


def test_prompt_is_a_signed_sum_of_attended_cosines():
    bank = CodaPrompt(2, 2, 2)
    stage = _start(bank)
    with torch.no_grad():
        stage.p.copy_(torch.arange(1.0, 9.0).reshape(2, 2, 2))
        stage.k.copy_(torch.tensor([[1.0, 1.0], [-1.0, 2.0]]))
        stage.a.copy_(torch.tensor([[2.0, 1.0], [1.0, -1.0]]))

    query = torch.tensor([[2.0, 1.0], [0.0, 0.0]])
    reference = 5 / math.sqrt(34) * stage.p[0] - 0.8 * stage.p[1]
    expected = torch.stack((reference, torch.zeros_like(reference)))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(bank(query), expected)
    bank.finish_stage()
    torch.testing.assert_close(bank.eval()(query), expected)


def test_stage_initializes_orthogonal_to_learned_history_at_embedding_scale():
    bank = CodaPrompt(5, 32, 2)
    old = _start(bank, embedding_std=0.1)
    with torch.no_grad():
        old.p[1].add_(old.p[0], alpha=0.8)
        old.k[1].add_(old.k[0], alpha=0.4)
        old.k[0].mul_(1e-8)
        old.a[1].copy_(old.a[0])
    bank.finish_stage()

    fresh = _start(bank, seed=12, embedding_std=0.3)
    for history, new in zip(_factors(old), _factors(fresh), strict=True):
        directions = F.normalize(new, dim=1)
        torch.testing.assert_close(directions @ directions.T, torch.eye(2), atol=1e-6, rtol=0)
        overlap = F.normalize(history, dim=1) @ directions.T
        torch.testing.assert_close(overlap, torch.zeros_like(overlap), atol=1e-6, rtol=0)
    torch.testing.assert_close(fresh.p.square().mean(dim=(1, 2)).sqrt(), torch.full((2,), 0.3))
    torch.testing.assert_close(fresh.k.norm(dim=1), torch.ones(2))
    torch.testing.assert_close(fresh.a.norm(dim=1), torch.ones(2))


def test_adamw_leaves_history_frozen_while_composing_all_seen_stages():
    bank = CodaPrompt(6, 3, 2)
    old = _start(bank)
    optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01, weight_decay=0.1)
    query = torch.arange(1.0, 13.0).reshape(2, 6)
    bank(query).square().sum().backward()
    optimizer.step()
    bank.finish_stage()
    learned = [parameter.clone() for parameter in old.parameters()]

    fresh = _start(bank, seed=12)
    optimizer.add_param_group({"params": fresh.parameters()})
    result = bank(query)
    torch.testing.assert_close(result, _compose(query, old) + _compose(query, fresh))
    result.square().sum().backward()
    assert all(parameter.grad.abs().sum().item() > 0 for parameter in fresh.parameters())
    optimizer.step()

    for parameter, snapshot in zip(old.parameters(), learned, strict=True):
        assert not parameter.requires_grad and parameter.grad is None
        assert torch.equal(parameter, snapshot)


def test_penalty_matches_the_mean_squared_gram_residual_for_all_seen_rows():
    bank = CodaPrompt(5, 3, 2)
    old = _start(bank, embedding_std=0.1)
    bank.finish_stage()
    fresh = _start(bank, seed=12, embedding_std=0.3)

    with torch.no_grad():
        fresh.p[0].copy_(old.p[0] * 4)
        fresh.k[0].copy_(old.k[0] * 2)
        fresh.a[0].copy_(old.a[0] * 3)

    p = torch.cat((old.p.flatten(1) / (0.1 * math.sqrt(15)),
                   fresh.p.flatten(1) / (0.3 * math.sqrt(15))))
    k = torch.cat((old.k, fresh.k))
    a = torch.cat((old.a, fresh.a))
    expected = sum(((rows @ rows.T - torch.eye(4)) ** 2).mean() for rows in (p, k, a))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = bank.penalty()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert all(parameter.grad.abs().sum().item() > 0 for parameter in fresh.parameters())
    assert all(parameter.grad is None for parameter in old.parameters())


def test_round_trip_keeps_only_seen_frozen_tables_and_can_resume():
    bank = CodaPrompt(7, 3, 2).double().eval()
    query = torch.ones(2, 7, dtype=torch.float64)
    assert bank.stage == 0
    assert not bank.state_dict()
    torch.testing.assert_close(bank(query), torch.zeros(2, 3, 7, dtype=torch.float64))
    rng = torch.get_rng_state()
    for seed in (11, 12):
        _start(bank, seed=seed)
        bank.finish_stage()
    buffer = io.BytesIO()
    torch.save(bank.state_dict(), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    restored = CodaPrompt.from_state(state, hidden_size=7, length=3, components=2, device="cpu")

    assert bank.stage == restored.stage == 2
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(restored(query), bank(query), rtol=0, atol=0)
    assert next(restored.parameters()).data_ptr() != state["stages.0.p"].data_ptr()

    _start(bank, seed=13)
    _start(restored, seed=13)
    assert bank.stage == restored.stage == 3
    for name, value in bank.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("bad_entry", ["missing", "unknown", "non_tensor", "shape", "dtype", "nan", "scale"])
def test_restore_rejects_malformed_state(bad_entry):
    bank = CodaPrompt(6, 3, 2)
    _start(bank)
    bank.finish_stage()
    state = dict(bank.state_dict())
    if bad_entry == "missing":
        del state["stages.0.k"]
    elif bad_entry == "unknown":
        state["stages.1.k"] = state.pop("stages.0.k")
    elif bad_entry == "non_tensor":
        state["stages.0.k"] = state["stages.0.k"].tolist()
    elif bad_entry == "shape":
        state["stages.0.k"] = state["stages.0.k"].T
    elif bad_entry == "dtype":
        state["stages.0.k"] = state["stages.0.k"].double()
    elif bad_entry == "nan":
        state["stages.0.a"] = torch.full((2, 6), float("nan"))
    else:
        state["stages.0.prompt_norm"] = torch.tensor(0.0)

    with pytest.raises(ValueError, match="CODA-Prompt checkpoint"):
        CodaPrompt.from_state(state, hidden_size=6, length=3, components=2, device="cpu")


def test_failed_expansion_keeps_the_previous_stage_intact():
    bank = CodaPrompt(3, 2, 2)
    _start(bank)
    with pytest.raises(RuntimeError, match="Finish"):
        _start(bank)
    bank.finish_stage()
    snapshot = {name: value.clone() for name, value in bank.state_dict().items()}

    with pytest.raises(ValueError, match="orthogonal directions"):
        _start(bank, seed=12)
    assert bank.stage == 1
    assert bank.state_dict().keys() == snapshot.keys()
    for name, value in bank.state_dict().items():
        assert torch.equal(value, snapshot[name])

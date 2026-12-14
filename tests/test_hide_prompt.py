from io import BytesIO

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.hide_prompt import HiDePrompt


@pytest.fixture(scope="module", autouse=True)
def _single_cpu_thread():
    # These tiny calibration batches are dominated by CPU thread-pool overhead.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _base_head():
    base_head = nn.Linear(4, 7, bias=False)
    with torch.no_grad():
        base_head.weight.copy_(torch.arange(28).reshape(7, 4) / 100 - .1)
    return base_head


def _observations(task):
    center = torch.eye(4)[task] * 4
    queries = center + torch.tensor([[.1, 0, 0, 0], [-.1, 0, 0, 0]])
    readings = queries + torch.tensor([0, .2, .3, 0])
    features = center + torch.tensor([[1., 0, 0, 0], [3., 0, 0, 0], [0, 2., 0, 1.]])
    labels = torch.tensor([task, task, (task + 4) % 7])
    return queries, readings, features, labels


def test_prompt_ensemble_freezes_the_effective_prompts_and_uses_prior_reading_means():
    method = HiDePrompt(4, 3, 7, head_rank=2, momentum=.25)
    base_head = _base_head()
    method.begin_stage(seed=9, embedding_std=.1)
    first = method.train_prompt(2).detach().clone()
    torch.testing.assert_close(first[0], first[1])
    assert method.contrastive(_observations(0)[1]).item() == 0
    method.finish_stage(*_observations(0), base_head, seed=13)
    method.begin_stage(seed=29, embedding_std=.1)

    torch.testing.assert_close(method.train_prompt(1)[0], first[0])
    assert method.stage_count == 2
    readings = _observations(1)[1].requires_grad_()
    normalized = F.normalize(readings)
    previous = F.normalize(_observations(0)[1].mean(dim=0, keepdim=True))
    past_similarity = normalized @ previous.T / .8
    current_similarity = normalized @ normalized.T / .8
    denominator = torch.cat((past_similarity, current_similarity), dim=1).logsumexp(dim=1)
    expected = (past_similarity.squeeze(1) - denominator).mean()
    loss = method.contrastive(readings)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert readings.grad.norm() > 0

    optimizer = torch.optim.SGD(method.parameters(), lr=1.)
    optimizer.zero_grad()
    method.train_prompt(1).sum().backward()
    optimizer.step()
    second = method.train_prompt(1)[0].detach().clone()
    torch.testing.assert_close(second, first[0] - .75 ** 2)
    method.finish_stage(*_observations(1), base_head, seed=39)
    assert method.stage_count == 2

    state = method.checkpoint()
    torch.testing.assert_close(state["prompts"], torch.stack((first[0], second)))
    method.begin_stage(seed=49, embedding_std=.1)
    expected = .75 * second + .25 * torch.stack((first[0], second)).mean(dim=0)
    torch.testing.assert_close(method.train_prompt(1)[0], expected)


def test_task_inference_learns_top_one_from_balanced_gaussian_replay_and_restores():
    method = HiDePrompt(4, 3, 7, head_rank=2)
    base_head = _base_head()
    for task in range(3):
        method.begin_stage(seed=10 + task, embedding_std=.1)
        metrics = method.finish_stage(*_observations(task), base_head, seed=20 + task)

    queries = torch.stack([_observations(task)[0].mean(dim=0) for task in range(3)])
    assert method.route(queries).tolist() == [0, 1, 2]
    assert method.route(queries).dtype == torch.long
    assert metrics["tii_accuracy"] == 1.
    assert metrics["tii_ce_after"] < metrics["tii_ce_before"]
    assert metrics["tii_virtual_per_task"] * 3 == metrics["tii_virtual_total"]
    assert metrics["tap_virtual_per_task"] * 3 == metrics["tap_virtual_total"]

    file = BytesIO()
    torch.save(method.checkpoint(), file)
    file.seek(0)
    restored = HiDePrompt.from_state(torch.load(file, weights_only=True), hidden_size=4, length=3,
                                     vocab_size=7, head_rank=2, momentum=.1, device="cpu")
    assert restored.stage_count == 3
    torch.testing.assert_close(restored.route(queries), method.route(queries))
    torch.testing.assert_close(restored(queries), method(queries))
    torch.testing.assert_close(restored.head_delta(), method.head_delta())
    restored.begin_stage(seed=14, embedding_std=.1)
    method.begin_stage(seed=14, embedding_std=.1)
    torch.testing.assert_close(restored.train_prompt(1), method.train_prompt(1))
    method.finish_stage(*_observations(3), base_head, seed=24)
    restored.finish_stage(*_observations(3), base_head, seed=24)
    torch.testing.assert_close(restored.head_delta(), method.head_delta())
    torch.testing.assert_close(restored(queries), method(queries))


def test_token_replay_calibrates_a_foldable_head_from_aggregate_moments():
    method = HiDePrompt(4, 3, 7, head_rank=2)
    base_head = _base_head()
    method.begin_stage(seed=10, embedding_std=.1)
    head_before = base_head.weight.detach().clone()

    queries, readings, features, labels = _observations(0)
    hidden = features.clone().requires_grad_()
    logits = method.project(hidden, base_head)
    F.cross_entropy(logits, labels).backward()
    assert hidden.grad.norm() > 0
    assert base_head.weight.grad is None
    assert all(factor.dtype == torch.float32 for factor in method.head_parameters())
    assert method.head_parameters()[1].grad.norm() > 0

    with torch.inference_mode():
        metrics = method.finish_stage(queries, readings, features, labels, base_head, seed=20)
    assert metrics["tap_positions"] == 3
    assert metrics["tap_token_gaussians"] == 1
    assert metrics["tap_pooled_tokens"] == 1
    assert metrics["tap_ce_after"] < metrics["tap_ce_before"]
    assert method.head_delta().norm() > 0
    torch.testing.assert_close(base_head.weight, head_before)

    checkpoint = method.checkpoint()
    replay = checkpoint["token_moments"][0]
    assert replay["token_ids"].tolist() == [0, 4]
    assert replay["counts"].tolist() == [2, 1]
    torch.testing.assert_close(replay["means"], torch.stack((features[:2].mean(dim=0), features.mean(dim=0))))
    assert torch.all(replay["variances"] > 0)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        delta = method.head_delta()
    assert delta.dtype == torch.float32
    torch.testing.assert_close(method.project(features, base_head), F.linear(features, head_before + delta))

    base_head.to(dtype=torch.bfloat16)
    folded = F.linear(features.bfloat16(), (base_head.weight.float() + delta).bfloat16()).float()
    torch.testing.assert_close(method.project(features.bfloat16(), base_head), folded, atol=.01, rtol=.01)


def test_hide_softcaps_frozen_logits_before_the_residual_in_wtp_and_tap():
    method = HiDePrompt(4, 3, 7, head_rank=2)
    base_head = nn.Linear(4, 7)
    queries, readings, features, labels = _observations(0)
    with torch.no_grad():
        base_head.weight.zero_()
        base_head.bias.copy_(torch.arange(-3., 4.) * 10.)

    method.begin_stage(seed=10, embedding_std=.1)
    base_logits = base_head(features).detach().tanh()
    labels = torch.zeros_like(labels)
    initial_loss = F.cross_entropy(base_logits, labels)
    calibrated = method.finish_stage(queries, readings, features, labels, base_head, seed=20,
                                     postprocess_logits=torch.tanh)
    assert calibrated["tap_ce_before"] == pytest.approx(initial_loss.item())
    assert method.head_delta().norm() > 0.
    expected = base_logits + F.linear(features, method.head_delta())
    torch.testing.assert_close(method.project(features, base_head, postprocess_logits=torch.tanh), expected)


def test_single_position_prior_and_failed_calibration_leave_stage_retryable():
    method = HiDePrompt(4, 3, 7, head_rank=2)
    base_head = _base_head()
    method.begin_stage(seed=10, embedding_std=.1)
    queries, readings, features, labels = _observations(0)
    before = method.train_prompt(1).detach().clone()
    with torch.no_grad():
        base_head.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        method.finish_stage(queries[:1], readings[:1], features[:1], labels[:1], base_head, seed=20)
    assert method.stage_count == 1
    torch.testing.assert_close(method.train_prompt(1), before)
    torch.testing.assert_close(method.head_delta(), torch.zeros((7, 4)))
    with pytest.raises(RuntimeError, match="active"):
        method.checkpoint()

    metrics = method.finish_stage(queries[:1], readings[:1], features[:1], labels[:1], _base_head(), seed=20)
    assert metrics["tap_token_gaussians"] == 0
    assert metrics["tap_single_position_prior"] is True
    replay = method.checkpoint()["token_moments"][0]
    torch.testing.assert_close(replay["means"], torch.zeros((1, 4)))
    assert torch.all(replay["variances"] > 0)

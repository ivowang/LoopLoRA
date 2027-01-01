import pytest
import torch
from torch.nn import functional as F

from .policy import folded, merged, flatten, token_logps, grpo, advantages, Scheduled


def test_fold_has_lora_gradient_and_live_adapter():
    torch.manual_seed(31)
    x = torch.randn(11, 7, requires_grad=True)
    w = torch.randn(21, 7)
    a = torch.randn(2, 3, 7, requires_grad=True)
    b = torch.randn(2, 7, 3, requires_grad=True)
    q, k, v = w.chunk(3)
    ref = F.linear(x, torch.cat((q + b[0] @ a[0], k, v + b[1] @ a[1])))
    w_eff = merged(w, a.detach(), b.detach())
    out = folded(x, w_eff, a, b)
    torch.testing.assert_close(out, ref)
    g = torch.rand_like(out)
    for expected, actual in zip(
        torch.autograd.grad(ref, (x, a, b), g), torch.autograd.grad(out, (x, a, b), g), strict=True
    ):
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)


def test_shifted_packed_prompt_and_eos_no_cross_example():
    ids, pos, gold, sizes = flatten([([7, 8, 9], [3, 4, 0]), ([11], [2])])
    assert ids == [7, 8, 9, 3, 4, 11] and pos == [2, 3, 4, 5] and gold == [3, 4, 0, 2]
    assert sizes == [5, 1]
    with pytest.raises(ValueError):
        flatten([([], [3])])
    with pytest.raises(ValueError):
        flatten([([3], [])])


def test_token_lp():
    x = torch.randn(7, 9, requires_grad=True)
    head = torch.randn(16, 9)
    ids = torch.tensor([1, 3, 2, 11, 1, 2, 7])
    result = token_logps(x, head, ids)
    ref = F.log_softmax(x @ head.T, -1)[torch.arange(7), ids]
    torch.testing.assert_close(result, ref)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), x)[0], torch.autograd.grad(ref.sum(), x)[0]
    )


def test_rewards_relative_to_prompt():
    r = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    expected = torch.tensor([[1.0, -1.0, 1.0, -1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(advantages(r), expected, atol=3.0e-5, rtol=0.0)


def test_clipping_kl_and_token_weights():
    old = torch.tensor([-2.0, -2.0, -2.0, -2.0])
    curr = (old + torch.log(torch.tensor([2.0, 0.5, 0.9, 1.1]))).requires_grad_()
    adv = torch.tensor([1.0, -1.0, 1.0, 0.0])
    reference = curr.detach() - 0.5
    loss, kl, clipped = grpo(curr, old, reference, adv, beta=0.01)
    d = torch.exp(torch.tensor(-0.5)) + 0.5 - 1.0
    torch.testing.assert_close(kl, d.expand(4))
    torch.testing.assert_close(loss, torch.tensor([-1.2, 0.8, -0.9, 0.0]) + 0.01 * d)
    assert clipped.tolist() == [True, True, False, False]
    policy, *_ = grpo(curr, old, reference, adv, beta=0.0)
    torch.testing.assert_close(
        torch.autograd.grad(policy.sum(), curr)[0], torch.tensor([0.0, 0.0, -0.9, 0.0])
    )


def test_schedule():
    seq = Scheduled("seq")
    mix = Scheduled("mixed")
    assert len(seq) == len(mix) == 192
    for dom in ("math", "code", "if"):
        for steps in (seq, mix):
            ids = [i for group in steps for k, i in group if k == dom]
            assert ids == list(range(768))
            assert all(len(group) == 12 for group in steps)
        assert all(sum(k == dom for k, i in g) == 4 for g in mix)
    assert {k for k, i in seq[63]} == {"math"}
    assert {k for k, i in seq[64]} == {"code"}
    assert {k for k, i in seq[128]} == {"if"}

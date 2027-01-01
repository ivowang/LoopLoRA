import torch
import pytest

from .train import micro, batches, update, schedule, recipe


def samples():
    return [dict(uid=str(i), p=[0] * k, a=[0] * (i + 1)) for i, k in enumerate([4, 8, 1, 3, 2])]


def test_cap_alignment():
    rows = samples()
    assert [[s["uid"] for s in b] for b in micro(rows, 12)] == [["0"], ["1", "2"], ["3", "4"]]
    with pytest.raises(ValueError):
        list(micro(rows, 4))


def test_train_schedules():
    rows = [dict(uid=f"{d}-{i}", domain=d) for d in ("math", "code", "if") for i in range(768)]
    for arm in ("seq", "mixed"):
        sft = schedule(arm + "-sft", rows)
        rl = schedule(arm + "-rl", rows)
        assert sft == rl and len(rl) == 192
        for dom in ("math", "code", "if"):
            assert [r["uid"] for b in rl for r in b if r["domain"] == dom] == [
                f"{dom}-{i}" for i in range(768)
            ]
    assert len(schedule("warm", [r for r in rows if int(r["uid"].split("-")[-1]) < 384])) == 96


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(0.0))
        self.device = "cpu"

    def logps(self, rows, reference=False, recompute=False):
        if reference:
            assert not torch.is_grad_enabled()
        par = self.a.detach() * 0 if reference else self.a
        return torch.cat(
            [torch.nn.functional.logsigmoid((par + 0.1) * torch.tensor(t)) for p, t in rows]
        )

    def refold(self):
        pass


def test_update_equally_weights_responses_and_respects_microbatches():
    for cap in (5, 128):
        policy = Tiny()
        opt = torch.optim.SGD(policy.parameters(), lr=0.1)
        rows = [dict(uid="a", p=[0], a=[1]), dict(uid="b", p=[1], a=[-1] * 5)]
        expected = torch.sigmoid(torch.tensor(-0.1)) - 0.5
        u = update(policy, opt, rows, False, cap)
        assert u["tokens"] == 6
        torch.testing.assert_close(policy.a, 0.1 * expected)
        assert u["micro"] == (1 if cap > 6 else 2)


def test_rl_one_step_positive_reward_stopped_and_failed():
    policy = Tiny()
    opt = torch.optim.SGD(policy.parameters(), lr=0.1)
    rows = [
        dict(
            p=[1],
            a=[1] if i % 2 else [-1] * 2,
            old=[-0.64] if i % 2 else [-0.74] * 2,
            adv=float(1 if i % 2 else -1),
        )
        for i in range(8)
    ]
    u = update(policy, opt, rows, True, 4)
    assert 0.04 < float(policy.a.detach()) < 0.06
    assert u["kl"] == 0.0 and u["clipped"] == 0.0


def test_reward_flags():
    vals = [True, False] * 4 + [False] * 8 + [True] * 8
    assert batches(vals) == {"mixed": 1 / 3, "all_wrong": 1 / 3, "all_right": 1 / 3, "reward": 0.5}
    with pytest.raises(ValueError):
        batches(vals[:-1])


def test_objective_matching():
    for loss in ("sft", "rl"):
        seq = recipe("seq-" + loss)
        mix = recipe("mixed-" + loss)
        assert seq == mix

"""Full-vector addition must be done before choosing the rival, not by adding unrelated gaps."""
import pytest
import torch


def test_additive_outcomes_and_ties_across_all_competitors():
    from experiments.loop_continuation.addition import evaluate
    # target 0, true wrong token 1. Both isolated changes still pick 0.
    z = torch.tensor([
        [[0, 2, -1], [0, 2, -1], [0, 2, -1], [0, 2, -1], [0, 2, -1]],   # nn
        [[0,-4, -3], [0,-1, -2], [0,-4, -1], [0,-1, -2], [0,-1, -5]],   # on
        [[0,-2, -4], [0,-1, -3], [0,-3, -1], [0,-1, -3], [0,-5, -1]],   # no
        [[0,-4, -3], [0,-3, -2], [0,-4, -3], [0,-2, -2], [0,-4, -4]],   # oo
    ], dtype=torch.bfloat16)
    y = torch.tensor([0,0,0,0,0])
    w = torch.ones(5, dtype=torch.long)
    records = evaluate(z, y, w)
    assert [r["top"] for r in records] == ["correct", "same", "other", "tie", "correct"]
    assert [r["fixed_add"] for r in records] == [2.,-1.,3.,0.,2.]
    assert [r["gap_add"] for r in records] == [2.,-1.,-1.,0.,2.]
    assert [r["gap_nn"] for r in records] == [-2.] * 5
    # Adding separately minimized margins would give -2 for the last question.
    assert records[-1]["gap_on"] + records[-1]["gap_no"] - records[-1]["gap_oo"] == -2
    assert records[-1]["fixed_nn"] - records[-1]["fixed_add"] == -4
    # A configuration-specific additive logit constant must cancel.
    assert evaluate(z + torch.arange(4)[:,None,None], y, w) == records


def test_actual_rival_and_old_target_must_be_strict_winners():
    from experiments.loop_continuation.addition import evaluate
    z = torch.tensor([[[1.,2.,0.]], [[0.,1.,1.]], [[0.,1.,1.]], [[2.,1.,1.]]])
    y = torch.tensor([0])
    with pytest.raises(ValueError):
        evaluate(z, y, torch.tensor([2]))
    for where in [0,3]:
        bad = z.clone()
        bad[where, 0, :2] = 2.
        with pytest.raises(ValueError):
            evaluate(bad, y, torch.tensor([1]))
    z[1,0,0] = float("nan")
    with pytest.raises(ValueError):
        evaluate(z, y, torch.tensor([1]))


def test_random_vectors_match_scalar_fixed_word_decomposition():
    from experiments.loop_continuation.addition import evaluate
    gen = torch.Generator().manual_seed(71)
    z = torch.randn(4,11,31, generator=gen, dtype=torch.float64)
    y, w = torch.arange(11), torch.arange(11)+1
    z[0,y,w] = 10.
    z[3,y,y] = 10.
    for j,r in enumerate(evaluate(z, y, w)):
        combined = z[1,j] + z[2,j] - z[3,j]
        assert r["fixed_add"] == pytest.approx(float(combined[j]-combined[j+1]))
        assert r["gap_add"] == pytest.approx(float(combined[j])-max(float(s) for k,s in enumerate(combined) if k!=j))

def test_collect_keeps_original_batch_order_when_lengths_sort_and_prefix_is_reused(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from experiments.loop_continuation import addition
    from looplora.training import Encoded

    class CpuTorch:
        def device(self, *args):
            return "cpu"

        def __getattr__(self, attr):
            return getattr(torch, attr)

    monkeypatch.setattr(addition, "torch", CpuTorch())
    # Question 1 is shorter, so its labels come first although q0 is supplied first.
    examples = [Encoded([1, 1, 2, 1, 0], [1, 0]), Encoded([2, 2, 0], [0])]
    cases = {(3, 0): dict(pos=1, checks=[-3, 4, 5, 6]),
             (3, 1): dict(pos=0, checks=[-3, 4, 5, 6]),
             (4, 0): dict(pos=1, checks=[-3, 4, 5, 6])}
    monkeypatch.setattr(addition.factorial, "cases", lambda d,i: cases)
    emitted = np.array([[-1,-1], [2,2], [2,-1]])
    def states(g):
        return torch.tensor([float(g),-10.,0.]).expand(2,5,3)

    class Router:
        backend = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=3), project=lambda h: h)
        def chain(self, batch, i, k):
            assert i == k
            return None, states(6 if i == 2 else -3), i
        def finish(self, old, last):
            assert (old == 2) != (last == 2)
            return states(4 if old == 2 else 5)

    rows, meta = addition.collect(Router(), 2, {"length": np.array([2,1])}, examples, emitted)
    assert (meta["pairs"], meta["full"], meta["last"]) == (3, 3, 4)
    assert [(r["k"], r["q"]) for r in rows] == sorted(cases)
    assert all(r["gap_add"] == 3 and r["top"] == "correct" for r in rows)

from importlib import import_module
import torch
import pytest
from looplora import training
from looplora.backends import load_backend

PACKAGE = "experiments.loop-interventions-seed11"


def test_tokens_after_truncation():
    source = import_module(f"{PACKAGE}.inputs")
    tok = load_backend("toy", "cpu", torch.float32).tokenizer
    row = {"prompt": "123456789", "target": "ABC"}
    p, a = source.token_pair(tok, row, 5, 2)
    assert p == training.prompt_ids(tok, row["prompt"], 3)
    assert a == tok.encode("AB")
    assert source.token_pair(tok, row, 20, 6)[1] == tok.encode("ABC")
    with pytest.raises(ValueError):
        source.token_pair(tok, dict(row, target=""), 5, 2)


def test_repeated_effective_prompts_are_removed_across_models():
    source = import_module(f"{PACKAGE}.inputs")
    questions = [((1,), (2,)), ((3,), (4,)), ((1,), (7,)), ((9,), (8,)), ((5,), (6,))]
    used = [{(3,)}, {(8,)}]
    assert source.reserve(questions, used, 2) == [0, 4]
    assert source.reserve([((9,), (2,))], used, 1) == []
    with pytest.raises(ValueError):
        source.reserve([((1,),)], used, 1)


def toy_batch():
    be = load_backend("toy", "cpu", torch.float32)
    items = [training.Encoded([1, 15, 24, 8, 2], [8, 2]), training.Encoded([1, 3, 7], [7])]
    return be, training.pack_examples(items, 0, "cpu")


def test_pathwise_signs_split_batch_and_recover_tied_direction():
    cal = import_module(f"{PACKAGE}.directions")
    be, batch = toy_batch()
    g = torch.Generator().manual_seed(141)
    main = cal.positions(be, batch, 4)
    cotangent = torch.randn(main.shape, generator=g)
    signs = cal.draw_signs(be, 2, 2, g)
    rows = cal.vjp(be, batch, 4, main, cotangent, signs)
    assert rows.shape == (4, 2, 4, 2, 64)
    weights = [getattr(t.parent, t.attribute).weight.requires_grad_(True) for t in be.targets()]
    # Direct weight gradients on separate examples, including padding in the second row.
    for j, sl in enumerate((slice(2), slice(2, 3))):
        score = (cal.positions(be, batch, 4)[sl] * cotangent[sl]).sum()
        grad = torch.autograd.grad(score, weights)
        for l, value in enumerate(grad):
            torch.testing.assert_close(rows[l, j].sum(0), signs[l][j] @ value, atol=3e-6, rtol=2e-5)
    assert all(w.grad is None for w in weights)
    assert torch.equal(cal.positions(be, batch, 4), main)


def test_cotangents_match_log_mixture_autograd():
    cal = import_module(f"{PACKAGE}.directions")
    be, batch = toy_batch()
    states = {d: cal.positions(be, batch, d) for d in (2, 3, 4)}
    g = torch.Generator().manual_seed(9)
    t = cal.targets(be, states, g, chunk=2)
    for i in range(6):
        h = {d: x.clone().requires_grad_() for d, x in states.items()}
        p = {d: be.project(x).softmax(-1) for d, x in h.items()}
        lp = (sum(p.values()) / 3).gather(1, t.mix_ids[:, i:i+1]).log().sum()
        gradients = torch.autograd.grad(lp, tuple(h.values()), retain_graph=True)
        for d, ref in zip(h, gradients, strict=True):
            torch.testing.assert_close(ref, t.mix[d][i])
        ref = torch.autograd.grad(p[4].gather(1, t.ids[4][:, i:i+1]).log().sum(), h[4])[0]
        torch.testing.assert_close(ref, t.single[4][i])


def test_exact_gram_ordering_and_per_call_terms():
    cal = import_module(f"{PACKAGE}.directions")
    g = torch.Generator().manual_seed(483)
    rows = torch.randn((4, 3, 4, 8, 32), generator=g)
    mats = cal.path_moments(rows)
    for key, x in (("tied", rows.sum(2)), ("local", rows[:, :, -1]), ("diag", rows)):
        y = x.reshape(4, -1, 32)
        expected = y.mT @ y
        torch.testing.assert_close(mats[key], expected)
        q, values, trace = cal.leading(mats[key], 8)
        torch.testing.assert_close((q.mT @ q).double(), torch.eye(8).double().expand(4, -1, -1))
        torch.testing.assert_close((expected.double() @ q), q * values[:, None], rtol=1e-6, atol=2e-5)
        torch.testing.assert_close(trace, y.double().square().sum((-1, -2)))
    with pytest.raises(ValueError):
        cal.leading(mats["local"] * 0, 8)


def test_bases_on_toy_are_fresh_and_no_optimizer_is_used():
    cal = import_module(f"{PACKAGE}.directions")
    be, batch = toy_batch()
    state = {k: t.clone() for k, t in be.model.state_dict().items()}
    mats, counts = cal.calibration_batch(be, batch, 3, 12)
    assert set(mats) == {"activation", "local", "tied", "diag", "joint", "prediction", "multi-local"}
    assert counts == (3, 24)
    for key, gram in mats.items():
        assert gram.shape == (4, 64, 64)
        assert torch.isfinite(gram).all()
        assert (gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0).all()
    torch.testing.assert_close(mats["activation"][0], mats["activation"][1])
    assert all(torch.equal(state[k], v) for k, v in be.model.state_dict().items())
    assert all(p.grad is None and not p.requires_grad for p in be.model.parameters())


def test_calibration_schedule_visits_each_example_once():
    cal = import_module(f"{PACKAGE}.calibrate")
    lengths = [14, 1, 12, 43, 9, 23, 8, 4, 32]
    groups = cal.partition(lengths, budget=50, maximum=4)
    assert sorted(i for group in groups for i in group) == list(range(len(lengths)))
    assert all(len(group) * max(lengths[i] for i in group) <= 50 and 0 < len(group) <= 4 for group in groups)
    with pytest.raises(ValueError):
        cal.partition([51, 1], budget=50, maximum=2)


def test_calibration_receipt_rejects_mismatched_axes_or_signs():
    cal = import_module(f"{PACKAGE}.calibrate")
    k = 8
    sample = {"stage": "a"}
    q = torch.eye(12, dtype=torch.float64)[None, :, :8].repeat(5, 1, 1)
    data = {t: q.clone() for t in cal.KINDS}
    keys = [str(i) for i in range(5)]
    record = dict(identity=sample, keys=keys, bases=data)
    cal.validate(record, sample, keys, k)
    with pytest.raises(ValueError):
        cal.validate(record, {"stage": "b"}, keys, k)
    with pytest.raises(ValueError):
        cal.validate(record, sample, keys[::-1], k)
    data["diag"][0, 0, 0] = 0.
    with pytest.raises(ValueError):
        cal.validate(record, sample, keys, k)


def test_inkling_replay_bypasses_outer_module_hooks():
    from types import SimpleNamespace
    from torch import nn
    from looplora.inkling import InklingBackend
    from torch.utils.checkpoint import checkpoint
    cal = import_module(f"{PACKAGE}.directions")

    class Inner(nn.Module):
        def forward(self, x, cache_offset=0):
            seen.append(be.step)
            return x.sin()

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Inner()

        def forward(self, x, cache_offset=0):
            return checkpoint(self.self_attn, x, cache_offset=cache_offset, use_reentrant=False)

    be = object.__new__(InklingBackend)
    be.core_start, be.core_end, be.step = 0, 1, 1
    be.model = SimpleNamespace(model=SimpleNamespace(layers=[Block()]))
    layer = be.model.model.layers[0]
    seen = []
    value = torch.randn(3, requires_grad=True)
    with cal.replay_steps(be):
        v = value
        for step, offset in enumerate([0, 18, 30], 1):
            be.step = step
            v = layer(v, cache_offset=offset)
        torch.autograd.grad(v.sum(), value)
    assert seen == [1, 2, 3, 3, 2, 1]

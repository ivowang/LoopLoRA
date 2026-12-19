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


def test_conditioned_rotation_preserves_all_pairwise_grams_and_changes_directions():
    op = import_module(f"{PACKAGE}.updates")
    generator = torch.Generator().manual_seed(42)
    a = torch.randn(7, 100, generator=generator, dtype=torch.float64)
    d = torch.randn(100, 15, generator=generator, dtype=torch.float64)
    d = torch.cat([d, d[:, :5]], 1)
    t = op.rotate(a, d, 9)
    assert torch.equal(t, op.rotate(a, d, 9))
    assert not torch.allclose(d, t)
    assert not torch.allclose(t, op.rotate(a, d, 10))
    torch.testing.assert_close(d.T @ d, t.T @ t, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(a @ d, a @ t, atol=1e-11, rtol=1e-11)
    with pytest.raises(ValueError):
        op.rotate(a, d[:50], 9)


def test_rotation_is_unbiased_in_the_orthogonal_complement():
    op = import_module(f"{PACKAGE}.updates")
    a = torch.eye(8, dtype=torch.float64)[:2]
    d = torch.eye(8, dtype=torch.float64)[:, 2:4]
    z = torch.stack([op.rotate(a, d, i) for i in range(400)])
    assert z.mean(0).abs().max() < 0.08
    assert (z[:, 2:].square().mean(0) - 1/6).abs().max() < 0.04


def test_append_and_factor_differences_include_changes_in_old_scales():
    op = import_module(f"{PACKAGE}.updates")
    g = torch.Generator().manual_seed(1)
    rows = [dict(a=torch.randn(4, 64, generator=g), b=torch.randn(32, 4, generator=g),
                 c=torch.tensor([i+0.5])) for i in range(2)]
    for label in ["lora", "sd-lora", "inflora", "o-lora", "without-fisher", "ours-rank8"]:
        def state(v):
            if label == "inflora":
                return {"updates": [(p["a"], p["b"]) for p in v]}
            return {"all": {"branches": v}}

        old = [dict(rows[0], c=torch.tensor([1.9]))]
        new = rows[-1:] if label == "lora" else rows
        a, b = op.displacement(label, state(old), state(new))

        def dense(v):
            def scale(p):
                if label == "sd-lora":
                    return float(p["c"])
                return 8 if label == "o-lora" else 1
            return sum((scale(p) * p["b"].double()) @ p["a"].double() for p in v)

        torch.testing.assert_close(b @ a, dense(new) - dense(old), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        op.displacement("o-lora", state(old), state([rows[1], rows[0]]))


def test_conditioned_cuts_with_repeated_q_v_input():
    op = import_module(f"{PACKAGE}.updates")
    g = torch.Generator().manual_seed(24)
    q = torch.linalg.qr(torch.randn(256, 8, generator=g, dtype=torch.float64)).Q
    a = [torch.randn(8, 256, generator=g, dtype=torch.float64) for _ in range(2)]
    b = [torch.randn(40, 8, generator=g, dtype=torch.float64) for _ in range(2)]
    y = op.rotate(torch.cat(a), torch.cat([q, q], 1), 37)
    torch.testing.assert_close(y[:, :8], y[:, 8:])
    left, right = [], []
    for i in range(2):
        x, cut, scale = op.excise(a[i], b[i], q)
        x0, c0, s0 = op.excise(a[i], b[i], y[:, 8*i:8*i+8])
        assert 0 < cut < 1 and scale > 1
        assert abs(scale-s0) + abs(cut-c0) < 1e-12
        torch.testing.assert_close(torch.linalg.norm(b[i] @ x), torch.linalg.norm(b[i] @ a[i]))
        torch.testing.assert_close(x @ q, torch.zeros_like(x @ q), rtol=0, atol=1e-12)
        left.append(b[i] @ x)
        right.append(b[i] @ x0)
    torch.testing.assert_close(torch.cat(left) @ torch.cat(left).T, torch.cat(right) @ torch.cat(right).T)


def test_raw_and_scaled_state_restore_are_separate_from_the_anchor():
    op = import_module(f"{PACKAGE}.updates")
    g = torch.Generator().manual_seed(300)
    xs = [dict(a=torch.randn(8, 48, generator=g), b=torch.randn(12, 8, generator=g)) for _ in range(4)]
    start = {"q": {"all": {"branches": xs[:1], "history": []}}}
    end = {"q": {"all": {"branches": xs, "history": []}}}
    source = torch.cat([r["a"] for r in xs[1:]])
    out = op.rewrite(start, end, {"q": source.double() * 0.15})
    assert len(start["q"]["all"]["branches"]) == 1
    assert torch.equal(end["q"]["all"]["branches"][1]["a"], source[:8])
    torch.testing.assert_close(out["q"]["all"]["branches"][2]["a"], source[8:16]*0.15)
    for j in range(4):
        assert torch.equal(out["q"]["all"]["branches"][j]["b"], xs[j]["b"])


def test_checks_use_deployed_factor_rounding_before_residual():
    op = import_module(f"{PACKAGE}.updates")
    g = torch.Generator().manual_seed(123)
    q = torch.linalg.qr(torch.randn(256, 8, generator=g, dtype=torch.float64)).Q
    a = torch.randn(8, 256, generator=g).double()
    b = torch.randn(64, 8, generator=g).double()
    p = op.excise(a, b, q)
    c = op.excise(a, b, op.rotate(a, q, 113))
    err = op.check_match(a, p, c)
    def gram(u):
        f = a - u[0].float().double()/u[-1]
        return f @ f.T
    assert abs(err[-1] - float(torch.linalg.norm(gram(p) - gram(c))/torch.linalg.norm(gram(p)))) < 1e-14


def test_plan_separates_matched_controls_and_signs():
    ev = import_module(f"{PACKAGE}.evaluate")
    for m, d in (("ouro", 4), ("inkling", 3)):
        labels = ev.conditions(m, "primary")
        assert len(labels) == len(set(labels)) == 42
        assert "zero" in labels and "raw" in labels
        assert sum(k.startswith("joint.") for k in labels) == 4
        assert len(ev.conditions(m, "gain")) == 3*41
        assert not set(labels) & set(ev.conditions(m, "gain"))
        assert len(ev.conditions(m, "coupled")) == (32 if m == "ouro" else 0)
        signs = ev.signed(d)
        assert len(signs) == 2**d and len(set(signs)) == len(signs)
        z = torch.tensor(signs).double()
        torch.testing.assert_close(z.T @ z / len(z), torch.eye(d, dtype=torch.float64))


def test_terminal_only_forced_readout_respects_lengths_and_head():
    ev = import_module(f"{PACKAGE}.evaluate")
    be, _ = toy_batch()
    be.model.double()  # Compare the metric independently of FP32 head batch-shape rounding.
    pairs = [([3, 10, 1], [17, 25, 77]), ([1], [22]), ([5, 23, 2, 6, 7, 8], [9, 26])]
    plan = ev.PrefixBatch(be, pairs, tokens=12, max_rows=5)
    states = plan.hidden(be, 4)
    assert states.shape == (6, 64)
    scores = plan.metrics(be, states, states, chunk=4)
    results = []
    for p, a in pairs:
        item = training.pack_examples([training.Encoded(p + a, a)], 0, "cpu")
        logits, gold = training.target_logits(be, item, 4)
        results.append(torch.nn.functional.cross_entropy(logits.double(), gold))
    torch.testing.assert_close(torch.tensor(scores["nll"]), torch.stack(results), atol=1e-4, rtol=1e-5)
    assert scores["kl"].max() < 1e-12
    other = states * 0.7
    scores = plan.metrics(be, states, other, chunk=2)
    lp = be.project(states).double().log_softmax(-1)
    lq = be.project(other).double().log_softmax(-1)
    expected = (lp.exp() * (lp-lq)).sum(-1)
    values = torch.stack([x.mean() for x in expected.split([3, 1, 2])])
    torch.testing.assert_close(torch.tensor(scores["kl"]), values)


def test_switch_per_call_injects_across_every_layer_and_returns_original():
    ev = import_module(f"{PACKAGE}.evaluate")
    be, batch = toy_batch()
    layers = ev.linears(be)
    old = {k: l.weight.detach().clone() for k, l in layers.items()}
    pos = {k: w + 0.03 * torch.randn_like(w) for k, w in old.items()}
    ref = be.hidden(batch.ids, batch.attention, 3)
    with ev.switched(be, {0: old, 1: pos}, (1,0,1)):
        first = be.hidden(batch.ids, batch.attention, 3)
    assert torch.equal(ref, be.hidden(batch.ids, batch.attention, 3))
    assert not torch.equal(ref, first)
    def control(j):
        def set_weights(_module, _args):
            for k, layer in layers.items():
                layer.weight.copy_(old[k] if be.step == 2 else pos[k])
        return set_weights
    h = be.model.core[0].register_forward_pre_hook(control(0))
    try:
        expected = be.hidden(batch.ids, batch.attention, 3)
    finally:
        h.remove()
    torch.testing.assert_close(first, expected, rtol=0, atol=0)


def test_paired_generation_keeps_continuous_metrics_and_checks_id_order():
    gen = import_module(f"{PACKAGE}.generate")
    rows = [dict(id="x", target="abcd"), dict(id="y", target="acde")]
    text = ["abcd", "abde"]
    items = gen.records(rows, text, ["stop", "length"])
    values, score = gen.score("Py150", rows, items)
    assert list(values) == [1., .75] and score["score"] == .875
    with pytest.raises(ValueError):
        gen.score("Py150", rows, items[::-1])
    with pytest.raises(ValueError):
        gen.records(rows, text, ["stop", "error"])
    with pytest.raises(ValueError):
        gen.records(rows, text[:1], ["stop"])


def test_primary_generation_matches_teacher_forcing_inventory():
    gen = import_module(f"{PACKAGE}.generate")
    ev = import_module(f"{PACKAGE}.evaluate")
    for m in ("inkling", "ouro"):
        items = gen.inventory(m)
        assert len(items) == 44
        assert items["repeat-zero"] == items["zero"]
        assert items["repeat-raw"] == items["raw"]
        for name, value in ev.conditions(m, "primary").items():
            assert items[name] == value
        assert all(v[-1] is None for v in items.values())


@pytest.mark.parametrize("style", ["causal", "boolean", "additive"])
def test_attention_rule_matches_torch_math_with_mask(style):
    j = import_module(f"{PACKAGE}.jacobian")
    from torch.autograd import forward_ad as fw
    g = torch.Generator().manual_seed(89)
    x = [torch.randn((2, n, 10, 4), generator=g, dtype=torch.float64) for n in (4, 2, 2)]
    dx = [torch.randn(t.size(), generator=g, dtype=torch.float64) for t in x]
    mask = torch.ones(10, 10, dtype=torch.bool).tril()[None, None].expand(2, 1, 10, 10).clone()
    mask[0, :, 3] = False
    attn = None if style == "causal" else mask if style == "boolean" else torch.zeros_like(
        mask, dtype=torch.float64).masked_fill(~mask, -float("inf"))
    opts = dict(is_causal=style == "causal", attn_mask=attn, scale=0.328, enable_gqa=True)
    bare = torch.nn.functional.scaled_dot_product_attention
    with fw.dual_level():
        primals = [fw.make_dual(xi, dxi) for xi, dxi in zip(x, dx)]
        y, dy = fw.unpack_dual(j.sdpa(*primals, **opts))
    torch.testing.assert_close(y, bare(*x, **opts), atol=0, rtol=0)
    eps = 1e-5
    def out(step):
        return bare(*(xi + step*dxi for xi, dxi in zip(x, dx)), **opts)
    torch.testing.assert_close(dy, (out(eps)-out(-eps))/(2*eps), rtol=1e-7, atol=3e-9)


def test_pooled_response_matrix_invariant_to_constant_logits_and_sign_average():
    j = import_module(f"{PACKAGE}.jacobian")
    g = torch.Generator().manual_seed(101)
    logits = torch.randn((3, 12), dtype=torch.float64, generator=g)
    v = torch.randn((3, 4, 12), dtype=torch.float64, generator=g)
    p = logits.softmax(-1)
    expected = v @ (torch.diag_embed(p) - p.unsqueeze(-1) @ p.unsqueeze(-2)) @ v.mT
    received = j.gram(logits, v)
    torch.testing.assert_close(received, expected, rtol=1e-10, atol=1.e-12)
    torch.testing.assert_close(j.gram(logits, v + v[..., :1]), received)
    actual = j.validate(received)
    assert 0 <= actual["rho"] <= 4 and actual["sign_error"] < 1.e-11
    invalid = received.clone()
    invalid[0, 1, 0] = 17.
    with pytest.raises(ValueError):
        j.validate(invalid)


def test_joint_jvp_matches_direct_perturbation_and_kl_limit():
    j = import_module(f"{PACKAGE}.jacobian")
    ev = import_module(f"{PACKAGE}.evaluate")
    be, _ = toy_batch()
    be.model.double()
    plan = ev.PrefixBatch(be, [([1, 3, 9], [7, 8]), ([1, 8, 88, 15], [28])], 25)
    g = torch.Generator().manual_seed(63)
    delta = {k: torch.randn(v.weight.shape, dtype=torch.float64, generator=g) * 0.04
             for k, v in ev.linears(be).items()}
    ref = plan.hidden(be, 4)
    tangents = [j.derivative(be, plan, ref, delta, s) for s in torch.eye(4).int().tolist()]
    all_steps = j.derivative(be, plan, ref, delta, (1, 1, 1, 1))
    torch.testing.assert_close(sum(tangents), all_steps, rtol=1e-9, atol=1e-10)
    values = j.measure(be, plan, ref, tangents, chunk=1)
    assert values.shape == (2, 4, 4)
    old = {k: l.weight.detach().clone() for k, l in ev.linears(be).items()}
    eps = 1.e-4
    w = {k: old[k] + eps*delta[k] for k in old}
    with ev.switched(be, {1: w}, (1, 1, 1, 1)):
        actual = plan.metrics(be, ref, plan.hidden(be, 4))
    torch.testing.assert_close(values.sum((1, 2)), torch.tensor(actual["kl"])*2/eps**2, rtol=5.e-4, atol=1.e-6)
    assert torch.equal(ref, plan.hidden(be, 4))
    with pytest.raises(ValueError):
        j.derivative(be, plan, ref * 2, delta, (1, 0, 0, 0))


def test_saved_generation_receipts_are_bound_to_predictions(tmp_path):
    ev = import_module(f"{PACKAGE}.evaluate")
    p = tmp_path / "joint.r1.json"
    pred = tmp_path / "predictions" / p.name
    pred.parent.mkdir()
    pred.write_text("[]")
    ev.run.write_json(p, {"identity": {"label": "q"}, "predictions": ev.inp.sha(pred)})
    assert ev.saved(p, {"label": "q"})
    pred.write_text("[42]")
    with pytest.raises(ValueError):
        ev.saved(p, {"label": "q"})


def test_geometry_after_rounding_and_float_residual_against_dense():
    ev = import_module(f"{PACKAGE}.evaluate")
    g = torch.Generator().manual_seed(763)
    be, b = toy_batch()
    old = {k: l.weight.clone().bfloat16() for k, l in ev.linears(be).items()}
    end = {k: w + torch.randn(w.shape, generator=g).bfloat16() for k, w in old.items()}
    x = {k: w + torch.randn(w.shape, generator=g).bfloat16() for k, w in old.items()}
    geom = ev.fold_energy(old, end, x)
    for field, weights in (("retained", old), ("change", end)):
        expected = [float((x[k].double()-v.double()).square().sum()) for k, v in weights.items()]
        assert geom[field] == pytest.approx(expected, rel=1e-12)
    factors = {k: (torch.randn(3, 64, generator=g)*0.1, torch.randn(64, 3, generator=g)*0.1) for k in old}
    with ev.additive(be, factors):
        actual = be.hidden(b.ids, b.attention, 3)
    for k, l in ev.linears(be).items():
        a, c = factors[k]
        l.weight.add_(c @ a)
    torch.testing.assert_close(actual, be.hidden(b.ids, b.attention, 3), rtol=2e-5, atol=2e-6)


def test_fp32_numerical_reference_has_local_accuracy_and_a_bounded_error():
    numeric = import_module(f"{PACKAGE}.numerical")
    ev = import_module(f"{PACKAGE}.evaluate")
    be, _ = toy_batch()
    g = torch.Generator().manual_seed(143)
    plan = ev.PrefixBatch(be, [([1, 3, 9], [22]), ([1, 8, 4, 11], [30])], 20)
    delta = {k: torch.randn(v.weight.shape, generator=g) * 0.05 for k, v in ev.linears(be).items()}
    result = numeric.check(be, plan, delta, 4)
    assert 0 <= result["additivity"] < 1e-5
    assert result["best_relative_error"] < 0.005
    assert result["best_kl_error"] < 0.005


def test_fp32_router_freezes_indices_but_keeps_gating_gradients():
    numeric = import_module(f"{PACKAGE}.numerical")
    from types import SimpleNamespace
    g = torch.Generator().manual_seed(12)
    router = SimpleNamespace(weight=torch.randn(7, 6, generator=g), hidden_dim=6,
                             score_fn=torch.sigmoid, routed_scaling_factor=1.23)
    x = torch.randn(5, 6, generator=g, requires_grad=True)
    labels = torch.tensor([[2, 6], [2, 5], [1, 3], [4, 5], [0, 1]])
    logits, weights, new = numeric.fixed(router, x, labels)
    assert torch.equal(new, labels)
    torch.testing.assert_close(weights.sum(-1), torch.full((5,), 1.23))
    assert torch.autograd.grad(weights[:, 0].sum(), x)[0].norm() > 1e-5


def test_directional_registry_keeps_baselines_and_projections_separate():
    t = import_module(f"{PACKAGE}.tangent")
    assert list(t.variants("lora")) == ["raw"]
    assert list(t.variants(t.inp.BASE)) == ["raw", *t.op.DIRECTIONS]
    with pytest.raises(ValueError):
        t.variants("unknown")


def test_differentiated_native_terminal_logits_recover_the_common_derivative():
    t = import_module(f"{PACKAGE}.tangent")
    g = torch.Generator().manual_seed(321)
    be, _ = toy_batch()
    plan = t.ev.PrefixBatch(be, [([1, 3, 9], [22, 5]), ([1, 5, 8, 4, 11], [30])], 8)
    factors = {k: (torch.randn(3, 64, generator=g).double()*0.1, torch.randn(64, 3, generator=g).double()*0.1)
               for k in t.ev.linears(be)}
    delta = t.dense(factors, "cpu")
    ref = plan.hidden(be, 3)
    val, summary, check = t.analyze(be, plan, ref, delta, 3, verify=True)
    assert val.shape == (2, 3, 3)
    assert summary["S"] > 0 and summary["J"] > 0
    assert 0 <= check["logits"] < 1e-5 and 0 <= check["hidden"] < 1e-5
    assert t.analyze(be, plan, ref, delta, 3)[2] is None
    for k, (a, b) in factors.items():
        torch.testing.assert_close(delta[k], (b @ a).float())


def test_switches_computed_on_constant_old_prefix_batches():
    ev = import_module(f"{PACKAGE}.evaluate")
    be, _ = toy_batch()
    old = [([1, 2], [17, 42]), ([1, 3, 4], [21]), ([1, 10], [5])]
    new = [([1, 11, 12, 13], [8]), ([1, 14], [15])]
    both = ev.PrefixBatch(be, old + new, 8, split=len(old))
    old_only = ev.PrefixBatch(be, old, 8)
    for (x, a, b, c), (u, h, i, j) in zip(old_only.groups, both.groups):
        for left, right in [(x.ids, u.ids), (x.attention, u.attention), (a,h), (b,i), (c,j)]:
            assert torch.equal(left, right)
    assert torch.equal(old_only.hidden(be, 3), both.hidden(be, 3)[:old_only.count])
    assert both.lengths == [2, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        ev.PrefixBatch(be, old, 8, split=4)


def test_all_signs_directly_injected_and_unequal_length_kl_reduced_per_answer():
    t = import_module(f"{PACKAGE}.tangent")
    numeric = import_module(f"{PACKAGE}.numerical")
    be, _ = toy_batch()
    g = torch.Generator().manual_seed(143)
    plan = t.ev.PrefixBatch(be, [([1, 3, 9], [22]), ([1, 8, 4, 11], [30, 9, 3, 2, 15, 12, 2])], 20)
    delta = {k: torch.randn(v.weight.shape, generator=g) * 0.05 for k, v in t.ev.linears(be).items()}
    result = numeric.check(be, plan, delta, 4)
    assert result["best_kl_error"] < 0.005
    assert result["direct_signs"]["count"] == 16
    assert result["direct_signs"]["mean_error"] < 1.e-5
    assert result["direct_signs"]["worst_error"] < 1.e-4
    ref = plan.hidden(be, 4)
    _, summary, check = t.analyze(be, plan, ref, delta, 4, verify=True)
    assert check["metric"] < 1.e-5
    assert check["full"] == pytest.approx(summary["J"], rel=1.e-5)


def test_full_design_with_parallel_slices_preserves_primary_priority(monkeypatch):
    ev = import_module(f"{PACKAGE}.evaluate")
    monkeypatch.setattr(ev, "stages", lambda m, _: [("trace", 6), ("trace", 7)])
    monkeypatch.setattr(ev.inp, "order", lambda m, b: list(range(8)))
    plan = list(ev.jobs("ouro", None, ["primary", "calls", "stress"]))
    assert [x[-1] for x in plan] == ["primary"] * 2 + ["calls"] * 12 + ["stress"]
    assert plan[-1][1:3] == (6, 8)
    for model in ev.inp.MODELS:
        all_values = ev.conditions(model, "gain")
        chunks = [ev.subset(model, "gain", [level]) for level in ev.GRID]
        assert set().union(*chunks) == set(all_values)
        assert sum(map(len, chunks)) == len(all_values)
        assert ev.subset(model, "primary", [25]) == ev.conditions(model, "primary")

"""The drift protocol compares distributions at fixed teacher-forced answer positions."""

from importlib import import_module

import numpy as np
import pytest
import torch

STUDY = "experiments.refinement-drift-seed11"
measure = import_module(STUDY + ".measure")


def discrete(old, new):
    """Independent reference. Inputs are two [depth,vocabulary] probability tables."""
    q, r = old / len(old), new / len(new)
    p, s = q.sum(0), r.sum(0)
    posterior, later = q / p, r / s
    return {
        "J": (q * np.log(q / r)).sum(),
        "M": (p * np.log(p / s)).sum(),
        "R": (p * (posterior * np.log(posterior / later)).sum(0)).sum(),
        "I_old": (q * np.log(old / p)).sum(),
        "I_new": (r * np.log(new / s)).sum(),
        **{f"L{d + 2}": (a * np.log(a / b)).sum() for d, (a, b) in enumerate(zip(old, new))},
    }


@pytest.mark.parametrize("depths", [2, 3])
def test_discrete_joint_law_and_conditionals(depths):
    rng = np.random.default_rng(19)
    old, new = rng.dirichlet(np.arange(1, 8), (2, 15, depths))
    actual = measure.divergences(torch.from_numpy(old).log(), torch.from_numpy(new).log())
    expected = [discrete(x, y) for x, y in zip(old, new)]
    for key in expected[0]:
        np.testing.assert_allclose(actual[key], [x[key] for x in expected], rtol=1e-11, atol=1e-13)
    torch.testing.assert_close(actual["J"], actual["M"] + actual["R"])
    if depths == 3:
        ends = [discrete(x[::2], y[::2])["R"] for x, y in zip(old, new)]
        np.testing.assert_allclose(actual["R24"], ends)
        torch.testing.assert_close(actual["R"], actual["R3"] + actual["R24"] * (2 / 3))
    else:
        assert "R24" not in actual and "L4" not in actual


def test_fixed_terminal_and_marginal_can_hide_refinement_drift():
    old = torch.tensor([[[.2, .8], [.8, .2], [.9, .1]]], dtype=torch.float64).log()
    result = measure.divergences(old, old[:, [1, 0, 2]])
    assert result["M"].item() == pytest.approx(0.)
    assert result["L4"].item() == pytest.approx(0.)
    assert result["R"].item() == pytest.approx(.5545177444479562)
    collapsed = measure.divergences(old, torch.zeros_like(old))
    torch.testing.assert_close(collapsed["R"], collapsed["I_old"])
    assert abs(collapsed["I_new"].item()) < 1e-12


def test_self_comparison_extreme_logits_and_failure():
    old = torch.tensor([[[50, 20, -1000], [1, -1000, 3]]], dtype=torch.bfloat16)
    result = measure.divergences(old, old)
    assert all(result[k].item() == 0 for k in ("J", "M", "R", "L2", "L3"))
    assert torch.isfinite(result["I_old"]).all()
    with pytest.raises(ValueError):
        measure.divergences(old[:, :1], old)
    with pytest.raises(ValueError):
        measure.validate({"J": np.array([1.]), "M": np.array([.2]), "R": np.array([.1])})


def test_position_subsets_are_averaged_per_item_before_task():
    vals = {"R": torch.tensor([1., 8., 3., 4., 5., 2.], dtype=torch.float64)}
    rows = measure.by_question(vals, [1, 3, 1], [True, False, False])
    np.testing.assert_allclose(rows["all"]["R"], [1., 4., 2.])
    np.testing.assert_allclose(rows["first"]["R"], [1., 3., 2.])
    np.testing.assert_allclose(rows["rest"]["R"], [np.nan, 4.5, np.nan])
    np.testing.assert_allclose(rows["eos"]["R"], [8., np.nan, np.nan])
    assert np.mean(rows["all"]["R"]) == pytest.approx(7 / 3)
    with pytest.raises(ValueError):
        measure.by_question(vals, [1, 2, 1], [True, False, False])


def test_posterior_curvature_and_shared_call_pullback():
    """Reproduce the Fisher identities on an actual tied recurrent softmax."""
    rng = torch.Generator().manual_seed(123)
    def rand(*size):
        return torch.randn(*size, generator=rng, dtype=torch.float64) / 2
    w, head, h0 = rand(3, 3), rand(7, 3), rand(3)

    def logp(copies):
        h = h0
        states = []
        for weight in copies:
            h = (weight @ h + h0).tanh()
            states.append((head @ h).log_softmax(-1))
        return torch.stack(states[1:])

    def tied(weight):
        return logp([weight] * 4)

    old = tied(w)
    shared = torch.autograd.functional.jacobian(tied, w)
    expanded = torch.autograd.functional.jacobian(logp, w.expand(4, -1, -1))
    torch.testing.assert_close(shared, expanded.sum(2))
    assert expanded[0, :, 2:].count_nonzero() == 0
    full = shared.flatten(2)
    q = old.exp() / 3
    marginal, rho = q.sum(0), q / q.sum(0)
    mean = torch.einsum("dy,dyi->yi", rho, full)
    fisher = torch.einsum("dy,dyi,dyj->ij", q, full, full)
    pred = torch.einsum("y,yi,yj->ij", marginal, mean, mean)
    ref = torch.zeros_like(pred)
    for d, e in ((0, 1), (0, 2), (1, 2)):
        diff = full[e] - full[d]
        ref += torch.einsum("y,yi,yj->ij", marginal * rho[d] * rho[e], diff, diff)
    torch.testing.assert_close(fisher, pred + ref)
    for key, expected in (("J", fisher), ("M", pred), ("R", ref)):
        def score(weight):
            return measure.divergences(old[None], tied(weight)[None])[key].sum()
        torch.testing.assert_close(torch.autograd.functional.hessian(score, w).reshape(9, 9), expected)
    partial = torch.einsum("aiaj->ij", fisher.reshape(3, 3, 3, 3))
    torch.testing.assert_close(partial, torch.einsum("dy,dyai,dyaj->ij", q, shared, shared))


def test_archive_uses_terminal_supervision_and_all_sequential_checkpoints():
    source = import_module(STUDY + ".protocol")
    checkpoints = cells = jobs = 0
    for model, bench, method in source.jobs():
        data, run = source.archive(model, bench, method)
        cfg = source.config(run)
        assert cfg.model == model and cfg.seed == 11 and cfg.train_depth == source.DEPTH[model]
        assert not cfg.auxiliary_depth_weight and cfg.eval_split == "test" and not cfg.eval_cap
        order = data["order"]
        k = len(order)
        for i in range(1, k + 1):
            assert len(source.checkpoint(run, i)[1]) == 64
        checkpoints += k
        cells += (k - 1) * k // 2
        jobs += 1
    assert (jobs, checkpoints, cells) == (38, 342, 1387)


def test_response_selection_never_changes_generation_source():
    source = import_module(STUDY + ".protocol")
    rows = [source.response(x, 3, 99) for x in ([4], [4, 5, 6], [1, 2, 3, 4])]
    assert rows == [([4, 99], True), ([4, 5, 6], False), ([1, 2, 3], False)]
    with pytest.raises(ValueError):
        source.response([], 3, 99)
    batches = list(source.batches([5, 6, 3, 7], 12, 8))
    assert batches == [[3], [1, 0], [2]]
    with pytest.raises(ValueError):
        list(source.batches([15], 12, 4))


def test_hidden_states_use_exact_prefix_and_restore_original_order():
    worker = import_module(STUDY + ".worker")
    from looplora.backends import load_backend

    backend = load_backend("toy", "cpu", torch.float32)
    prompts = [[1, 4], [1, 2, 5, 8], [1, 3, 7]]
    answers = [[6, 8, 2], [4, 5], [5]]
    plan = worker.Panel(prompts, answers, [True, False, False], budget=40)
    old = worker.forward(backend, plan, (2, 3), None)
    assert old.shape == (6, 2, 64)
    expected = []
    for prompt, answer in zip(prompts, answers, strict=True):
        for j in range(len(answer)):
            ids = torch.tensor([prompt + answer[:j]])
            expected.append(torch.stack(backend.hidden_at_depths(ids, torch.ones_like(ids), (2, 3)))[:, 0, -1])
    torch.testing.assert_close(old, torch.stack(expected), atol=1e-6, rtol=1e-5)
    checks, by_row = worker.compare(backend, plan, old, old, None, None, 2)
    assert checks["joint"] < 1e-12 and by_row["all"]["R"].shape == (3,)
    assert np.all(by_row["all"]["J"] == 0)


def test_different_historical_heads_are_used_on_both_sides():
    worker = import_module(STUDY + ".worker")
    from looplora.backends import load_backend
    from looplora.hide_prompt import HiDePrompt

    backend = load_backend("toy", "cpu", torch.float32)
    plan = worker.Panel([[1]], [[5, 2]], [True], budget=40)
    old = worker.forward(backend, plan, (2, 3, 4), None)
    head = HiDePrompt(hidden_size=64, vocab_size=259, length=32, head_rank=2)
    with torch.no_grad():
        head.input_factor.fill_(.1)
        head.input_factor[:, 0] = .7
        head.output_factor.fill_(0.)
        head.output_factor[3] = 2.
    _, score = worker.compare(backend, plan, old, old, None, head, 2)
    assert score["all"]["J"][0] > 0
    _, reverse = worker.compare(backend, plan, old, old, head, None, 2)
    assert reverse["all"]["J"][0] != pytest.approx(score["all"]["J"][0], abs=1e-16, rel=1e-7)


def test_cell_output_and_retry_guard(tmp_path):
    worker = import_module(STUDY + ".worker")
    values = measure.by_question({"R": np.array([.1, .3, .5])}, [2, 1], [False, False])
    identity = {"job": "control", "task": "x", "i": 1, "k": 2}
    worker.save_cell(tmp_path, identity, values, None, {"seconds": .2})
    item = worker.load_cell(tmp_path, identity)
    assert item["stats"]["all"]["count"] == 2
    assert item["stats"]["all"]["R"] == pytest.approx(.35)
    assert item["stats"]["rest"]["R"] == pytest.approx(.3)
    assert item["stats"]["eos"] == {"count": 0}
    with pytest.raises(ValueError):
        worker.load_cell(tmp_path, identity | {"job": "changed"})
    next(tmp_path.glob("*.npz")).write_bytes(b"modified data")
    with pytest.raises(ValueError):
        worker.load_cell(tmp_path, identity)


def test_relative_bias_splits_only_batch_for_native_grid():
    worker = import_module(STUDY + ".worker")
    x = torch.arange(7 * 24 * 1234 * 3).view(7, 24, 1234, 3)
    sizes = []

    def mocked(source, width, *, backward):
        assert np.prod(source.shape[:3]) < 65536 and not backward and width == 1234
        sizes.append(len(source))
        return source + 1

    result = worker.split_shift(mocked)(x, 1234, backward=False)
    assert sizes == [2, 2, 2, 1]
    torch.testing.assert_close(result, x + 1)

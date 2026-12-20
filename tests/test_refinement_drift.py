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


@pytest.mark.parametrize("depths", [2, 3])
def test_reference_audit_uses_explicit_probability_tables_and_checks_every_subset(depths):
    audit = import_module(STUDY + ".endpoint_check")
    logits = np.random.default_rng(3).normal(size=(2, 7, depths, 29))
    values = measure.divergences(*torch.from_numpy(logits))
    stored = {f"{s}_{k}": v for s, row in measure.by_question(values, [2, 1, 2], [True, False, True]).items()
              for k, v in row.items()}
    for i, (start, end, eos) in enumerate(((0, 3, True), (3, 4, False), (4, 7, True))):
        direct = audit.reference(*logits[:, start:end])
        assert set(direct) == set(values)
        assert audit.error(stored, i, direct, eos) < 1e-12
        with pytest.raises(ValueError):
            audit.error(stored, i, audit.reference(*logits[::-1, start:end]), eos)
    stored["rest_M"][1] = .1
    with pytest.raises(ValueError):
        audit.error(stored, 1, audit.reference(*logits[:, 3:4]), False)


def test_endpoint_check_handles_split_head_chunks_and_post_softcap_residual():
    from types import SimpleNamespace
    audit = import_module(STUDY + ".endpoint_check")
    calls = []

    def project(x):
        calls.append(len(x))
        return x.tanh()

    base = SimpleNamespace(project=project)
    bank = SimpleNamespace(head_parameters=lambda: (torch.eye(4), 2. * torch.eye(4)))
    values = torch.arange(56, dtype=torch.float32).view(7, 2, 4)
    actual = audit.logits(base, bank, values, 3, 4, 10)
    assert calls == [4, 4, 2]
    np.testing.assert_allclose(actual, (values.tanh() + 2. * values).numpy())
    np.testing.assert_allclose(audit.logits(base, None, values, 3, 4, 10), values.tanh().numpy())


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


def test_bootstrap_preserves_items_between_methods_equal_task_means_and_empty_task():
    stats = import_module(STUDY + ".analysis")
    pairs = []
    for j, size in enumerate((4, 1, 0)):
        x = np.arange(size)[:, None, None] * np.ones((1, 3, 1))
        x[:, 0, :] += 2 * j + 1
        x[:, 2, :] -= 6
        pairs.append(x)
    obs, lo, hi = stats.bootstrap(pairs, seed=11, draws=99)
    # Average task differences 1 and 3 equally. Unpaired bootstrapping would widen the CI.
    for data in (obs, lo, hi):
        np.testing.assert_allclose(data[:, 0], [0., 2., 8.], rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        stats.bootstrap([np.empty((0, 2, 1))], seed=11, draws=9)
    # Non-constant differences, with one question and no valid positions.
    x = np.array([[[1.], [4.]], [[4.], [0.]], [[np.nan], [np.nan]]])
    y = stats.matched([x[:, 0], x[:, 1]])
    assert y.shape == (2, 2, 1)
    _, lo, hi = stats.bootstrap([y], seed=11, draws=2000)
    assert lo[1, 0] == -3 and hi[1, 0] == 4
    x[2, 0] = 2.
    with pytest.raises(ValueError):
        stats.matched([x[:, 0], x[:, 1]])


def test_transfer_controls_count_dissociations_and_ties():
    stats = import_module(STUDY + ".analysis")
    sample = [
        {"R": -1., "M": 0., "L4": 1.}, {"R": 1., "M": -1., "L4": 2.},
        {"R": -1., "M": 1., "L4": -1.}, {"R": -2., "M": -3., "L4": -3.}]
    counts = stats.signs(sample, "L4")
    assert counts == {"total": 4, "lower": 3, "marginal_nonlower": 2, "terminal_nonlower": 1}
    assert stats.rank_corr([1, 2, 2, 4], [8., 7., 7., 1.]) == pytest.approx(-1.)
    assert stats.rank_corr([1, 1, 1], [1, 2, 3]) is None


def test_stage_weights_and_missing_positions():
    stats = import_module(STUDY + ".analysis")
    paired = [{"i": 1, "k": 2, "R": 3., "count": 5}, {"i": 1, "k": 3, "R": 6., "count": 5},
              {"i": 2, "k": 3, "R": 10., "count": 100}]
    row = stats.stage_profile(paired, ["R"], 3)
    assert row["trajectory"]["R"] == 5.5
    assert row["terminal"]["R"] == 8.
    paired[2] = {"i": 2, "k": 3, "count": 0}
    assert stats.stage_profile(paired, ["R"], 3)["terminal"]["R"] == 6.


def test_validated_measurements_detect_wrong_subsets_and_direction():
    stats = import_module(STUDY + ".analysis")
    manual = dict(L2=[.3, .2, .4], L3=[.5, .6, .8], R=[.1, .1, .1], J=[.4, .4, .6],
                  M=[.3, .3, .5], I_old=[.2, .2, .2], I_new=[.3, .3, .3])
    rows = measure.by_question(manual, [2, 1], [False, False])
    arrays = {f"{s}_{key}": v for s, data in rows.items() for key, v in data.items()}
    meta = dict(count=2, with_rest=1, eos=0)
    result = stats.validate_arrays(arrays, "inkling", meta)
    assert result["all"]["J"] == pytest.approx(.5)
    assert result["rest"]["count"] == 1
    arrays["all_M"] = arrays["all_R"]
    with pytest.raises(ValueError):
        stats.validate_arrays(arrays, "inkling", meta)


def test_archived_scores_and_stage_controls():
    stats = import_module(STUDY + ".analysis")
    source = import_module(STUDY + ".protocol")
    for model, bench, arm in source.jobs():
        data, archived = source.archive(model, bench, arm)
        points = stats.behavior(data["order"], archived)
        assert points["A"] == pytest.approx(archived["metrics"]["average"] * 100)
        assert points["BWT"] == pytest.approx(archived["metrics"]["bwt"] * 100)
        assert points["I"] == pytest.approx(archived["metrics"]["immediate"] * 100)
        assert points["G"] == pytest.approx(archived["metrics"]["acquisition"] * 100)


def test_paper_compares_both_ranks_with_all_six_baselines_from_the_source_matrices():
    source = import_module(STUDY + ".protocol")
    report = import_module(STUDY + ".report")
    paper = (report.HERE.parents[1] / "paper.md").read_text()
    section = paper.split("### 4.7 ", 1)[1].split("### 4.8 ", 1)[0]
    for arm in report.BASELINES:
        for name, label in report.TITLE.items():
            model, bench = name.split("-")
            data, base = source.archive(model, bench, arm)
            row = [report.NAMES[arm], label]
            for rank in (8, 32):
                _, ours = source.archive(model, bench, f"ours-rank{rank}")
                k = len(data["order"])
                a, b = ours["matrix"], base["matrix"]
                delta_i = 100 / k * sum(a[str(i)][t]["score"] - b[str(i)][t]["score"]
                                        for i, t in enumerate(data["order"], 1))
                delta_a = 100 / k * sum(a[str(k)][t]["score"] - b[str(k)][t]["score"] for t in data["order"])
                row.extend(f"{v:+.3f}".replace("-", "−") for v in (delta_a, delta_i, delta_a - delta_i))
            assert "| " + " | ".join(row) + " |" in section


def test_paired_differences_recover_signs_and_fixed_endpoints():
    stats = import_module(STUDY + ".analysis")
    field_names = stats.keys("inkling")
    samples = {}
    for arm, offset in (("ours-rank8", .1), ("inflora", .2)):
        by_task = {}
        for name, size in (("a", 2), ("b", 9)):
            by_task[name] = {sub + "_" + key: np.arange(size) * .01 + offset
                             for key in field_names for sub in stats.SUBSETS}
        samples[arm] = by_task
    paired = stats.paired("inkling", ["a", "b", "c"], samples)
    assert paired["all"]["inflora"]["counts"]["lower"] == 2
    assert paired["all"]["inflora"]["R"]["delta"] == pytest.approx(-.1)
    assert paired["first"]["inflora"]["L3"]["lower"] == pytest.approx(-.1)
    assert paired["all"]["inflora"]["R"]["upper"] == pytest.approx(-.1)
    samples["inflora"]["b"]["all_R"][1] = np.nan
    with pytest.raises(ValueError):
        stats.paired("inkling", ["a", "b", "c"], samples)


def test_both_ranks_use_the_same_six_baselines_and_paired_task_weights():
    stats = import_module(STUDY + ".analysis")
    report = import_module(STUDY + ".report")
    expected = ("lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt")
    assert report.BASELINES == expected
    samples = {}
    for j, arm in enumerate((*reversed(expected), "ours-rank8", "ours-rank32", "final-fisher")):
        samples[arm] = {
            t: {sub + "_" + key: np.arange(n) * .01 + j * step
                for key in stats.keys("ouro") for sub in stats.SUBSETS}
            for t, n, step in (("a", 2, .001), ("b", 5, .005))}
    cluster = [np.array([0, 1]), np.array([0, 1, 1, 2, 2])]
    primary, secondary = stats.comparisons("ouro", ["a", "b", "c"], samples, cluster)
    for sub in stats.SUBSETS:
        assert set(primary[sub]) == {*expected, "final-fisher", "ours-rank32"}
        assert set(secondary[sub]) == set(expected)
        for j, arm in enumerate(reversed(expected)):
            for key in ("delta", "lower", "upper"):
                assert secondary[sub][arm]["R"][key] == pytest.approx((7 - j) * .003)
                assert primary[sub][arm]["R"][key] == pytest.approx((6 - j) * .003)
            assert secondary[sub][arm]["counts"]["lower"] == 0
            assert secondary["all"][arm]["M"]["prompt_lower"] == pytest.approx((7 - j) * .003)
    with pytest.raises(ValueError):
        stats.comparisons("ouro", ["a", "b", "c"], {k: v for k, v in samples.items() if k != "sd-lora"}, cluster)


def test_baseline_comparison_joins_drift_and_generation_for_both_ranks():
    report = import_module(STUDY + ".report")
    intervals = {key: dict(delta=-.004, lower=-.006, upper=-.003) for key in ("R", "M", "L3")}
    intervals["counts"] = dict(total=7, lower=5)
    paired = {"all": {a: intervals for a in report.BASELINES}}
    group = {"model": "inkling", "order": list("ABCDEFGH"), "paired": paired, "paired_rank32": paired,
             "arms": {arm: {"scores": {"I": 30., "A": 30., "BWT": 0.}} for arm in report.BASELINES}}
    group["arms"]["ours-rank8"] = {"scores": {"I": 34., "A": 33.125, "BWT": -1.}}
    group["arms"]["ours-rank32"] = {"scores": {"I": 37., "A": 38.75, "BWT": 2.}}
    body = report.baseline_table(group)
    assert body.count("5/7") == 12
    for arm in report.BASELINES:
        label = report.NAMES[arm]
        assert f"| 8 | {label} | +4.000 | -1.000 | +3.125 |" in body
        assert f"| 32 | {label} | +7.000 | +2.000 | +8.750 |" in body
    assert body.count("-4.00 [-6.00, -3.00]") == 36
    group["arms"]["ours-rank32"]["scores"]["A"] = 44.
    with pytest.raises(ValueError):
        report.baseline_table(group)


def test_fixed_summary_for_first_task_and_isotropic_scale():
    direction = import_module(STUDY + ".direction")
    rng = torch.Generator().manual_seed(9)
    a = torch.randn(2, 3, generator=rng).double()
    b = torch.randn(5, 2, generator=rng).double()
    c = torch.randn(3, 2, generator=rng).double()
    second = {"a": a, "b": b}
    third = {"a": a, "b": -.4 * b}
    values = direction.energy([second, third], c)
    full = .6 * b @ a
    np.testing.assert_allclose(values["U"], full.square().sum())
    np.testing.assert_allclose(values["H"], (full @ c).square().sum())
    # An average over signed permutations has the same second moment as Haar rotations.
    from itertools import permutations, product
    rotated = [(full[:, list(order)] @ (c * torch.tensor(sign)[:, None])).square().sum()
               for order in permutations(range(3)) for sign in product((1, -1), repeat=3)]
    np.testing.assert_allclose(values["H_iso"], torch.stack(rotated).mean())
    assert direction.energy([second], torch.eye(3))["H"] == pytest.approx(direction.energy([second], c)["U"])


def test_lower_triangle_and_sensitive_position_table():
    report = import_module(STUDY + ".report")
    order = ["A", "B", "C"]
    rows = [dict(i=i, k=k, arm="lora", subset="all", R=.001 * (k * 10 + i))
            for k in (2, 3) for i in range(1, k)]
    table = report.matrix(rows, order, "lora")
    assert "| 1 | 0 | — | — |" in table
    assert "| 3 | 31.00 | 32.00 | 0 |" in table
    with pytest.raises(ValueError):
        report.matrix(rows[:-1], order, "lora")
    assert report.value(.005042) == "5.04"
    assert report.value(-.0000041, signed=True).startswith("-")


def test_task_plot_values_use_paired_endpoint_not_an_intermediate_stage():
    figures = import_module(STUDY + ".figures")
    rows = [{"i": i, "k": k, "arm": arm, "subset": subset, "R": weight * (k + i) * 1e-3}
            for arm, weight in (("ours-rank8", 1), ("inflora", 2)) for i, k in [(1, 2), (1, 3), (2, 3)]
            for subset in ("all", "first")]
    actual = figures.task_deltas(rows, 3, ["inflora"])
    np.testing.assert_allclose(actual, [[-4], [-5]])
    with pytest.raises(ValueError):
        figures.task_deltas(rows[:-2], 3, ["inflora"])


def test_task_grid_includes_six_aligned_deltas_for_each_rank():
    figures = import_module(STUDY + ".figures")
    rows = [dict(arm=a, i=i, k=3, subset="all", R=.001 * (j + 1) * i)
            for j, a in enumerate((*figures.BASELINES, "ours-rank8", "ours-rank32")) for i in (1, 2)]
    for j, rank in enumerate((8, 32)):
        delta = figures.task_deltas(rows, 3, figures.BASELINES, reference=f"ours-rank{rank}")
        assert delta.shape == (2, 6)
        np.testing.assert_allclose(delta, np.outer([1, 2], np.arange(6, 0, -1) + j))
        with pytest.raises(ValueError):
            figures.task_deltas(rows + [rows[0]], 3, figures.BASELINES, reference=f"ours-rank{rank}")


def test_paper_direction_values_match_all_last_stage_rows():
    import csv
    direction = import_module(STUDY + ".direction")
    here = direction.HERE
    with (here / "report/directions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 192
    paper = (here.parents[1] / "paper.md").read_text()
    for bench, stage in (("trace", "8"), ("crg", "10")):
        for arm, label in direction.NAMES.items():
            values = [r for r in rows if r["bench"] == bench and r["stage"] == stage and r["arm"] == arm]
            assert tuple(x["reference"] for x in values) == direction.MEASURES
            columns = [bench.upper(), label, f"{float(values[0]['U']):.3f}"]
            columns += [f"{float(x['alignment']):.3f}" if arm == "without-fisher"
                        else f"{float(x['alignment']):.5f}" for x in values]
            assert "| " + " | ".join(columns) + " |" in paper


def test_published_endpoint_tables_follow_all_old_task_cells_and_paired_directions():
    import csv
    import json
    from collections import defaultdict
    from statistics import mean
    report = import_module(STUDY + ".report")
    protocol = import_module(STUDY + ".protocol")
    path = report.HERE / "report"
    paper = (report.HERE.parents[1] / "paper.md").read_text().split("### 4.9 ", 1)[1].split("## 5.", 1)[0]
    data = json.loads((path / "summary.json").read_text())
    assert set(data["groups"]) == set(report.TITLE)
    with (path / "cells.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1387 * 4
    by_method = defaultdict(dict)
    for row in rows:
        if row["subset"] != "all":
            continue
        key = row["model"], row["bench"], row["arm"]
        pair = int(row["i"]), int(row["k"])
        assert pair not in by_method[key]
        assert float(row["J"]) == pytest.approx(float(row["M"]) + float(row["R"]), rel=0, abs=1e-10)
        by_method[key][pair] = row
    assert set(by_method) == set(protocol.jobs())
    assert sum(len(v) for v in by_method.values()) == 1387
    endpoints = {}
    for (model, bench, arm), pairs in by_method.items():
        n = {"trace": 8, "crg": 10}[bench]
        key = f"{model}-{bench}"
        assert set(pairs) == {(i, k) for i in range(1, n) for k in range(i + 1, n + 1)}
        group = data["groups"][key]
        assert all(row["task"] == group["order"][i - 1] for (i, _), row in pairs.items())
        raw = {metric: mean(float(pairs[i, n][metric]) for i in range(1, n))
               for metric in ("M", "R", f"L{protocol.DEPTH[model]}")}
        for metric, val in raw.items():
            assert group["arms"][arm]["profile"]["all"]["terminal"][metric] == pytest.approx(val)
        endpoints[key, arm] = raw
    main_r = []
    for arm in protocol.MAIN:
        row = [report.NAMES[arm]]
        for key in report.TITLE:
            x = endpoints[key, arm]
            row.append(f"{x['M'] * 1000:.2f} / {x['R'] * 1000:.2f}")
        assert "| " + " | ".join(row) + " |" in paper
        main_r.append("| " + report.NAMES[arm] + " | " + " | ".join(
            f"{endpoints[key, arm]['R'] * 1000:.2f}" for key in report.TITLE) + " |")
    # The two Inkling Final Fisher grids live in the separate calibration bundle.
    with (report.HERE.parent / "inkling-fisher-ablation-seed11/report/cells.csv").open() as f:
        inkling = list(csv.DictReader(f))
    final, final_mr = ["Final Fisher 秩 8"], ["Final Fisher 秩 8"]
    for key in report.TITLE:
        model, bench = key.split("-")
        n = 8 if bench == "trace" else 10
        cells = [r for r in (inkling if model == "inkling" else rows)
                 if r["bench"] == bench and r["arm"] == "final-fisher" and r["subset"] == "all"
                 and int(r["k"]) == n and r.get("model", model) == model]
        assert sorted(int(r["i"]) for r in cells) == list(range(1, n))
        m, r = [mean(float(cell[k]) for cell in cells) * 1000 for k in ("M", "R")]
        final.append(f"{r:.2f}")
        final_mr.append(f"{m:.2f} / {r:.2f}")
    main_r.insert(6, "| " + " | ".join(final) + " |")
    assert "| " + " | ".join(final_mr) + " |" in paper
    for article in ("paper.md", "docs/README.md"):
        page = (report.HERE.parents[1] / article).read_text()
        assert "| 方法 | " + " | ".join(report.TITLE.values()) + " |\n" + (
            "| --- | ---: | ---: | ---: | ---: |\n" + "\n".join(main_r)) in page
    for key, group in data["groups"].items():
        for primary, block in (("ours-rank8", "paired"), ("ours-rank32", "paired_rank32")):
            for arm in report.BASELINES:
                contrast = group[block]["all"][arm]
                for metric, x in endpoints[key, primary].items():
                    assert contrast[metric]["delta"] == pytest.approx(x - endpoints[key, arm][metric])
        if group["model"] == "ouro":
            for arm in protocol.ABLATIONS:
                contrast = group["paired"]["all"][arm]
                row = [group["bench"].upper(), report.NAMES[arm], report.interval(contrast["R"]),
                       report.value(contrast["M"]["delta"], True), report.value(contrast["L4"]["delta"], True),
                       f"{contrast['counts']['lower']}/{len(group['order']) - 1}"]
                assert "| " + " | ".join(row) + " |" in paper


def test_real_checkpoint_replays_and_online_logs_cover_every_trajectory():
    import json
    protocol = import_module(STUDY + ".protocol")
    root = protocol.HERE
    online = json.loads((root / "swanlab-runs.json").read_text())
    assert len(online) == 4
    assert sum(v["points"] for v in online.values()) == 2912
    for model in protocol.DEPTH:
        replay = json.loads((root / "logs" / f"endpoint-check-{model}.json").read_text())
        assert replay["implementation"] == protocol.run.dataset_hash(root / "endpoint_check.py")
        for benchmark in protocol.BENCHMARKS:
            key = f"{model}-{benchmark}"
            log = json.loads((root / "logs" / f"{key}.json").read_text())
            arms = {a for m, b, a in protocol.jobs() if m == model and b == benchmark}
            entry = replay["checks"][benchmark]
            assert entry["task"] == log["inputs"]["order"][0]
            assert len(set(entry["zero_based_rows"])) == 3
            assert entry["depths"] == list(range(2, protocol.DEPTH[model] + 1))
            assert set(entry["results"]) == set(log["runs"]) == arms
            assert all(x["exact_native"] and 0 <= x["max_error"] < 1e-10 for x in entry["results"].values())
            assert online[key]["project"] == "loora" and online[key]["state"] == "FINISHED"
            assert online[key]["points"] == (len(log["inputs"]["order"]) - 1) * online[key]["metrics"]
            assert online[key]["url"] in (root / "README.md").read_text()


def test_tracking_uses_old_tasks_and_nat_units_only():
    tracking = import_module(STUDY + ".tracking")
    unit = {"order": ["A", "B", "C"], "arms": {
        "inflora": {"profile": {"all": {"stages": {"2": {"R": .013, "M": .2}, "3": {"R": .012, "M": .1}}}}}
    }}
    points = tracking.points(unit, [])
    assert points[0].step == 2 and points[-1].step == 3
    assert points[0].values["R/inflora"] == .013
    assert points[1].values["M/inflora"] == .1
    with pytest.raises(ValueError):
        tracking.points(unit, [{"stage": "1"}])


def test_associations_respect_tied_task_score_differences():
    s = import_module(STUDY + ".analysis")
    # Two pairs of binary scores lose three correct responses each.
    losses = [100 * (0.652 - 0.6505), 100 * (0.552 - 0.5505), 100 * (0.3 - 0.25)]
    losses[1] = np.nextafter(losses[0], -np.inf)
    rows = [dict(k=2, task="X", arm=arm, subset="all", forgetting=value, M=j, J=j, R=j, L4=j)
            for j, (arm, value) in enumerate(zip(s.MAIN[:3], losses, strict=True))]
    assert s.associations(rows, "ouro", ["X", "Y"])["tasks"]["X"]["R"] == pytest.approx(3 ** .5 / 2)


def test_prompt_cluster_bootstrap_preserves_record_level_weighting():
    stats = import_module(STUDY + ".analysis")
    groups = stats.clusters([[1, 2], [1, 2], [3]])
    assert groups.tolist() == [0, 0, 1]
    # Observed mean is 4, although the unweighted cluster mean is 6.
    sample = np.array([[[0.], [0.]], [[0.], [0.]], [[12.], [0.]]])
    obs, lo, hi = stats.bootstrap([sample], group_ids=[groups])
    assert (obs[1, 0], lo[1, 0], hi[1, 0]) == pytest.approx((4., 0., 12.))
    for a, b in zip(stats.bootstrap([sample]), stats.bootstrap([sample], group_ids=[np.arange(3)]), strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        stats.bootstrap([sample], group_ids=[np.array([0, 1])])


def test_projection_averaging_controls_layer_allocation():
    d = import_module(STUDY + ".direction")
    summaries = d.aggregate([{"U": 5., "H": 4., "H_iso": 2.}, {"U": 6., "H": 2., "H_iso": 8.}])
    assert summaries["U"] == 11.
    assert summaries["alignment"] == pytest.approx(.6)
    assert summaries["mean_alignment"] == pytest.approx(1.125)
    with pytest.raises(ValueError):
        d.aggregate([{"U": 1., "H": 2., "H_iso": 0.}])


def test_live_logging_waits_for_an_entire_stage_and_skips_emitted_cells(tmp_path):
    import json
    tracking = import_module(STUDY + ".tracking")
    meta = {"order": ["a", "b", "c"], "runs": {"lora": {}}, "tasks": {k: {"count": 3} for k in "abc"}}
    parent = tmp_path / "lora"
    parent.mkdir()

    def write(i, k, number):
        row = dict(identity=dict(i=i, k=k, task=meta["order"][i - 1]),
                   stats={"all": {"count": 3, "M": number, "R": 2 * number}})
        (parent / f"i{i:02}-k{k:02}.json").write_text(json.dumps(row))

    write(1, 2, .1)
    write(1, 3, .2)
    seen = {}
    ready = list(tracking.available(tmp_path, meta, seen))
    assert [(p.stream, p.step) for p in ready] == [("lora", 2)]
    assert ready[0].values == {"M/lora": .1, "R/lora": .2}
    write(2, 3, .4)
    results = list(tracking.available(tmp_path, meta, {"lora": 2}))
    assert len(results) == 1 and results[0].step == 3
    assert results[0].values["R/lora"] == pytest.approx(.6)


def test_leave_one_task_out_includes_the_most_influential_task():
    s = import_module(STUDY + ".sensitivity")
    observed, deleted = s.omit([.2, .4, 3.])
    assert observed == pytest.approx(1.2)
    np.testing.assert_allclose(deleted, [1.7, 1.6, .3])
    with pytest.raises(ValueError):
        s.omit([1.])


def test_omissions_cover_six_external_methods_at_both_ranks_and_primary_controls():
    sensitivity = import_module(STUDY + ".sensitivity")
    report = import_module(STUDY + ".report")
    data = {arm: [1., 3., 3.] for arm in report.NAMES}
    data[report.FOCUS] = [3., 1., 4.]
    data["ours-rank32"] = [2., 2., 1.]
    rows, display = sensitivity.omissions("ouro", "trace", ["a", "b", "c", "d"], data)
    assert len(rows) == (10 + 6) * 3
    assert len(display) == 16
    for source in ("ours-rank8", "ours-rank32"):
        selected = [r for r in rows if r["reference"] == source]
        assert {r["subtract"] for r in selected} == (set(report.BASELINES) if source == "ours-rank32"
                                                     else set(data) - {source})
        expected = [-.5, 1.5, 0.] if source == "ours-rank8" else [-1.5, -.5, 0.]
        assert [r["remaining_mean"] for r in selected if r["subtract"] == "hide-prompt"] == expected


def test_concordance_compares_only_old_correct_items_and_gives_ties_half_credit():
    s = import_module(STUDY + ".sensitivity")
    old = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    new = np.array([0, 0, 1, 1, 1, 0], dtype=bool)
    r = np.array([2, 3, 1, 2, 100, 100], dtype=float)
    results = s.by_outcome(old, new, {"R": r})
    assert [results[k] for k in ("retained", "lost", "gained", "both_wrong")] == [2, 2, 1, 1]
    assert results["auc_R"] == pytest.approx(.875)
    assert results["lost_R"] == pytest.approx(2.5)
    assert results["retained_R"] == pytest.approx(1.5)
    assert s.by_outcome(old, old, {"R": r})["auc_R"] is None
    assert s.by_outcome(old, ~old, {"R": r})["retained_R"] is None
    assert s.by_outcome(old, new, {"R": -r})["auc_R"] == pytest.approx(.125)


def test_combined_drift_plots_include_the_inkling_readout_bundle():
    figures = import_module(STUDY + ".figures")
    data = figures.by_group(figures.HERE / "report")
    combined = figures.combined_endpoints(data, figures.HERE.parent / "inkling-fisher-ablation-seed11/report")
    assert all(len(group["arms"]) == 11 for group, _ in combined.values())
    assert len(data["inkling-crg"][0]["arms"]) == 8
    assert combined["inkling-crg"][0]["arms"]["final-fisher"]["scores"]["A"] == pytest.approx(47.800)
    data["inkling-crg"][0]["order"].reverse()
    with pytest.raises(ValueError):
        figures.combined_endpoints(data, figures.HERE.parent / "inkling-fisher-ablation-seed11/report")

"""Regression tests for exposure curves, committed prefixes and native replay."""

import pytest


def test_zero_rank_is_per_projection_and_skips_without_shifting_later_updates():
    from experiments.long_training_retention.catalog import history_shapes, prefix

    a, b, c, d = (["a", "A"], ["b", "B"], ["c", "C"], ["d", "D"])
    logs = [
        {"stage": 1, "factors": {"q": [a], "v": []}},
        {"stage": 2, "factors": {"q": [a], "v": [b]}},
        {"stage": 3, "factors": {"q": [a, c], "v": [b, d]}},
    ]
    per_stage = history_shapes("inflora", logs)
    w = {name: {"updates": rows, "subspace": None} for name, rows in logs[-1]["factors"].items()}
    assert prefix(w, per_stage[1])["q"]["updates"] == [a]
    assert prefix(w, per_stage[0])["v"]["updates"] == []
    assert prefix(w, per_stage[1])["v"]["updates"] == [b]
    assert w["v"]["updates"] == [b, d]
    logs[1]["factors"]["q"] = [d]
    with pytest.raises(ValueError):
        history_shapes("inflora", logs)


def test_fisher_prefix_frozen_and_complete():
    from experiments.long_training_retention.catalog import history_shapes, prefix

    logs = [{"branches": ["a"]}, {"branches": ["a", "b"]}]
    layers = {"q": {"all": {"branches": [1, 2]}}}
    assert prefix(layers, history_shapes("fisher", logs)[0])["q"]["all"]["branches"] == [1]
    assert layers["q"]["all"]["branches"] == [1, 2]
    with pytest.raises(ValueError):
        history_shapes("fisher", [logs[0], {"branches": ["x", "b"]}])
    with pytest.raises(ValueError):
        history_shapes("fisher", logs[::-1])


def test_inf_history_cannot_grow_two_updates_in_one_stage():
    from experiments.long_training_retention.catalog import history_shapes

    with pytest.raises(ValueError):
        history_shapes("inflora", [{"stage": 1, "factors": {"q": [[1, 2], [3, 4]]}}])


@pytest.mark.parametrize("method", ["fisher", "inflora"])
def test_frozen_merge_is_reversible_across_prefixes(method):
    import torch
    from types import SimpleNamespace
    from looplora.backends import Target
    from experiments.long_training_retention.native import installed

    model = torch.nn.Sequential(torch.nn.Linear(5, 7, bias=False)).requires_grad_(False)
    original = model[0]
    base = original.weight.detach().clone()
    backend = SimpleNamespace(step=1, model=model, targets=lambda: iter([Target("q", model, "0")]))
    a, b = torch.randn(8, 5), torch.randn(7, 8)
    data = (
        {"q": {"all": {"branches": [{"a": a, "b": b}]}}}
        if method == "fisher"
        else {"q": {"updates": [(a, b)], "subspace": None}}
    )
    eye = torch.eye(5)
    for _ in range(2):
        with installed(backend, method, data, 4) as bank:
            assert len(bank.layers) == 1
            assert torch.allclose(model(eye), (base + b @ a).T)
        assert model[0] is original and torch.equal(model[0].weight, base)


def test_only_diagonal_and_final_are_generated_and_final_task_is_shared():
    from experiments.long_training_retention.native import cells

    assert list(cells(3)) == [(1, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
    assert len(list(cells(10))) == 19


def test_regrade_uses_exact_text_and_rejects_unpaired_rows():
    from experiments.long_training_retention.measure import grade

    dev = [{"id": 1, "prompt": " X", "target": "a"}, {"id": 2, "prompt": "X", "target": "a"}]
    rows = [
        {"id": i, "prediction": p, "finish_reason": "stop", "generated_tokens": 2}
        for i, p in enumerate((" a", "a"), 1)
    ]
    g = grade("FOMC", dev, rows, 0.5)
    assert [x["value"] for x in g] == [0, 100] and [x["trim"] for x in g] == [100, 100]
    assert [x["cluster"] for x in g] == [0, 0]
    with pytest.raises(ValueError):
        grade("FOMC", dev, rows[::-1], 0.5)
    with pytest.raises(ValueError):
        grade("FOMC", dev, rows, 1)


def test_digest_guards_scores_even_if_generation_output_reordered():
    from experiments.long_training_retention.measure import unpack
    from experiments.long_training_retention.catalog import digest
    import gzip
    import hashlib
    import json

    items = [{"id": "1", "prediction": "abc"}, {"id": "2", "prediction": "xyz"}]
    payload = gzip.compress("".join(json.dumps(x) + "\n" for x in items).encode())
    info = dict(
        sha256=hashlib.sha256(payload).hexdigest(),
        rows_sha256=digest(items),
        texts=digest(["abc", "xyz"]),
        rows=2,
    )
    assert unpack(info, payload) == items
    with pytest.raises(ValueError):
        unpack(dict(info, rows_sha256=digest(items[::-1])), payload)
    with pytest.raises(ValueError):
        unpack(info, payload + b"x")


def test_legacy_layout_uses_native_ouro_and_no_packed_fallback(tmp_path):
    from experiments.long_training_retention.catalog import Run
    from experiments.long_training_retention.measure import archive_location

    r = Run("fisher", "ouro-trace", 64000)
    p, where = archive_location(tmp_path, r, 4053, False)
    assert "packed" not in str(p)
    assert str(p).endswith("report/ouro-trace/records.zip")
    assert where == "eval/ouro-trace/cl064/64000/primary"
    r = Run("inflora", "inkling-trace", 2000)
    assert archive_location(tmp_path, r, 128, True)[0].name == "inkling-trace.zip"
    assert archive_location(tmp_path, r, 128, False)[1] == "inflora/inkling-trace/2000/eval/000128/primary"


def test_inflora_trace_evidence_uses_zero_padded_stage(tmp_path):
    from experiments.long_training_retention.catalog import Run
    from experiments.long_training_retention.measure import evidence

    r = Run("inflora", "ouro-trace", 1000)
    assert evidence(tmp_path, r, 8).name == "inflora-1000-08.json"


@pytest.mark.parametrize("method", ["fisher", "inflora"])
def test_prefix_merge_uses_unmodified_bfloat16_base_and_restores_on_error(method):
    import torch
    from types import SimpleNamespace
    from looplora.backends import Target
    from experiments.long_training_retention.native import installed

    model = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)).requires_grad_(False)
    gen = torch.Generator().manual_seed(3)
    base = model[0].weight.clone()
    backend = SimpleNamespace(step=1, model=model, targets=lambda: iter([Target("v", model, "0")]))
    pairs = [(torch.randn(8, 8, generator=gen), torch.randn(8, 8, generator=gen)) for _ in range(4)]
    for k in [4, 1, 2]:
        if method == "fisher":
            data = {"v": {"all": {"branches": [{"a": a, "b": b} for a, b in pairs[:k]]}}}
            delta = torch.cat([b for a, b in pairs[:k]], 1) @ torch.cat([a for a, b in pairs[:k]])
        else:
            data = {"v": {"updates": pairs[:k], "subspace": None}}
            delta = torch.zeros(8, 8)
            for a, b in pairs[:k]:
                delta.addmm_(b, a)
        with pytest.raises(RuntimeError, match="interrupt"):
            with installed(backend, method, data, 3):
                assert torch.equal(
                    model(torch.eye(8, dtype=torch.bfloat16)), (base.float() + delta).bfloat16().T
                )
                raise RuntimeError("interrupt")
        assert torch.equal(model[0].weight, base)


def test_signed_identities_and_terminal_normalization():
    import numpy as np
    from experiments.long_training_retention.analysis import features, summary, difference

    # A = 60, P = 55 in both cases would obscure positive and negative transfers.
    earlier = features(np.array([[60.0, 50.0, 52.0, 56.0], [60.0, 60.0, 58.0, 62.0]]))
    later = features(np.array([[70.0, 40.0, 48.0, 55.0], [70.0, 70.0, 62.0, 61.0]]))
    before, after = summary(earlier, 2), summary(later, 2)
    assert before["A"] == 60 and before["P"] == 55 and before["F"] == 5
    assert before["F_old"] == 10 and after["F_old"] == 30
    change = difference(before, after)
    assert change["delta_A"] == 10 and change["delta_P"] == 0 and change["delta_F"] == 10
    assert change["delta_loss"] == 10 and change["delta_gain"] == 0


@pytest.mark.parametrize(
    "a,p,f,case",
    [
        (0, -4, 4, "retention"),
        (-1, -4, 3, "both"),
        (-5, -4, -1, "immediate"),
        (-4, -4, 0, "immediate"),
        (-1, 1, -2, "no_drop"),
    ],
)
def test_no_attribution_by_construction(a, p, f, case):
    from experiments.long_training_retention.analysis import classify

    assert classify(a, p, f) == case
    with pytest.raises(ValueError):
        classify(a, p, f + 1)


def test_disappearing_backward_gain_is_not_an_increase_in_gross_loss():
    import numpy as np
    from experiments.long_training_retention.analysis import features, summary

    x = summary(features(np.array([[50, 90, 90, 90], [60, 60, 60, 60]])), 2)
    assert x["F"] == -20 and x["loss"] == 0 and x["gain"] == 20


def test_same_items_and_clusters_resampled_across_all_columns_and_budgets():
    import numpy as np
    from experiments.long_training_retention.analysis import clustered

    values = np.array([[[10, 20], [50, 60]], [[20, 30], [60, 70]], [[20, 30], [60, 70]]])
    bs = clustered(values, np.array([0, 1, 1]), n=256, seed=101)
    assert bs.shape == (256, 2, 2)
    assert np.allclose(bs[:, 1] - bs[:, 0], 40)
    assert np.allclose(bs[:, :, 1] - bs[:, :, 0], 10)
    assert sorted(set(np.round(bs[:, 0, 0], 3))) == [10.0, 16.667, 20.0]


def test_fixed_question_pool_is_the_intersection_of_acquired_answers():
    import numpy as np
    from experiments.long_training_retention.analysis import conditional

    a = np.array([[100, 100], [100, 0], [0, 0], [100, 100]], float)
    b = np.array([[100, 0], [100, 0], [100, 0], [0, 0]], float)
    r = conditional(a, b)
    assert (r["common"], r["lost_at_low"], r["lost_at_high"], r["extra_losses"]) == (2, 1, 2, 1)
    assert r["delta_loss_rate"] == 50
    assert conditional(a * 0, b)["delta_loss_rate"] is None


def test_contrasts_keep_original_peak_and_all_post_peak_intervals():
    from experiments.long_training_retention.analysis import intervals

    all_pairs = intervals([16, 32, 64, 128, 256, 512], 64)
    assert {b for (a, b), reason in all_pairs.items() if "peak" in reason} == {128, 256, 512}
    assert "fixed" in all_pairs[128, 256]
    assert "adjacent" in all_pairs[16, 32]
    assert not any("peak" in v for v in intervals([1, 2, 4], 4).values())


def test_registry_uses_every_frozen_checkpoint_once():
    from experiments.long_training_retention.combine import manifest, REPORT

    refs = manifest(REPORT / "weights.jsonl")
    assert len(refs) == 56
    assert sum(len(r["steps"]) for r in refs.values()) == 512
    assert set(refs) >= {"fisher/inkling-trace/256000", "inflora/ouro-crg/64000"}


def test_duplicate_weight_file_entry_is_an_error(tmp_path):
    from experiments.long_training_retention.combine import manifest, REPORT

    ref = (REPORT / "weights.jsonl").read_text().splitlines()[0]
    path = tmp_path / "weights.jsonl"
    path.write_text(ref + "\n" + ref + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        manifest(path)


def test_collection_must_include_both_observations_of_each_old_task():
    from experiments.long_training_retention.combine import verify_cells

    ref = dict(method="fisher", tag="ouro-trace", budget=1000, model="model", hashes=["a", "b"], steps=[1, 2])
    split = [dict(task=x, dev_rows=2, dev_ids_sha256="test" + x) for x in ("old", "last")]
    receipts = [
        dict(
            method="fisher",
            tag="ouro-trace",
            budget=1000,
            model="model",
            history=ref["hashes"][k - 1],
            stage=k,
            position=i,
            task=split[i - 1]["task"],
            count=2,
            ids=split[i - 1]["dev_ids_sha256"],
            projection=str(k),
            elapsed=2,
            peak=100,
        )
        for k, i in [(1, 1), (2, 1), (2, 2)]
    ]
    verify_cells(ref, receipts, split)
    for broken in [
        receipts[1:],
        receipts + [receipts[-1]],
        [dict(receipts[0], history="b"), *receipts[1:]],
        [*receipts[:2], dict(receipts[2], projection="1")],
        [*receipts[:2], dict(receipts[2], ids="testold")],
    ]:
        with pytest.raises(ValueError):
            verify_cells(ref, broken, split)


def test_collect_fails_on_nonzero_terminal_forgetting_and_cross_budget_id_drift():
    from experiments.long_training_retention.combine import verify_scores

    ref = dict(method="fisher", tag="ouro-trace", budget=1000)
    split = [dict(task="last", dev_rows=2, unique_normalized_dev_prompts=2)]
    items = [
        dict(
            **ref,
            position=1,
            task="last",
            item=j,
            cluster=j,
            A=100,
            P=100,
            S=100,
            M=0,
            trim_A=100,
            trim_P=100,
            trim_S=100,
            trim_M=0,
            tokens_A=2,
            tokens_P=2,
            valid_A=-1,
            valid_P=-1,
            length_A=0,
            length_P=0,
        )
        for j in [0, 1]
    ]
    clusters, controls = {}, {}
    verify_scores(ref, items, split, clusters, controls)
    for broken in [
        items[1:],
        items[::-1],
        [dict(items[0], A=0), items[1]],
        [dict(items[0], cluster=3), items[1]],
        [dict(items[0], M=100), items[1]],
    ]:
        with pytest.raises(ValueError):
            verify_scores(ref, broken, split, clusters, controls)


def test_receipts_must_match_the_actual_item_means_and_archived_projection():
    from experiments.long_training_retention.combine import match_scores

    rows = [dict(position=1, A=100, P=p) for p in [100, 0]] + [dict(position=2, A=100, P=100)]
    receipts = [
        dict(stage=1, position=1, score=100, archived_projection="", method="inflora"),
        dict(stage=2, position=1, score=50, archived_projection="key", method="inflora"),
        dict(stage=2, position=2, score=100, archived_projection="key", method="inflora"),
    ]
    match_scores(rows, receipts, 2)
    with pytest.raises(ValueError):
        match_scores([dict(rows[0], A=0), *rows[1:]], receipts, 2)
    with pytest.raises(ValueError):
        match_scores(rows, [*receipts[:2], dict(receipts[2], archived_projection="other")], 2)


def test_end_to_end_macro_mean_peak_uses_original_and_equal_task_weights():
    from experiments.long_training_retention.analysis import TRACE, MORE, analysis

    panel = {}
    for k in (64, 128, 256):
        panel[k] = {}
        for i, name in enumerate(TRACE):
            n = {"NumGLUE-cm": 41, "NumGLUE-ds": 162, "20Minuten": 200}.get(name, 256)
            # Original peak at 64k. New local endpoint peaks at 128k. Only 41-row task changes afterwards.
            p = 100 if (k == 128 or i != 5) else 0
            s = 100 if k == 64 else 0
            panel[k][name] = [
                [100, p, s, 0] + [0] * len(MORE) + [j % (160 if i == 6 else n)] for j in range(n)
            ]
    result = analysis(("fisher", "ouro-trace"), panel, n=64)
    assert [r["archived_peak"] for r in result["budgets"]] == [1, 0, 0]
    assert [r["P"] for r in result["budgets"]] == [87.5, 100, 87.5]
    assert [r["F"] for r in result["budgets"]] == [12.5, 0, 12.5]
    assert [r["delta_F"] for r in result["contrasts"]] == [-12.5, 0, 12.5]
    assert [r["delta_P"] for r in result["contrasts"]] == [12.5, 0, -12.5]
    assert result["contrasts"][-1]["loo_F_min"] == 0
    assert result["contrasts"][-1]["reason"] == "adjacent+fixed"
    assert len(result["common-correct"]) == 15


def test_exposure_records_are_cumulative_and_updates_are_task_local():
    from experiments.long_training_retention.measure import schedule

    rows = [dict(step=2, optimizer_step=2, examples=31), dict(step=3, optimizer_step=1, examples=42)]
    spans = schedule(rows, 42)
    assert spans[0] == dict(
        seen=31, current_examples=31, later_examples=11, current_updates=2, later_updates=1
    )
    assert spans[1]["current_examples"] == 11 and spans[1]["later_examples"] == 0
    for wrong in (dict(optimizer_step=3), dict(step=2), dict(examples=33)):
        with pytest.raises(ValueError):
            schedule([rows[0], rows[1] | wrong], 42)


def test_online_points_have_real_budget_coordinates_and_only_scalars(tmp_path):
    from experiments.long_training_retention.measure import write_csv
    from experiments.long_training_retention.tracking import records, METRICS
    from experiments.long_training_retention.analysis import TRACE

    group = dict(method="inflora", tag="inkling-trace")
    rows = [dict(**group, budget=b, **dict.fromkeys(METRICS, 0.5), ignored="private") for b in (2000, 1000)]
    tasks = [dict(**group, budget=b, task=t, A=2, P=1, F=1) for b in (1000, 2000) for t in TRACE]
    write_csv(tmp_path / "budgets.csv", rows)
    write_csv(tmp_path / "tasks.csv", tasks)
    pts = records(tmp_path, **group)
    assert [p.step for p in pts] == [1000, 2000]
    assert len(pts[0].values) == len(METRICS) + 3 * len(TRACE)
    assert all(isinstance(x, float) for x in pts[0].values.values())
    assert "ignored" not in str(pts)
    write_csv(tmp_path / "tasks.csv", tasks[:-1])
    with pytest.raises(ValueError):
        records(tmp_path, **group)


def test_peak_diagnostic_has_no_overlap_or_final_budget_in_selection():
    import numpy as np
    from experiments.long_training_retention.diagnostics import split_masks, choose

    # Duplicate prompts must stay together. A/D are averaged over rows, not clusters.
    ids = np.array([0, 0, 1, 2, 3])
    left, right = split_masks(ids, n=10, seed=11)
    assert np.all(left[:, 0] == left[:, 1]) and np.all(right[:, 0] == right[:, 1])
    assert np.all((left > 0) == (right == 0))
    assert np.allclose(left.sum(1), 1) and np.allclose(right.sum(1), 1)
    scores = np.array([[90, 10, 100], [20, 30, 100], [30, 30, 5]])
    assert choose(scores, 2).tolist() == [0, 1, 0]
    with pytest.raises(ValueError):
        choose(scores, 0)


def test_selection_uses_only_the_archived_curve_and_validation_scores_are_held_out():
    import numpy as np
    from experiments.long_training_retention.diagnostics import held_out
    from experiments.long_training_retention.analysis import LABELS

    base = np.zeros((2, 3, len(LABELS)))
    base[:, :, 2] = [[10, 90, 100], [90, 10, 100]]
    base[:, :, 0] = [[0, 40, 90], [20, 0, 90]]
    base[:, :, 1] = [[10, 70, 80], [80, 20, 90]]
    base[:, :, 4] = base[:, :, 0] - base[:, :, 1]
    picked, delta = held_out(base, base[::-1], 2)
    assert list(picked) == [1, 0]
    assert list(delta[:, 0]) == [90, 90]
    assert list(delta[:, 1]) == [70, 70]
    assert list(delta[:, 2]) == [90, 90]
    assert np.allclose(delta[:, 4], 20)


def test_no_truncation_check_requires_all_four_generations_and_reports_empty():
    import numpy as np
    from experiments.long_training_retention.diagnostics import uncapped

    x = np.array([[[40.0, 35.0], [45.0, 20.0]], [[100.0, 100.0], [50.0, 10.0]]])
    flags = np.array([[0, 0], [0, 1]])
    out = uncapped(x, flags, flags * 0, 0, 1)
    assert out == dict(stopped=1, delta_A=5, delta_P=-15, delta_F=20)
    assert uncapped(x, flags + 1, flags, 0, 1)["delta_P"] is None


def test_common_loss_interval_uses_paired_questions_and_handles_empty_support():
    import numpy as np
    from experiments.long_training_retention.diagnostics import pooled

    counts = np.array([[[2.0, 1.0], [4.0, -2.0]], [[2.0, 1.0], [3.0, 0.0]]])
    out = pooled(counts)
    assert out["defined_draws"] == 2
    assert out["pooled_rate_lo"] == pytest.approx(-15.75)
    assert out["pooled_rate_hi"] == pytest.approx(100 * (0.975 / 5 - 0.025 / 6))
    assert pooled(np.zeros_like(counts))["pooled_rate_hi"] is None


def test_signed_retention_plot_negates_and_reverses_uncertainty_limits():
    from experiments.long_training_retention.figures import effect

    entry = {"delta_F": 2.5, "delta_F_lo": -0.5, "delta_F_hi": 6.0}
    assert effect(entry, "-F") == (-2.5, -6.0, 0.5)
    assert effect(entry, "F") == (2.5, -0.5, 6.0)


def test_plot_headlines_include_last_recovery_and_no_missing_peak_claim():
    from experiments.long_training_retention.figures import headline

    rows = [
        dict(method="fisher", tag="ouro-trace", low="64000", high=str(k), reason="peak")
        for k in (128000, 256000, 512000)
    ]
    rows.append(dict(method="fisher", tag="ouro-crg", low="128000", high="256000", reason="adjacent+fixed"))
    rows.append(dict(method="fisher", tag="ouro-crg", low="256000", high="512000", reason="adjacent"))
    rows.append(dict(method="inflora", tag="ouro-trace", low="1000", high="2000", reason="adjacent"))
    assert [r["high"] for _, items in headline(rows) for _, r in items] == [
        "128000",
        "256000",
        "512000",
        "256000",
        "512000",
    ]
    assert not any("*" in label for label, _ in headline(rows)[1][1])


def test_no_compressed_adjacency_and_no_post_peak_selection_on_partial_runs():
    from experiments.long_training_retention.analysis import intervals, require_grid
    from experiments.long_training_retention.combine import REPORT

    assert "adjacent" not in intervals([64, 256], 64)[(64, 256)]
    with pytest.raises(ValueError):
        require_grid({("fisher", "ouro-trace"): {64: {}, 256: {}}}, REPORT)
    with pytest.raises(ValueError):
        require_grid({("fisher", "ouro-trace"): {64: {}, 256: {}}}, REPORT, partial=True, publish=True)


def test_archive_matched_budgets_come_before_stage_analysis():
    from experiments.long_training_retention.combine import archived_peaks, REPORT

    peaks = archived_peaks(REPORT)
    assert len(peaks) == 8
    assert peaks["fisher", "ouro-trace"] == 64 and peaks["fisher", "inkling-trace"] == 32
    assert peaks["fisher", "ouro-crg"] == 512 and peaks["fisher", "inkling-crg"] == 256


def test_no_implied_peak_when_original_peak_is_absent():
    from experiments.long_training_retention.analysis import intervals
    from experiments.long_training_retention.diagnostics import selection

    pairs = intervals([128, 256], 64)
    assert pairs[128, 256] == "adjacent+fixed"
    assert selection(("fisher", "ouro-trace"), {64: {}, 256: {}}) == ([], [])


def test_retrospective_followup_completes_only_seen_tasks():
    from experiments.long_training_retention.trajectory import intermediate, FOCUS
    from experiments.long_training_retention.native import cells

    assert list(intermediate(4)) == [(2, 1), (3, 1), (3, 2)]
    assert FOCUS == {
        "ouro-trace": (64000, 256000),
        "inkling-trace": (32000, 256000),
        "ouro-crg": (256000, 512000),
        "inkling-crg": (256000, 512000),
    }
    for n in (8, 10):
        assert set(intermediate(n)).isdisjoint(cells(n))
        assert set(intermediate(n)) | set(cells(n)) == {
            (k, i) for k in range(1, n + 1) for i in range(1, k + 1)
        }


def test_stagewise_forgetting_differences_telescope_and_use_the_full_denominator():
    from experiments.long_training_retention.trajectory import matrix, stage_contrasts

    order = ("a", "b", "c")
    scores = [[[30], [50, 60], [25, 50, 75]], [[40], [50, 65], [20, 35, 78]]]
    tables = []
    for tri in scores:
        rows = [
            dict(stage=k, position=i, task=order[i - 1], score=x)
            for k, vals in enumerate(tri, 1)
            for i, x in enumerate(vals, 1)
        ]
        tables.append(matrix(rows, order))
        with pytest.raises(ValueError):
            matrix(rows[:-1], order)
        with pytest.raises(ValueError):
            matrix(rows + [rows[0]], order)
    flows, by_task = stage_contrasts(*tables, order)
    # Old gaps at endpoint: low 5,10,0 and high 20,30,0.
    assert sum(r["delta_F"] for r in flows) == pytest.approx(35 / 3)
    assert flows[0]["delta_F"] == pytest.approx(10 / 3)
    assert flows[1]["delta_F"] == pytest.approx(25 / 3)
    assert sum(r["delta_F"] for r in by_task if r["task"] == "a") == 15
    assert sum(r["delta_F"] for r in by_task if r["task"] == "b") == 20


def test_intermediate_paired_draws_reconstruct_terminal_change_exactly():
    from experiments.long_training_retention.trajectory import per_stage
    import numpy as np

    # Three stage scores for task 1, two budgets. First change to the gap is +2, second is -4.
    paths = np.array([[[12, 10, 5], [16, 12, 11]], [[10, 8, 3], [12, 8, 7]]], float)
    runs = per_stage(paths, np.array([0, 1]), n=64, seed=11)
    assert runs.shape == (64, 2)
    assert np.allclose(runs, np.array([2, -4]))


def test_report_does_not_substitute_zero_for_unseen_tasks():
    from experiments.long_training_retention.tables import path_table

    rows = [
        dict(stage=1, position=1, learned="a", task="a", score=0),
        dict(stage=2, position=1, learned="b", task="a", score=10),
        dict(stage=2, position=2, learned="b", task="b", score=20),
    ]
    txt = path_table(rows, ["a", "b"])
    assert "0.00 | —" in txt and "10.00 | 20.00" in txt
    with pytest.raises(ValueError):
        path_table(rows[:-1], ["a", "b"])


def test_new_task_and_old_task_stage_terms_share_one_denominator_and_paired_draws():
    from experiments.long_training_retention.trajectory import complete_flows
    import numpy as np

    order = ["first", "last"]
    low = {(1, 1): 30, (2, 1): 10, (2, 2): 10}
    high = {(1, 1): 40, (2, 1): 20, (2, 2): 30}
    flows = [dict(stage=2, learned="last", low_F=10, high_F=10, delta_F=0)]
    draws = np.zeros((4, 2, 3))
    draws[:, :, 0] = [[5, 10]] * 4
    draws[:, :, 1] = draws[:, :, 0]
    changes = np.zeros((4, 1))
    final = complete_flows([low, high], order, flows, changes, draws)
    assert len(final) == 2 and final[0]["delta_F"] == 0
    assert [r["delta_A"] for r in final] == [5, 10]
    assert sum(r["delta_P"] for r in final) == 15
    assert final[0]["delta_P_hi"] == 5
    changes[2, 0] = 3
    with pytest.raises(ValueError):
        complete_flows([low, high], order, flows, changes, draws)


def test_exploratory_last_point_reuses_same_64k_path_and_excludes_earlier_unplanned_points():
    from experiments.long_training_retention.trajectory import FOCUS, windows, targets, intermediate

    assert list(windows()) == list(FOCUS.items()) + [("ouro-trace", (64000, 512000))]
    assert targets("ouro-trace") == [64000, 256000, 512000]
    assert sum(len(targets(tag)) for tag in FOCUS) == 9
    assert (
        sum(len(targets(tag)) * len(list(intermediate(8 if tag.endswith("trace") else 10))) for tag in FOCUS)
        == 249
    )


def test_report_keeps_the_shared_trajectory_once_and_shows_both_comparisons(tmp_path):
    from experiments.long_training_retention.tables import trajectories
    from experiments.long_training_retention.measure import write_csv

    rows = [
        dict(tag="ouro-trace", budget=b, stage=1, position=1, learned="a", task="a", score=20)
        for b in [64000, 256000, 512000]
    ]
    write_csv(tmp_path / "path.csv", rows)
    stages = [
        dict(
            tag="ouro-trace",
            low=64000,
            high=b,
            learned="a",
            low_F=0,
            high_F=0,
            **{f"delta_{k}{s}": 0 for k in "AFP" for s in ("", "_lo", "_hi")},
        )
        for b in (256000, 512000)
    ]
    write_csv(tmp_path / "stages.csv", stages)
    blocks = trajectories(tmp_path, "ouro-trace", ["a"])
    assert sum("刚学完 |" in v for v in blocks) == 3
    assert sum("旧项损失变化 |" in v for v in blocks) == 2


def test_stage_plot_separates_overlapping_contrasts_and_has_every_stage():
    from experiments.long_training_retention.figures import stage_groups

    rows = [
        dict(tag="ouro-trace", low=64000, high=b, stage=i + 1, learned=f"t{i}")
        for b in [256000, 512000]
        for i in range(8)
    ]
    grouped = stage_groups(rows, "trace")
    assert len(grouped) == 2 and [len(values) for label, values in grouped] == [8, 8]
    assert "256k" in grouped[0][0] and "512k" in grouped[1][0]
    with pytest.raises(ValueError):
        stage_groups(rows[:-1], "trace")


def test_stage_tracking_publishes_only_seen_tasks_and_validates_anchors():
    from experiments.long_training_retention.tracking import trajectory_points

    tag = "ouro-trace"
    rows = [
        dict(tag=tag, budget=b, stage=k, position=i, task=str(i), score=20 + k - i)
        for b in [64000, 256000, 512000]
        for k in range(1, 9)
        for i in range(1, k + 1)
    ]
    series = trajectory_points(tag, rows)
    assert list(series) == [64000, 256000, 512000]
    assert len(series[64000]) == 36 and "stage_02/3" not in series[64000]
    assert series[256000]["stage_07/3"] == 24
    with pytest.raises(ValueError):
        trajectory_points(tag, rows[1:])


def test_long_budget_cohort_uses_all_immediate_answers_and_preserves_macro_weights():
    from experiments.long_training_retention.analysis import MORE, TRACE
    from experiments.long_training_retention.diagnostics import fixed_cohort

    panel = {}
    for b in (16, 32, 64, 128, 256):
        panel[b] = {}
        for task in TRACE:
            n = {"NumGLUE-cm": 41, "NumGLUE-ds": 162, "20Minuten": 200}.get(task, 256)
            group = []
            for j in range(n):
                # Row 1 fails at only the middle budget and never joins the common subset.
                a = 100 if task == "NumGLUE-cm" and b > 16 and (j == 0 or (j == 1 and b != 64)) else 0
                p = a
                if b == 256 and task == "NumGLUE-cm" and j in (0, 1):
                    p = 0
                if task == "MeetingBank":
                    a, p = 80, 75 if b == 256 else 80
                cluster = j % 160 if task == "NumGLUE-ds" else j
                group.append([a, p, 0, 0] + [0] * len(MORE) + [cluster])
            panel[b][task] = group
    curve, contrasts = fixed_cohort("inkling-trace", panel, peak=32, n=64)
    all_rows = [r for r in curve if r["task"] == "all"]
    assert [r["budget"] for r in all_rows] == [32000, 64000, 128000, 256000]
    assert {r["common"] for r in all_rows} == {1}
    assert {r["eligible"] for r in all_rows} == {256 * 3 + 41 + 162}
    assert [r["lost"] for r in all_rows] == [0, 0, 0, 1]
    assert all_rows[-1]["rate"] == 100
    # Both archived endpoint series are referenced to the same A-defined subset, even for mixed.
    assert [r["wrong_S"] for r in all_rows] == [1] * 4
    assert [r["wrong_M"] for r in all_rows] == [1] * 4
    assert all_rows[0]["wrong_S"] != all_rows[0]["lost"]
    assert all_rows[-1]["fixed_F"] == pytest.approx(100 / 41 / 8)
    assert all(r["rate"] is None for r in curve if r["task"] == "FOMC")
    last = next(r for r in contrasts if (r["low"], r["high"]) == (32000, 256000))
    assert last["delta_fixed_F"] == pytest.approx(100 / 41 / 8)
    assert last["delta_rest_F"] == pytest.approx((100 / 41 + 5) / 8)
    assert last["delta_F"] == pytest.approx((200 / 41 + 5) / 8)
    del panel[64]
    with pytest.raises(ValueError):
        fixed_cohort("inkling-trace", panel, peak=32, n=64)


def test_fixed_cohort_figure_requires_same_question_counts_and_real_budget_grid():
    from experiments.long_training_retention.figures import cohort_rows

    rows = [
        dict(tag="inkling-trace", task="all", budget=b * 1000, common=50, eligible=100, lost=2, wrong_S=3)
        for b in (32, 64, 128, 256)
    ]
    assert cohort_rows(rows[::-1], "inkling-trace") == rows
    with pytest.raises(ValueError):
        cohort_rows(rows, "ouro-trace")
    with pytest.raises(ValueError):
        cohort_rows([dict(rows[0], common=49), *rows[1:]], "inkling-trace")
    with pytest.raises(ValueError):
        cohort_rows([*rows[:-1], dict(rows[-1], wrong_S=51)], "inkling-trace")


def test_fixed_cohort_table_separates_endpoint_errors_from_later_loss():
    from experiments.long_training_retention.tables import fixed_table

    rows = [
        dict(
            tag="inkling-trace",
            task="all",
            budget=b,
            common="300",
            eligible="971",
            lost=2,
            wrong_S=3,
            wrong_M=7,
            rate=2 / 3,
            fixed_F=0.23,
        )
        for b in (32000, 64000, 128000, 256000)
    ]
    text = fixed_table(rows, "inkling-trace")
    assert "300 / 971" in text
    assert "| 32k | 2 | 0.67 | 0.23 | 3 | 7 |" in text
    assert "512k" not in text


def test_change_in_serial_advantage_pairs_both_methods_per_prompt():
    from experiments.long_training_retention.analysis import CRG, MORE, analysis

    # Both methods gain different amounts on every prompt, with a constant 10-point difference.
    panel = {}
    for b in (128, 256):
        panel[b] = {}
        for task in CRG:
            panel[b][task] = [
                [100, 100, 0 if b == 128 else 10 + j % 80, 0 if b == 128 else j % 80] + [0] * len(MORE) + [j]
                for j in range(256)
            ]
    result = analysis(("fisher", "ouro-crg"), panel, n=64)
    row = result["contrasts"][0]
    assert row["delta_advantage"] == pytest.approx(10)
    assert row["delta_advantage_lo"] == pytest.approx(10)
    assert row["delta_advantage_hi"] == pytest.approx(10)
    assert row["delta_P"] == row["delta_F"] == 0


def test_same_old_tasks_at_last_boundary_and_rescaled_stage_interval():
    from experiments.long_training_retention.tables import boundary

    # The new task has an extreme score and is excluded from both means.
    low = {(2, 1): 60, (2, 2): 70, (3, 1): 50, (3, 2): 80, (3, 3): 0}
    high = {(2, 1): 72, (2, 2): 68, (3, 1): 57, (3, 2): 65, (3, 3): 100}
    stage = dict(low_F=0, high_F=6, delta_F=6, delta_F_lo=-2, delta_F_hi=10)
    result = boundary(low, high, 3, stage)
    assert result["before_low"] == result["after_low"] == 65
    assert result["before_high"] == 70
    assert result["after_high"] == 61
    assert (result["delta_before"], result["delta_after"], result["delta_loss"]) == (5, -4, 9)
    assert result["delta_loss_lo"] == -3 and result["delta_loss_hi"] == 15
    with pytest.raises(ValueError):
        boundary(low, high, 3, stage | {"delta_F": 9})


def test_inf_archive_boundary_requires_committed_record_and_model():
    from experiments.long_training_retention.inflora_archive import check_record

    stage = dict(step=128, stage=2, model="x", signature="train", tokens=512, examples=256, closed={})
    proof = dict(step=128, k=2, model="x", training="train", record="digest", tokens=512, examples=256)
    check_record(stage, proof, "digest")
    for key, value in (("stage", 1), ("tokens", 511), ("model", "y"), ("closed", None)):
        with pytest.raises(ValueError):
            check_record(stage | {key: value}, proof, "digest")
    with pytest.raises(ValueError):
        check_record(stage, proof, "different")


def test_inf_archive_same_backend_contrast_excludes_unseen_and_closes_at_last():
    import numpy as np
    from experiments.long_training_retention.inflora_archive import compare

    # task a is learned in both, but lost in the longer run. Terminal b also improves.
    low = np.array([[100, 100, 25], [0, 0, 25]])
    high = np.array([[100, 0, 35], [100, 100, 35]])
    data = {
        (128000, "a"): (low[:1], [0]),
        (128000, "b"): (low[1:], [0]),
        (256000, "a"): (high[:1], [0]),
        (256000, "b"): (high[1:], [0]),
    }
    budgets, change = compare(data, ("a", "b"), n=64)
    assert [b["F"] for b in budgets] == [0, 50]
    assert change["delta_P"] == 0
    assert change["delta_M"] == 10
    assert change["delta_A"] == change["delta_F"] == change["delta_F_lo"] == 50
    data[256000, "b"] = (np.array([[100, 0, 35]]), [0])
    with pytest.raises(ValueError):
        compare(data, ("a", "b"), n=64)


def test_inf_archive_numeric_tracking_covers_every_seen_and_future_task(tmp_path):
    from experiments.long_training_retention.analysis import CRG
    from experiments.long_training_retention.measure import write_csv
    from experiments.long_training_retention.tracking import archive_records

    summary, path = [], []
    for b in (128000, 256000):
        summary.append(dict(budget=b, A=60, P=60, M=58, F=0, loss=3, gain=3, advantage=2))
        for k in range(1, 11):
            for i, task in enumerate(CRG, 1):
                path.append(dict(budget=b, stage=k, task=task, position=i, score=60 if i <= k else 20))
    write_csv(tmp_path / "budgets.csv", summary)
    write_csv(tmp_path / "path.csv", path)
    points = archive_records(tmp_path)
    assert [p.step for p in points] == [128000, 256000]
    assert points[0].values["stage_01/ab"] == 20
    assert points[1].values["stage_10/ab"] == 60
    assert points[0].values["mean/F"] == 0
    write_csv(tmp_path / "path.csv", path[:-1])
    with pytest.raises(ValueError):
        archive_records(tmp_path)


def test_inf_archive_rejects_inputs_that_do_not_match_pinned_git_content(tmp_path, monkeypatch):
    from experiments.long_training_retention import inflora_archive as extra
    import subprocess

    def record(cmd):
        assert cmd[-1] == "a" * 40 + ":data/pair.zip"
        return b"old"

    monkeypatch.setattr(subprocess, "check_output", record)
    path = tmp_path / "data" / "pair.zip"
    path.parent.mkdir()
    path.write_bytes(b"old")
    extra.check_blob(tmp_path, path, "a" * 40)
    path.write_bytes(b"new")
    with pytest.raises(ValueError):
        extra.check_blob(tmp_path, path, "a" * 40)


def test_stage_band_uses_maximum_over_the_same_paired_draw():
    import numpy as np
    from experiments.long_training_retention.trajectory import simultaneous

    draws = np.array([[1, 0], [0, -2], [-1, 0], [0, 2]], dtype=float)
    center = np.array([4, -5])
    result = simultaneous(center, draws + center)
    assert np.allclose(result["lo"], [3, -7])
    assert np.allclose(result["hi"], [5, -3])
    # Matching rows, not combining maximum quantiles of individual components.
    varied = np.eye(40)
    shared = np.tile(varied[:, 0:1], (1, 40))
    assert simultaneous(np.zeros(40), varied)["q"] > simultaneous(np.zeros(40), shared)["q"]
    with pytest.raises(ValueError):
        simultaneous(center, draws[:, :1])
    with pytest.raises(ValueError):
        simultaneous(center, np.zeros_like(draws))


def test_old_task_scaling_also_applies_to_simultaneous_intervals():
    from experiments.long_training_retention.tables import boundary

    lo = {(1, 1): 40, (2, 1): 45}
    hi = {(1, 1): 50, (2, 1): 30}
    stage = dict(
        low_F=-2.5, high_F=10, delta_F=12.5, delta_F_lo=6, delta_F_hi=19, family_F_lo=-2, family_F_hi=27
    )
    got = boundary(lo, hi, 2, stage)
    assert (got["family_loss_lo"], got["family_loss_hi"]) == (-4, 54)


@pytest.mark.parametrize(
    "changed",
    [
        "method,score\nA,1.1\n",
        "name,score\nA,1\n",
        "method,score\nB,1\n",
        "method,score\nA\n",
        "method,score\nA,1,2\n",
        "method,score\n",
    ],
)
def test_offline_rebuild_requires_the_same_numeric_tables(tmp_path, changed):
    from experiments.long_training_retention.verify import check_csv

    expected, new = tmp_path / "expected.csv", tmp_path / "rebuilt.csv"
    expected.write_text("method,score\nA,1\n")
    new.write_text("method,score\nA,1.000000000001\n")
    check_csv(expected, new)
    new.write_text(changed)
    with pytest.raises(ValueError, match="expected.csv"):
        check_csv(expected, new)

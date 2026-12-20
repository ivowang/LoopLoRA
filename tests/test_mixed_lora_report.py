from importlib import import_module
import json

import pytest


def test_mixed_swanlab_uses_budget_axis_and_omits_transfer(tmp_path):
    tracking = import_module("experiments.mixed-lora-seed11.tracking")
    cfg = {"depths": [4], "train_depth": 4}
    meta = {"budget_cuts": [1, 3], "order": ["a", "b"]}
    scores = {task: {"count": 1, "ids_sha256": task, "score": val} for task, val in [("a", .4), ("b", .8)]}
    frozen = {"4": scores}
    data = {"meta": meta, "rows": [{"update": u, "target_tokens": 10, "batch_loss": u} for u in range(1, 4)]}
    (tmp_path / "training.json").write_text(json.dumps(data))
    for i in (2, 1):
        shard = {"_meta": {"stage": i, "depth": 4}, "4": scores}
        (tmp_path / f"evaluation-{i}-depth-4.json").write_text(json.dumps(shard))
        points, done = tracking.collect(tmp_path, cfg, frozen, "trace")
        assert not done
        assert [p.step for p in points if p.stream == "depth_4"] == ([0] if i == 2 else [0, 1, 3])
    (tmp_path / "results.json").write_text(json.dumps({"final": scores}))
    points, done = tracking.collect(tmp_path, cfg, frozen, "trace")
    assert done
    final, = [p for p in points if p.stream == "final"]
    assert final.values["final/trace_macro"] == pytest.approx(60.)
    assert not any("bwt" in k or "immediate" in k for k in final.values)


def test_swanlab_check_detects_missing_or_modified_intermediate_points():
    from unittest.mock import Mock
    tracking = import_module("experiments.mixed-lora-seed11.tracking")
    points = [tracking.online.Point("train", i, {"train/loss": v}) for i, v in [(1, .8), (10, .3), (20, .1)]]
    original = [{"index": point.step, "data": point.values["train/loss"]} for point in points]
    run = Mock(state="FINISHED")

    def check(series):
        run.metrics.return_value = {"list": [{"key": "train/loss", "metrics": series}]}
        return tracking.check_series(run, points)

    assert check(original) == (1, 3)
    for bad in (original[1:], original[::-1], original + original[-1:],
                [original[0], {"index": 10, "data": .31}, original[-1]]):
        with pytest.raises(ValueError):
            check(bad)
    run.state = "RUNNING"
    with pytest.raises(ValueError):
        check(original)


def test_offline_final_is_unweighted_and_last_only():
    report = import_module("experiments.mixed-lora-seed11.report")
    identities = {"a": {"ids_sha256": "a", "count": 1}, "b": {"ids_sha256": "b", "count": 9}}

    def row(a, b):
        return {t: dict(identities[t], score=score, predictions_sha256=t*64)
                for t, score in (("a", a), ("b", b))}

    matrix = {"1": row(.8, .8), "2": row(.1, .6)}
    metrics = report.summarize(matrix, identities, "trace")
    assert metrics == {"average": .35, "scores": {"1": .8, "2": .35}, "generations": 20}
    with pytest.raises(ValueError):
        report.summarize({"1": row(.8, .8)}, identities, "trace")
    for bad in ({"ids_sha256": "z"}, {"score": float("nan")}, {"count": 2}, {"predictions_sha256": ""}):
        matrix["2"] = row(.1, .6)
        matrix["2"]["a"].update(bad)
        with pytest.raises(ValueError):
            report.summarize(matrix, identities, "trace")


def test_training_audit_checks_sequence_coverage_and_target_lengths():
    report = import_module("experiments.mixed-lora-seed11.report")
    groups = [[[(0, 0), (1, 0)], [(0, 1), (1, 1)]]]
    history = [{"task": t, "tokens": 6, "train_examples": 2, "example_exposures": 2,
                "updates": 1} for t in ["a", "b"]]
    rows = [dict(update=i, epoch=1, examples=2, tasks=2, target_tokens=6, padded_tokens=16,
                 peak_bytes=1000, seconds=i/2, batch_loss=.25, grad_norm=.1) for i in (1, 2)]
    out = report.audit_budget(history, groups, rows)
    assert out["updates"] == 2 and out["tokens"] == 12 and out["examples"] == 4
    assert out["task_coverage"] == {"2": 2}
    assert report.decode_csv(report.encode_csv(rows)) == rows
    for bad in ({"update": 2}, {"tasks": 1}, {"target_tokens": 1}, {"seconds": -1},
                {"grad_norm": float("inf")}, {"examples": 3}, {"epoch": 2}):
        with pytest.raises(ValueError):
            report.audit_budget(history, groups, [rows[0] | bad, rows[1]])
    with pytest.raises(ValueError):
        report.audit_budget(history, [[groups[0][0]] * 2], rows)


def test_crg_rejects_wrong_correct_count():
    report = import_module("experiments.mixed-lora-seed11.report")
    samples = {"a": dict(count=400, ids_sha256="a")}
    row = {"a": dict(samples["a"], predictions_sha256="a"*64, score=.25, correct=100, format_valid=150)}
    assert report.summarize({"1": row}, samples, "crg")["average"] == .25
    for bad in ({"score": .26}, {"correct": 101}, {"format_valid": 45}):
        with pytest.raises(ValueError):
            report.summarize({"1": {"a": row["a"] | bad}}, samples, "crg")


def test_task_weight_is_the_mean_of_per_step_fractions():
    mix = import_module("experiments.mixed-lora-seed11.supervision")
    lengths = [[[10, 9], [3, 1]], [[4, 1], [3, 1]]]
    batches = [[[(0, 0), (1, 0)], [(0, 1), (1, 1)]]]
    rows = [dict(target_tokens=k) for k in (10, 2)]
    weights = mix.fractions(lengths, batches, rows)
    assert weights == pytest.approx([.7, .3])
    assert weights[0] != pytest.approx(10 / 12)
    with pytest.raises(ValueError):
        mix.fractions(lengths, batches, rows[::-1])
    with pytest.raises(ValueError):
        mix.fractions(lengths, batches, rows[:1])
    lengths[0][0] = [9, 9]
    with pytest.raises(ValueError):
        mix.fractions(lengths, batches, rows)


def test_archived_lengths_recover_the_training_loss_denominators():
    mix = import_module("experiments.mixed-lora-seed11.supervision")
    trace, trace_packing = mix.measure("ouro", "trace")
    assert trace_packing == (18_438_000, 30_229_900, 710, 5161)
    assert sum(t[0] for t in trace.values()) == 35_235
    assert sum(t[2] for t in trace.values()) == 2_199_155
    assert trace["FOMC"][:3] == (5_000, 315 / 2220, 10_000)
    assert trace["ScienceQA"][0] == trace["FOMC"][0]
    assert trace["ScienceQA"][3] == pytest.approx(.47579, abs=.00001)
    assert trace["FOMC"][3] == pytest.approx(.00484, abs=.00001)
    crg, crg_packing = mix.measure("ouro", "crg")
    assert crg_packing == (7_338_480, 14_306_384, 0, 3000)
    assert {t[:2] for t in crg.values()} == {(4_800, .1)}
    assert sum(t[2] for t in crg.values()) == 865_647
    assert crg["binary_matrix"][3] == pytest.approx(.25077, abs=.00001)
    assert mix.measure("inkling", "trace")[1] == (15_650_624, 18_112_801, 6003, 11848)
    assert mix.measure("inkling", "crg")[1] == (7_053_569, 9_191_466, 3, 6003)


def test_check_actual_microbatches_and_lora_weights():
    from types import SimpleNamespace

    import torch
    from looplora.training import Encoded

    audit = import_module("experiments.mixed-lora-seed11.audit")
    examples = [[Encoded([1] * i, [1] * j)] for i, j in [(7, 2), (2, 1), (3, 1)]]
    config = SimpleNamespace(micro_batch=2, microbatch_tokens=8)
    groups = [[[(0, 0), (1, 0), (2, 0)]]]
    row = dict(examples=3, tasks=3, epoch=1, update=1, target_tokens=4, padded_tokens=13)
    assert audit.replay_batches(examples, config, groups, [row])["microbatches"] == 2
    with pytest.raises(ValueError):
        audit.replay_batches(examples, config, groups, [row | {"padded_tokens": 14}])
    bank = {"core.0.q_proj": {"all": {"branches": [{"a": torch.ones(8, 2), "b": torch.ones(3, 8)}]}}}
    assert len(audit.factors(bank, {"core.0.q_proj": (2, 3)})) == 64
    bank["core.0.q_proj"]["all"]["branches"][0]["b"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        audit.factors(bank, {"core.0.q_proj": (2, 3)})


@pytest.mark.parametrize("model,bench,cuts", [
    ("ouro", "trace", [315, 630, 945, 1260, 1575, 1625, 1905, 2220]),
    ("inkling", "trace", [315, 630, 945, 1260, 1575, 1625, 1905, 2220]),
    ("ouro", "crg", list(range(300, 3001, 300))),
    ("inkling", "crg", list(range(300, 3001, 300))),
])
def test_comparison_uses_every_task_at_each_true_budget(model, bench, cuts):
    curves = import_module("experiments.mixed-lora-seed11.curves")
    source, run = curves.archive(model, bench)
    row = {"matrix": run["matrix"], "meta": {"budget_cuts": cuts, "order": source["order"]},
           "metrics": {"average": run["metrics"]["average"]}}
    steps, scores, final = curves.comparison(model, bench, row)
    assert steps == [0, *cuts]
    assert set(scores) == {"lora", "mixed", "final-fisher", "ours-rank8", "ours-rank32"}
    assert scores["mixed"] == scores["lora"]
    assert scores["lora"][-1] == pytest.approx(100 * run["metrics"]["average"])
    assert len({s[0] for s in scores.values()}) == 1
    assert list(final) == source["order"]
    for task, values in final.items():
        point = run["matrix"][str(len(cuts))][task]
        assert values["count"] == point["count"]
        assert values["mixed"] == values["lora"] == point["score"]
    for key in scores:
        assert 100 * sum(v[key] for v in final.values()) / len(final) == pytest.approx(scores[key][-1])
    task = source["order"][0]
    row["matrix"]["1"][task]["count"] += 1
    with pytest.raises(ValueError):
        curves.comparison(model, bench, row)
    row["matrix"]["1"][task]["count"] -= 1
    row["meta"]["budget_cuts"] = [0, *cuts[1:]]
    with pytest.raises(ValueError):
        curves.comparison(model, bench, row)


def test_comparison_differences_use_full_precision_and_task_macro_average():
    curves = import_module("experiments.mixed-lora-seed11.curves")
    final = {
        "a": {"count": 3, "mixed": .65006, "lora": .50004, "final-fisher": .60, "ours-rank8": .7, "ours-rank32": .6},
        "b": {"count": 555, "mixed": .1, "lora": .2, "final-fisher": .2, "ours-rank8": .2, "ours-rank32": .4},
    }
    table = curves.task_table(final, "trace")
    assert "| a | 3 | 65.01 | 50.00 | 60.00 | 70.00 | 60.00 | +15.00 | +5.01 | -4.99 | +5.01 |" in table
    assert "| 宏平均 | 558 | 37.50 | 35.00 | 40.00 | 45.00 | 50.00 | +2.50 | -2.50 | -7.50 | -12.50 |" in table
    panels = {(m, b): ([0, 1], None, final) for m in curves.MODELS for b in curves.BENCHMARKS}
    differences = curves.delta_table(panels)
    assert "| Inkling TRACE | +2.50 | -2.50 | -7.50 | -12.50 |" in differences
    assert "| Ouro CRG | +2.501 | -2.497 | -7.497 | -12.497 |" in differences
    assert differences in curves.task_report(panels)


def test_manuscript_includes_only_audited_joint_endpoints():
    report = import_module("experiments.mixed-lora-seed11.report")
    trajectory = import_module("experiments.trace-native-ce-seed11.trajectory")
    paper = trajectory.PAPER.read_text()
    index = trajectory.DOCS.read_text()
    label = "LoRA + mixed training（离线）"
    cells = []
    generations = 0
    examples = updates = tokens = checkpoints = task_scores = 0
    plans = {}
    swan = report.read(report.HERE / "swanlab-runs.json")
    recipe = (report.HERE / "README.md").read_text()
    for model in ("ouro", "inkling"):
        for bench in ("trace", "crg"):
            stem = f"{model}-{bench}"
            metrics = report.published(model, bench)
            value = report.percent(metrics["average"], bench)
            assert metrics["generations"] == (62352 if bench == "trace" else 40000)
            cells.append(value)
            data = report.read(report.REPORT / f"{stem}.json")
            assert data["swanlab"] == swan[f"{model}/{bench}/lora-mixed"]
            assert data["swanlab"]["url"] in recipe
            assert plans.setdefault(bench, data["meta"]["plan_sha256"]) == data["meta"]["plan_sha256"]
            generations += metrics["generations"]
            examples += data["budget"]["examples"]
            updates += data["budget"]["updates"]
            tokens += data["budget"]["tokens"]
            checkpoints += len(data["checkpoints"])
            task_scores += sum(len(row) for row in data["matrix"].values())
            assert f"[{value}](../experiments/mixed-lora-seed11/report/{stem}.md)" in index
            section = paper.partition(f"<!-- results {stem} -->")[2].strip().split("\n\n")[0]
            assert f"| {label} | {value} | — | — | — | — |" in section
    assert len(cells) == 4
    assert (checkpoints, task_scores, generations) == (36, 328, 204_704)
    assert (examples, updates, tokens) == (166_470, 10_440, 5_973_772)
    assert "尚未完成核验的组合" not in paper
    overview = f"| {label} | " + " | ".join(cells) + " |"
    assert overview in paper
    assert trajectory.paper_text(paper.replace(overview, overview.replace(cells[1], "99.123"))) == paper


def test_mixed_comparison_and_repeat_tables_can_be_reconstructed_from_the_checkout():
    from xml.etree import ElementTree
    curves = import_module("experiments.mixed-lora-seed11.curves")
    repeats = import_module("experiments.mixed-lora-seed11.repeats")
    mix = import_module("experiments.mixed-lora-seed11.supervision")
    paper = (curves.HERE.parents[1] / "paper.md").read_text()
    panels = curves.collect()
    assert curves.task_report(panels) == (curves.REPORT / "comparison.md").read_text()
    assert curves.delta_table(panels) in paper
    assert mix.report() == (curves.REPORT / "supervision.md").read_text()
    assert repeats.table() in paper
    figure = curves.REPORT / "performance-by-step.svg"
    assert str(figure.relative_to(curves.HERE.parents[1])) in paper
    texts = [node.text for node in ElementTree.parse(figure).iter("{http://www.w3.org/2000/svg}text")]
    for (_, bench), (_, scores, _) in panels.items():
        for values in scores.values():
            assert curves.percent(values[-1]/100, bench) in texts


def test_generation_replay_detects_text_and_accuracy_independently():
    replay = import_module("experiments.mixed-lora-seed11.replay")
    old = [{"id": "a", "prediction": "1", "correct": True, "finish_reason": "stop"},
           {"id": "b", "prediction": "2", "correct": False, "finish_reason": "stop"}]
    fresh = [old[0] | {"prediction": "0", "correct": False},
             old[1] | {"prediction": "3", "correct": True, "finish_reason": "length"}]
    checked = replay.diff(old, fresh)
    assert checked == {"count": 2, "text": 2, "finish": 1, "correct_to_wrong": 1, "wrong_to_correct": 1}
    with pytest.raises(ValueError):
        replay.diff(old, fresh[::-1])


@pytest.mark.parametrize("model", ["ouro", "inkling"])
def test_deployed_hash_reads_real_q_and_v_slices(tmp_path, model):
    from types import SimpleNamespace as Node
    from safetensors.torch import save_file
    import torch
    replay = import_module("experiments.mixed-lora-seed11.replay")
    bank = {}
    frozen = {}
    weight = torch.zeros((6, 2), dtype=torch.bfloat16)
    for target, index, value in [("q_proj", 0, .5), ("v_proj", 5, 1.)]:
        a = torch.ones(1, 2)
        b = torch.tensor([[value]])
        bank[f"core.0.{target}"] = {"all": {"branches": [{"a": a, "b": b}]}}
        name = f"model.layers.0.self_attn.{target}.weight"
        if model == "inkling":
            name = f"model.llm.layers.0.attn.{'wq_du' if index == 0 else 'wv_dv'}.weight"
        frozen[name] = torch.ones((1, 2), dtype=weight.dtype)
        weight[index] = 1 + value
    path = tmp_path / "model.safetensors"
    save_file(frozen, str(path))
    layer = Node(self_attn=Node(q_size=1, kv_size=1, qkv_proj=Node(weight=weight)),
                 attn=Node(qkvr=Node(weight=weight), split_sizes=[1] * 6))
    net = Node(model=Node(layers=[layer]))
    opts = dict(backbone=model, weights=str(path), bank=bank)
    original = replay.deployed(net, **opts)
    weight[1, 0] = 11
    assert replay.deployed(net, **opts) == original
    weight[-1, 0] = 7
    with pytest.raises(ValueError, match="vLLM"):
        replay.deployed(net, **opts)


def test_offline_replay_audit_is_bound_to_the_primary_checkpoint():
    from copy import deepcopy
    repeat = import_module("experiments.mixed-lora-seed11.repeats")
    report = import_module("experiments.mixed-lora-seed11.report")
    main = report.read(report.REPORT / "ouro-crg.json")
    replay = report.read(report.REPORT / "repeats/ouro-crg.json")
    repeat.verify(main, replay)
    assert replay["averages"]["original"] == main["metrics"]["average"]
    for field in ("fresh", "restored"):
        bad = deepcopy(replay)
        bad["weights"]["final"][field] = "9" * 64
        with pytest.raises(ValueError):
            repeat.verify(main, bad)
    bad = deepcopy(replay)
    bad["totals"]["original_to_fresh"]["text"] += 1
    with pytest.raises(ValueError):
        repeat.verify(main, bad)
    bad = deepcopy(replay)
    bad["averages"]["unchanged"] += .001
    with pytest.raises(ValueError):
        repeat.verify(main, bad)


@pytest.mark.parametrize("bench,text_differences", [("crg", 400), ("trace", 573)])
def test_diagnostic_switch_requires_both_distinct_engines(bench, text_differences):
    audit = import_module("experiments.mixed-lora-seed11.repeats")
    main = audit.read(audit.REPORT / f"ouro-{bench}.json")
    repeat = audit.read(audit.REPORT / f"repeats/ouro-{bench}.json")
    with pytest.raises(ValueError):
        audit.verify(main, repeat, switch=True, previous=repeat)
    switch = audit.read(audit.REPORT / f"repeats/ouro-{bench}-switch.json")
    audit.verify(main, switch, switch=True, previous=repeat)
    assert switch['totals']['fresh_to_restored']['text'] == 0
    assert switch['totals']['between_fresh_processes']['text'] == text_differences
    switch["scores"]["first_fresh"][main["meta"]["order"][0]]["predictions_sha256"] = "9"*64
    with pytest.raises(ValueError):
        audit.verify(main, switch, switch=True, previous=repeat)

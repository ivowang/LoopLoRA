"""Controls keep the native rank-8 stream, using only the two available Fisher readouts."""

from dataclasses import asdict
from importlib import import_module
import math

import pytest

STUDY = "experiments.inkling-fisher-ablation-seed11"


@pytest.mark.parametrize("bench", ("trace", "crg"))
def test_inkling_controls_change_only_the_ablation_and_location(bench, tmp_path):
    m = import_module(STUDY + ".runner")
    base = m.main_recipe(bench)
    assert (base.train_depth, base.auxiliary_depth_weight, base.rank, base.seed) == (3, 0, 8, 11)
    assert tuple(base.shared_fisher_readouts) == (2, 2, 2, 3, 3, 3)
    assert base.strength == .1 and base.shared_fisher_rank == 24 and base.probe_width == 8
    variants = {"without-fisher": (0., tuple(base.shared_fisher_readouts)),
                "final-fisher": (.1, (3,) * 6), "fisher2": (.1, (2,) * 6)}
    assert set(m.ARMS) == set(variants)
    for arm, (weight, depths) in variants.items():
        actual = m.recipe(tmp_path, bench, arm)
        actual.validate()
        assert asdict(actual) == dict(asdict(base), run_dir=str(tmp_path / bench / arm),
                                      strength=weight, shared_fisher_readouts=depths)
        assert actual.eval_backend == "vllm" and tuple(actual.depths) == (3,)
        assert actual.full_task_grid and actual.eval_cap == 0 and actual.train_cap == (1000 if bench == "trace" else 1600)
        assert actual.epochs == (5 if bench == "trace" else 3)
        assert not actual.stage_limit and actual.initial_stage_checkpoint is None
        dev = m.recipe(tmp_path / "preflight", bench, arm, dev=True)
        dev.validate()
        assert dev.eval_split == "dev" and dev.stage_limit == 2 and dev.eval_cap == dev.calibration_cap == 2
        assert dev.epochs == 1 and dev.train_cap == 32 and dev.strength == weight
        assert tuple(dev.shared_fisher_readouts) == depths
    with pytest.raises(ValueError):
        m.recipe(tmp_path, bench, "ours-rank8")


def test_ablation_protects_zero_controls_and_supervision():
    m = import_module(STUDY + ".runner")
    prior = {"task": "FOMC", "tokens": 1000, "updates": 20, "trainable_parameters": 835584,
             "epochs": [{"target_tokens": 1000}], "padded_tokens": 8000, "calibration": {"tokens": 64}}
    step = {k: v for k, v in prior.items() if k != "calibration"}
    step.update(loss=1., mean_weighted_regularizer=0.)
    cfg = m.recipe(m.ROOT, "trace", "without-fisher")
    m.check_step(step, prior, cfg, 2)
    for changes in (dict(calibration=prior["calibration"]), dict(auxiliary_loss=.2),
                    dict(mean_weighted_regularizer=.1), dict(loss=math.nan),
                    dict(tokens=999), dict(padded_tokens=8001), dict(updates=21)):
        with pytest.raises(ValueError):
            m.check_step(step | changes, prior, cfg, 2)
    cfg = m.recipe(m.ROOT, "trace", "fisher2")
    cal = dict(tokens=64, readout_passes={"2": 6}, tokens_by_depth={"2": 384},
               rank=24, trace_sum=1., captured_trace_sum=.99, seconds=1.)
    m.check_step(step | dict(calibration=cal), prior, cfg, 1)
    step.update(calibration=cal, mean_weighted_regularizer=.01)
    m.check_step(step, prior, cfg, 2)
    for changes in (dict(calibration=cal | {"readout_passes": {"3": 6}}),
                    dict(mean_weighted_regularizer=0.), dict(mean_weighted_regularizer=-1.)):
        with pytest.raises(ValueError):
            m.check_step(step | changes, prior, cfg, 2)


def test_schedule_is_single_gpu_with_no_main_or_stage_sharing(tmp_path):
    m = import_module(STUDY + ".runner")
    for dev in (True, False):
        jobs = m.jobs(tmp_path, dev=dev)
        assert len(jobs) == (12 if dev else 6)
        train = [j for j in jobs if j.name.endswith(" training")]
        assert len(train) == len({j.lease for j in train}) == 6
        assert len(set(j.config for j in train)) == 6
        assert all(j.cards == 1 and "ours-rank8" not in str(j.config) for j in jobs)
        for job in train:
            assert job.config.parent.parent.name in ("trace", "crg")
            assert job.config.parent.name in m.ARMS
            assert len([p for p in job.outputs if p.suffix == ".pt"]) == (
                2 if dev else 8 if job.config.parent.parent.name == "trace" else 10)
            if dev:
                check, = [j for j in jobs if j.config == job.config and j is not job]
                assert set(job.outputs) <= set(check.inputs)


@pytest.mark.parametrize("bench, n, rows", (("trace", 8, 7794), ("crg", 10, 4000)))
def test_generation_grid_and_reuse_receipt(bench, n, rows):
    from pathlib import Path
    import json

    m = import_module(STUDY + ".evaluation")
    jobs = m.blocks(bench, "final-fisher")
    stages = []
    for (first, last), job in jobs.items():
        assert 1 <= first < last <= n and last - first < 4
        assert job.cards == 1 and "frozen-storage.json" in {p.name for p in job.inputs}
        assert {f"stage-{s}.pt" for s in range(first, last + 1)} <= {p.name for p in job.inputs}
        stages.extend(range(first, last + 1))
    assert stages == list(range(1, n + 1))
    folder = Path(m.runner.STORAGE.__file__).parent
    orig = json.loads((folder / "report" / f"inkling-{bench}" / "ours-rank8.json").read_text())
    proof = json.loads(m.proof_file(bench).read_text())
    m.check_reuse(proof, proof["evaluator"], proof["evaluation"], orig["order"], orig["samples"])
    assert sum(t["count"] for t in orig["samples"].values()) == rows
    for bad in ({"exact_parity": False}, {"predictions_compared": rows},
                {"evaluation": {}}, {"evaluator": {}}, {"depth": 4}):
        with pytest.raises(ValueError):
            m.check_reuse(proof | bad, proof["evaluator"], proof["evaluation"], orig["order"], orig["samples"])


def test_formal_evaluation_has_no_duplicate_cells_and_only_owned_inputs():
    m = import_module(STUDY + ".evaluation")
    jobs = [job for bench, arm in m.runner.PRIORITY for job in m.blocks(bench, arm).values()]
    assert len(jobs) == len({job.lease for job in jobs}) == len({job.outputs[0] for job in jobs})
    for job in jobs:
        assert all(p.parent == job.config.parent for p in (*job.inputs, *job.outputs))
        assert job.config.parent.name in m.runner.ARMS and "preflight" not in job.config.parts


@pytest.mark.parametrize("bench", ("trace", "crg"))
def test_portable_generation_audit_roundtrips_matched_reference_and_detects_changes(bench):
    from copy import deepcopy

    m = import_module(STUDY + ".results")
    data = m.evaluation.main_result(bench)
    assert m.verify(bench, m.MAIN, data) == data["run"]["metrics"]
    for field in ("matrix", "metrics", "training", "config", "checkpoints", "rescored_predictions"):
        broken = deepcopy(data)
        run = broken["run"]
        if field == "matrix":
            run[field]["1"][data["order"][-1]]["score"] += .001
        elif field == "metrics":
            run[field]["bwt"] += .001
        elif field == "training":
            run[field]["2"]["updates"] -= 1
        elif field == "config":
            run[field]["auxiliary_depth_weight"] = .2
        elif field == "checkpoints":
            run["artifacts"][field]["1"]["sha256"] = "a" * 64
        else:
            run["artifacts"][field].popitem()
        with pytest.raises(ValueError):
            m.verify(bench, m.MAIN, broken)
    with pytest.raises(ValueError):
        m.verify(bench, "fisher2", data)


def test_first_factor_same_does_not_assume_text_or_scores_equal():
    m = import_module(STUDY + ".results")
    a = [{"id": "x", "prediction": "1", "finish_reason": "stop"},
         {"id": "y", "prediction": "2 ", "finish_reason": "stop"}]
    b = [a[0], dict(a[1], prediction="2")]
    assert m.first_differences(a, b) == {"count": 2, "text": 1, "finish_reason": 0}
    with pytest.raises(ValueError):
        m.first_differences(a, b[::-1])


def test_drift_spec_keeps_depths_independent_of_the_penalty_and_preserves_old_archive():
    import json
    from types import SimpleNamespace

    m = import_module(STUDY + ".drift")
    base = m.results.evaluation.main_result("trace")
    original = dict(model="inkling", bench="trace", order=base["order"],
                    runs={"ours-rank8": {"archive_sha256": m.protocol.digest(base["run"])}})
    before = json.dumps(original, sort_keys=True)
    for arm in m.runner.ARMS:
        meta = m.inputs_for(original, arm, base["run"])
        assert list(meta["runs"]) == [arm]
        assert meta["original_inputs_sha256"] == m.protocol.digest(original)
        study = SimpleNamespace(model="inkling", bench="trace", meta=meta)
        assert m.worker.identity(study, arm)["depths"] == [2, 3]
        assert len(meta["runs"][arm]["checkpoints"]) == 8
    assert json.dumps(original, sort_keys=True) == before
    with pytest.raises(ValueError):
        m.inputs_for(original, "ours-rank8", base["run"])


def test_drift_jobs_are_disjoint_from_the_original_38_trajectories():
    m = import_module(STUDY + ".drift")
    jobs = [m.job(b, a) for b, a in m.runner.PRIORITY]
    assert len({j.lease for j in jobs}) == 6
    assert len(set(p for j in jobs for p in j.outputs)) == sum(len(j.outputs) for j in jobs)
    for job in jobs:
        assert job.cards == 1 and m.protocol.ROOT not in job.log.parents
        assert all(m.runner.ROOT in p.parents for p in job.outputs)
        assert any(p.name == "results.json" for p in job.inputs)
        assert all(p.name != "complete.json" or p.parent.name in m.runner.ARMS for p in job.outputs)


def test_drift_loader_accepts_explicit_verified_record_and_rejects_cross_arm(tmp_path):
    import json

    m = import_module("experiments.refinement-drift-seed11.analysis")
    data = import_module(STUDY + ".evaluation").main_result("trace")
    inputs = dict(model="inkling", bench="trace", order=data["order"], runs={"fisher2": {"archive_sha256": "bad"}})
    meta = dict(inputs=m.digest(inputs), arm="fisher2", bench="trace", model="inkling", depths=[2, 3])
    (tmp_path / "complete.json").write_text(json.dumps(dict(metadata=meta, cells={str(i): i for i in range(28)})))
    with pytest.raises(ValueError, match="Incorrect trajectory completion"):
        m.read_trajectory(tmp_path, inputs, "fisher2", record=data["run"])


def test_group_gap_uses_old_task_correction_and_rejects_forged_score():
    m = import_module(STUDY + ".summary")
    a = {"A": 65., "I": 60., "BWT": 10.}
    b = {"A": 40., "I": 50., "BWT": -20.}
    assert m.gap(a, b, 2) == {"A": 25., "I": 10., "BWT": 30., "retention": 15.}
    with pytest.raises(ValueError):
        m.gap(a, b, 3)


def test_directional_measures_cross_evaluate_identical_first_factors():
    import torch

    m = import_module(STUDY + ".summary")
    runs = {}
    for arm in m.LABELS:
        first = {"a": torch.ones(1, 2), "b": torch.ones(2, 1)}
        second = {"a": torch.tensor([[1., 2.]]), "b": torch.tensor([[1.], [0.]])}
        basis = torch.tensor([[0.], [1.]]) if arm == "fisher2" else torch.tensor([[1.], [0.]])
        runs[arm] = {"proj": {"history": [] if arm == "without-fisher" else [basis, basis],
                              "branches": [first, second]}}
    rows = m.cross_eval("trace", ["x", "y"], runs)
    assert len(rows) == 12
    for row in rows:
        assert row["U"] == pytest.approx(5.)
        assert row["alignment"] == pytest.approx(1.6 if row["reference"] == "fisher2" else .4)
    runs["without-fisher"]["proj"]["branches"][0]["a"][0, 0] = -1
    with pytest.raises(ValueError, match="anchor"):
        m.cross_eval("trace", ["x", "y"], runs)


def test_ablation_coverage_excludes_reused_main_and_eos():
    m = import_module(STUDY + ".summary")
    tasks = {"x": {"count": 4, "positions": 7, "eos": 4},
             "y": {"count": 5, "positions": 12, "eos": 1},
             "z": {"count": 2, "positions": 3, "eos": 0}}
    counts = m.coverage(list(tasks), tasks, 3)
    assert counts == dict(trajectories=3, stages=9, cells=27, predictions=99, pairs=9,
                          responses=39, positions=78, eos=27)


def test_generation_evidence_checks_stage_scope_proof_and_metadata():
    from copy import deepcopy
    from pathlib import Path

    m = import_module(STUDY + ".evidence")
    e = import_module(STUDY + ".evaluation")
    receipt = {"gpu": 1}
    prefix = "trace/fisher2/"
    files = {prefix + f"evaluation-{i}-depth-3.json": str(i) * 64 for i in range(1, 9)}
    files[prefix + "config.json"] = "a" * 64
    blocks = [dict(gpu=1, depth=3, first=i, last=j, journals={str(k): str(k) * 64 for k in range(i, j + 1)},
                   reuse_proof_sha256=m.dataset_hash(e.proof_file("trace")),
                   training_receipt_sha256=m.compare.json_digest(receipt),
                   config_sha256="a" * 64, evaluation_sha256=m.dataset_hash(Path(e.__file__)))
              for i, j in e.RANGES["trace"]]
    m.check_blocks("trace", "fisher2", files, receipt, blocks)
    for field, bad in (("depth", 2), ("gpu", 4), ("last", 2), ("journals", {}), ("evaluation_sha256", "0" * 64),
                       ("training_receipt_sha256", "1" * 64), ("config_sha256", "2" * 64)):
        modified = deepcopy(blocks)
        modified[0][field] = bad
        with pytest.raises(ValueError):
            m.check_blocks("trace", "fisher2", files, receipt, modified)
    with pytest.raises(ValueError):
        m.check_blocks("trace", "fisher2", files, receipt, [])


def test_generation_evidence_checks_first_task_comparison_counts():
    m = import_module(STUDY + ".evidence")
    samples = {"test": {"count": 5}}
    changes = {"count": 5, "text": 1, "finish_reason": 0}
    m.check_differences(samples, {"test": changes})
    for bad in ({"count": 3}, {"text": 6}, {"finish_reason": -1}, {"finish_reason": False}):
        with pytest.raises(ValueError):
            m.check_differences(samples, {"test": changes | bad})
    with pytest.raises(ValueError):
        m.check_differences(samples, {})


def test_diagnostic_runtime_and_replay_cannot_switch_proof_or_records():
    from types import SimpleNamespace

    m = import_module(STUDY + ".drift")
    fake = {"t": {"token_ids": [[1]] * 5}}
    study = SimpleNamespace(model="inkling", meta={"order": ["t", "z"]}, candidates=fake,
                            targets={"t": {"answers": [[2], [2, 2], [3], [4], [5]]}})
    meta = {"code": m.worker.code_signature(), "padded_tokens": 6144, "chunk": 64}
    runtime = {"weights": {"state_sha256": m.runner.PACK.storage.STATE_SHA256, "checked": 693, "expanded": 40},
               "preflight_sha256": "0" * 64}
    with pytest.raises(ValueError):
        m.check_runtime(meta, runtime)
    replay = {"task": "t", "depths": [2, 3], "zero_based_rows": [1, 2, 4], "reference_positions": 4,
              "positions_per_checkpoint": 6, "batch": 5}
    m.check_selection(study, replay)
    for bad in ({"task": "z"}, {"depths": [2]}, {"zero_based_rows": [0, 1, 2]}, {"reference_positions": 3}):
        with pytest.raises(ValueError):
            m.check_selection(study, replay | bad)


def test_new_machine_can_separate_receipts_without_replacing_the_sealed_archive(tmp_path, monkeypatch):
    m = import_module(STUDY + ".evidence")
    monkeypatch.delenv("LOOPLORA_INKLING_ABLATION_BUNDLE", raising=False)
    assert m.bundle() == m.runner.HERE
    monkeypatch.setenv("LOOPLORA_INKLING_ABLATION_BUNDLE", str(tmp_path))
    assert m.bundle() == tmp_path


def test_tracking_identity_and_progress_are_checked_at_finish(tmp_path):
    from types import SimpleNamespace
    m = import_module(STUDY + ".tracking")
    key = m.sha256(str(tmp_path).encode()).hexdigest()[:20]
    rid = f"looplora_{key}"
    receipt = dict(project="loora", mode="online", id=rid, url=f"https://swanlab.cn/@test/loora/runs/{rid}")
    assert m.remote_id(receipt, tmp_path) == f"test/loora/{rid}"
    with pytest.raises(ValueError):
        m.remote_id(receipt, tmp_path / "another-trajectory")
    point = m.online.Point("progress", 12, {"progress/finalized": 1})
    values = [{"key": "progress/finalized", "metrics": [{"index": 4, "data": 0}, {"index": 12, "data": 1}]}]
    run = SimpleNamespace(metrics=lambda *args, **kw: {"list": values})
    assert m.check_progress(run, point) == 1
    values[0]["metrics"][-1]["data"] = 0
    with pytest.raises(ValueError):
        m.check_progress(run, point)


def test_tracking_matches_all_six_log_directories():
    m = import_module(STUDY + ".tracking")
    receipts = m.load(m.HERE / "swanlab-runs.json")
    assert set(receipts) == {f"{b}/{a}" for b, a in import_module(STUDY + ".runner").PRIORITY}
    for name, receipt in receipts.items():
        assert receipt["url"] in (m.HERE / "README.md").read_text()
        assert m.remote_id(receipt, m.ROOT / name).endswith("/" + receipt["id"])


@pytest.mark.parametrize("bench, final", (("trace", "65.58"), ("crg", "47.850")))
def test_generated_matrix_uses_full_grid_from_audited_records(bench, final):
    m = import_module(STUDY + ".report")
    data = m.results.read(bench, m.MAIN)
    text = m.trajectory(bench, m.MAIN, data)
    assert f"| Multi-depth Fisher（2,3） | {final} |" in text
    matrix = text.split("## 逐阶段矩阵\n", 1)[1].split("## ", 1)[0].strip().splitlines()
    order = data["order"]
    assert len(matrix) == len(order) + 3
    for i, row in enumerate(matrix[2:]):
        source = data["run"]["matrix"][str(i)] if i else data["frozen_scores"]
        assert row.split(" | ")[1:-1] + [row.split(" | ")[-1].removesuffix(" |")] == [
            m.percent(source[t]["score"]) for t in order]


def test_staged_reports_change_only_named_blocks():
    m = import_module(STUDY + ".report")
    source = "# title\n\n<!-- inkling start -->\nold\n<!-- inkling end -->\n\n## after\n"
    assert m.replace(source, "inkling", "new\n") == source.replace("old", "\nnew\n")
    for broken in ("", source * 2, source.replace(" start", " missing")):
        with pytest.raises(ValueError):
            m.replace(broken, "inkling", "new")


def test_post_training_pipeline_respects_resource_locks_and_independent_dependencies():
    m = import_module(STUDY + ".pipeline")
    jobs = m.plan()
    assert len(jobs) == 15 + 6 + 6 and len({j.lease for j in jobs}) == len(jobs)
    for b, a in m.runner.PRIORITY:
        cfg = m.runner.ROOT / b / a / "config.json"
        related = [j for j in jobs if j.config == cfg]
        assert all("--arm" in j.command and j.cards in (0, 1) for j in related)
        audit, = [j for j in related if j.cards == 0]
        drift, = [j for j in related if j.name.endswith("refinement drift")]
        assert set(audit.outputs) <= set(drift.inputs)
        blocks = set(m.evaluation.blocks(b, a).values())
        assert {j for j in related if j != audit and j != drift} == blocks
        assert set(audit.inputs) == {file for block in blocks for file in block.outputs}
        assert all(j.cards == 1 for j in blocks)
        assert drift.cards == 1
        assert all("training" not in j.name for j in related)


def test_local_logs_preserve_metric_steps_and_exclude_payloads(tmp_path):
    import json
    m = import_module(STUDY + ".tracking")
    points = [m.online.Point("train", step, {"train/loss": 1 / step}) for step in (4, 9)]
    out = tmp_path / "logs" / "trace" / "fisher2.jsonl"
    m.archive_points(out, points)
    expected = [dict(stream="train", step=x.step, values=x.values) for x in points]
    assert [json.loads(line) for line in out.read_text().splitlines()] == expected
    with pytest.raises(ValueError):
        m.archive_points(out, [m.online.Point("train", 10, {"train/prompt": "example text"})])
    assert [json.loads(line) for line in out.read_text().splitlines()] == expected


def test_retest_collapses_all_task_factors_without_using_sketches():
    import torch
    m = import_module(STUDY + ".retest")
    rng = torch.Generator().manual_seed(11)
    branches = [{"a": torch.randn(8, 5, generator=rng), "b": torch.randn(7, 8, generator=rng)} for _ in range(8)]
    flat = m.collapse({"all": {"branches": branches, "history": ["unused"]}}, 8)
    pair, = flat["all"]["branches"]
    assert pair["a"].shape == (64, 5) and pair["b"].shape == (7, 64)
    torch.testing.assert_close(pair["b"] @ pair["a"], sum(b["b"] @ b["a"] for b in branches))
    with pytest.raises(ValueError):
        m.collapse({"all": {"branches": branches}}, 10)


def test_retest_jobs_use_reverse_method_order_but_the_same_test_order():
    m = import_module(STUDY + ".retest")
    assert m.PASSES == {"a": ("ours-rank8", "without-fisher", "final-fisher", "fisher2"),
                        "b": ("fisher2", "final-fisher", "without-fisher", "ours-rank8")}
    jobs = [m.job(bench, p) for bench in ("trace", "crg") for p in m.PASSES]
    assert len({j.lease for j in jobs}) == 4 and len({j.outputs for j in jobs}) == 4
    assert all(j.cards == 1 and len(j.inputs) == 3 for j in jobs)


def test_retest_seals_engine_weights_and_checkpoint_ids():
    m = import_module(STUDY + ".retest")
    checks = {key: {"before": str(i) * 64, "after": str(i) * 64, "checkpoint": str(i + 4) * 64}
              for i, key in enumerate(m.PASSES["a"])}
    inputs = {key: value["checkpoint"] for key, value in checks.items()}
    second = {key: v.copy() for key, v in checks.items()}
    m.check_deployment(inputs, {"a": checks, "b": second})
    second["fisher2"]["before"] = "e" * 64
    with pytest.raises(ValueError):
        m.check_deployment(inputs, {"a": checks, "b": second})
    second["fisher2"]["after"] = "e" * 64
    with pytest.raises(ValueError):
        m.check_deployment(inputs, {"a": checks, "b": second})
    with pytest.raises(ValueError):
        m.check_deployment(inputs, {"a": checks})


def test_retest_swanlab_reports_each_fixed_checkpoint_separately():
    track = import_module(STUDY + ".tracking")
    arms = ("ours-rank8", "without-fisher", "final-fisher", "fisher2")
    evidence = {"bench": "trace", "arms": {
        arm: {"averages": {"official": .655, "a": .653, "b": .658},
              "totals": {name: {"text": 10} for name in ["official_a", "official_b", "a_b"]}} for arm in arms}}
    summary = {"bench": "trace", "arms": {arm: {"scores": {"A": 65.5}} for arm in arms}}
    points = track.terminal_metrics(evidence, summary)
    assert len(points) == 24
    assert points["terminal_score_b/ours-rank8"] == pytest.approx(65.8)
    assert points["terminal_text_a_b/fisher2"] == 10
    evidence["arms"]["ours-rank8"]["averages"]["official"] = .66
    with pytest.raises(ValueError):
        track.terminal_metrics(evidence, summary)


def test_retest_binds_arm_to_score_journal_and_compares_per_item_scores(tmp_path):
    m = import_module(STUDY + ".retest")
    path = tmp_path / "fisher2.json"
    path.write_text('{"3":{"task":"v1"}}')
    state = {"journal": m.run.dataset_hash(path)}
    assert m.journal_scores(tmp_path, "fisher2", state) == {"task": "v1"}
    path.write_text('{"3":{"task":"v2"}}')
    with pytest.raises(ValueError):
        m.journal_scores(tmp_path, "fisher2", state)
    examples = [{"id": str(i), "target": "A"} for i in range(4)]
    def rows(answers):
        return [dict(id=str(i), prediction=x, finish_reason="stop") for i, x in enumerate(answers)]
    delta = m.differences("FOMC", examples, rows("AABB"), rows("ABAC"))
    assert delta == dict(count=4, text=3, finish=0, score_up=1, score_down=1, score_same=2)


def test_terminal_report_checks_each_task_and_its_direction():
    import copy
    m = import_module(STUDY + ".report")
    run = {"order": ["x"], "run": {"matrix": {"1": {"x": {"count": 2, "score": .5, "ids_sha256": "ab"}}}}}
    original = run["run"]["matrix"]["1"]
    data = dict(averages={"official": .5, "a": .5, "b": .5}, scores={k: original for k in ("official", "a", "b")})
    row = dict(count=2, text=1, finish=0, score_up=0, score_down=0, score_same=2)
    data["totals"] = {k: row for k in ("official_a", "official_b", "a_b")}
    data["changes"] = {k: {"x": row} for k in data["totals"]}
    m.check_retest_row(run, data)
    for group, name, key, value in (("totals", "a_b", "score_up", 1), ("scores", "b", "x", {}),
                                    ("changes", "official_a", "x", row | {"text": 2})):
        altered = copy.deepcopy(data)
        altered[group][name] = {**altered[group][name], key: value}
        with pytest.raises(ValueError):
            m.check_retest_row(run, altered)


def test_whitespace_control_reports_both_metrics_and_keeps_first_score():
    m = import_module(STUDY + ".report")
    data = {key: {"strict": {"average": .52, "bwt": -.1}, "trimmed": {"average": .72, "bwt": .01}}
            for key in m.LABELS}
    table = m.whitespace_table(data)
    assert table.count(" | 52.00 | 72.00 | -10.00 | +1.00 |") == 4
    assert data["without-fisher"]["strict"]["average"] == .52


def test_inkling_plots_bind_each_task_pair_to_the_matching_summary():
    m = import_module(STUDY + ".figures")
    rows = [dict(model="inkling", bench="trace", subset="all", task="X", i="1", k="2", arm=a, R=r)
            for a, r in zip(m.ARMS, (.005, .001, .18, .002), strict=True)]
    group = {"order": ["X", "Y"], "model": "inkling", "bench": "trace",
             "arms": {r["arm"]: {"profile": {"all": {"terminal": {"R": r["R"]}}}} for r in rows}}
    deltas = m.check_pairs(group, rows)
    assert deltas.shape == (1, 3)
    assert deltas[0].tolist() == pytest.approx([-3., 1., -178.])
    for broken in (rows[1:], rows + rows[:1], rows[:-1] + [rows[-1] | {"R": .04}],
                   rows[:-1] + [rows[-1] | {"task": "Y"}]):
        with pytest.raises(ValueError):
            m.check_pairs(group, broken)


def test_first_stage_replay_preserves_official_metrics_and_matches_all_controls():
    m = import_module(STUDY + ".first_stage")
    data = {a: m.results.read("trace", a)["run"] for a in m.results.LABELS}
    rows = {a: r["matrix"]["1"] for a, r in data.items()}
    report = m.comparisons(data, rows["fisher2"])
    assert set(report["different"][m.results.MAIN]) == {"MeetingBank", "20Minuten", "Py150"}
    assert all(not report["different"][a] for a in m.runner.ARMS)
    assert report["metrics_changed"] == []
    altered = dict(rows["fisher2"])
    altered["C-STANCE"] = dict(altered["C-STANCE"], score=0., predictions_sha256="d" * 64)
    assert "immediate" in m.comparisons(data, altered)["metrics_changed"]
    with pytest.raises(ValueError):
        m.comparisons(data, {"C-STANCE": altered["C-STANCE"]})


def test_trace_first_replay_logs_counts_only():
    track = import_module(STUDY + ".tracking")
    data = {"comparison": {"metrics_changed": []}, "changes": {
        "X": dict(count=7, text=4, finish=2), "Y": dict(count=3, text=0, finish=0)}}
    expected = {"first_stage/count": 10, "first_stage/text": 4, "first_stage/finish": 2, "first_stage/metrics_changed": 0}
    assert track.first_metrics(data) == expected


def test_published_inkling_scores_and_drift_are_reproducible_from_committed_rows():
    import csv
    import json
    from statistics import mean
    m = import_module(STUDY + ".report")
    source = m.runner.HERE / "report"
    main = json.loads((source.parents[1] / "refinement-drift-seed11/report/summary.json").read_bytes())
    archived = json.loads((source / "summary.json").read_bytes())
    assert archived["bootstrap_draws"] == 2000
    assert archived["new_runs"] == dict(trajectories=6, stages=54, cells=492, predictions=307056, pairs=219,
                                        responses=158769, positions=2325936, eos=140253)
    with (source / "cells.csv").open() as f:
        cells = list(csv.DictReader(f))
    assert len(cells) == 4 * 4 * (28 + 45)
    for bench, g in archived["groups"].items():
        n = len(g["order"])
        assert g["arms"][m.MAIN] == main["groups"][f"inkling-{bench}"]["arms"][m.MAIN]
        for arm in m.ARMS:
            data = m.results.read(bench, arm)
            scores = data["run"]["metrics"]
            measured = g["arms"][arm]
            for field, metric in (("A", "average"), ("I", "immediate"), ("BWT", "bwt"), ("G", "acquisition")):
                assert measured["scores"][field] == pytest.approx(100 * scores[metric])
            q = [r for r in cells if r["bench"] == bench and r["arm"] == arm and r["subset"] == "all"]
            assert {(int(r["i"]), int(r["k"])) for r in q} == {(i, k) for k in range(2, n + 1) for i in range(1, k)}
            for r in q:
                assert r["task"] == g["order"][int(r["i"]) - 1]
                assert float(r["J"]) == pytest.approx(float(r["R"]) + float(r["M"]), abs=1e-12)
                assert float(r["J"]) == pytest.approx((float(r["L2"]) + float(r["L3"])) / 2, abs=1e-12)
            for metric in ("J", "M", "R", "L3"):
                terminal = mean(float(r[metric]) for r in q if int(r["k"]) == n)
                assert terminal == pytest.approx(m.terminal(g, arm)[metric], abs=1e-12)
                if arm != m.MAIN:
                    estimate = g["paired"]["all"][arm][metric]
                    assert estimate["delta"] == pytest.approx(m.terminal(g, m.MAIN)[metric] - terminal, abs=1e-12)
            if arm != m.MAIN:
                assert sum(x["text"] for x in data["first_differences"].values()) == (735 if bench == "trace" else 0)
        for a, delta in g["differences"].items():
            assert delta["A"] == pytest.approx(delta["I"] + delta["BWT"] * (n-1)/n)
    m.render(True, True)


def test_inkling_repeats_and_tracking_are_bound_to_original_results():
    import json
    m = import_module(STUDY + ".tracking")
    report = import_module(STUDY + ".report")
    root = m.HERE
    track = m.load(root / "logs/swanlab-verified.json")
    assert set(track) == set(m.load(root / "swanlab-runs.json")) | {"drift/trace", "drift/crg"}
    assert sum(x["points"] for x in track.values()) == 19110
    assert sum(x.get("final_progress", 0) for x in track.values()) == 42
    for key, state in track.items():
        assert state["state"] == "FINISHED" and state["project"] == "loora" and state["mode"] == "online"
        assert state["url"] in (root / "README.md").read_text()
        if key.startswith("drift/"):
            points = m.drift_points(key.split("/")[1])
            assert sum(len(p.values) for p in points) == state["points"]
        else:
            points = [json.loads(x) for x in (root / f"logs/{key}.jsonl").read_text().splitlines()]
            assert points[-1]["values"]["progress/finalized"] == 1
            assert sum(len(p["values"]) for p in points[:-1]) == state["points"]
    replies = 0
    for bench in report.TITLES:
        repeated = m.load(root / f"report/retest/{bench}.json")
        for arm, item in repeated["arms"].items():
            for label in ("a", "b"):
                for task, row in item["scores"][label].items():
                    assert row["predictions_sha256"] == item["scores"]["official"][task]["predictions_sha256"]
                    replies += row["count"]
    assert replies == 94352
    first = m.load(root / "report/retest/trace-first-stage.json")
    assert first["comparison"] == {"metrics_changed": [], "different": {
        "ours-rank8": ["MeetingBank", "Py150", "20Minuten"], "fisher2": [], "final-fisher": [], "without-fisher": []}}
    assert m.first_metrics(first) == {"first_stage/count": 7794, "first_stage/text": 735,
                                      "first_stage/finish": 50, "first_stage/metrics_changed": 0}

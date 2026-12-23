from io import StringIO
import json

import pytest

from experiments import swanlab_tracking as tracker


TASKS = ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten")


def test_swanlab_guide_links_training_interventions_and_long_training_in_report_order():
    import csv
    from hashlib import sha256
    from importlib import import_module
    from pathlib import Path
    import re

    from experiments.long_training_retention import tracking as retention

    root = Path(tracker.__file__).resolve().parents[1]
    current = tracker.read_json(root / "experiments/trace-native-ce-seed11/swanlab-runs.json")
    summary = tracker.read_json(root / "experiments/trace-crg-shared-fisher-seed11/report/summary.json")
    crg = summary["benchmarks"]["crg"]
    expected = {k: v["id"] for k, v in current.items()}
    for arm, run in (crg["methods"] | crg["ablations"]).items():
        config = run["config"]
        directory = config.get("training", config)["run_dir"]
        expected[f"ouro/crg/{arm}"] = "looplora_" + sha256(directory.encode()).hexdigest()[:20]
    assert len(set(expected.values())) == 38
    controls = tracker.read_json(root / "experiments/inkling-fisher-ablation-seed11/swanlab-runs.json")
    expected.update({f"inkling/{k}": v["id"] for k, v in controls.items()})
    assert len(set(expected.values())) == 44
    arms = ("lora", "o-lora", "sd-lora", "inflora", "hide-prompt", "coda-prompt", "final-fisher",
            "ours-rank8", "ours-rank32", "without-fisher", "fisher24", "fisher2")
    order = [f"{study}/{arm}" for arm in arms for study in ("ouro/trace", "ouro/crg", "inkling/trace", "inkling/crg")
             if f"{study}/{arm}" in expected]
    guide = (root / "docs/guides/swanlab.md").read_text()
    ids = [expected[k] for k in order]
    study = root / "experiments/fisher-paths-seed11"
    verified = tracker.read_json(study / "logs/swanlab-verified.json")
    training = tracker.read_json(study / "swanlab-runs.json")
    panels = ("ouro/trace", "ouro/crg", "inkling/trace", "inkling/crg")
    paths = [f"{panel}/{arm}" for arm in ("final-local", "multi-local", "prediction-only") for panel in panels]
    assert set(paths) == set(training)
    paths += [f"drift/{panel.replace('/', '-')}" for panel in panels]
    assert set(paths) == set(verified)
    for name in paths:
        record = verified[name]
        assert record["project"] == "loora" and record["state"] == "FINISHED"
        if name in training:
            assert record["id"] == training[name]["id"]
        log = study / "logs" / f"{name}.jsonl"
        assert log.stat().st_size > 0 and f"]({record['url']})" in guide
        assert f"](../../{log.relative_to(root).as_posix()})" in guide
        ids.append(record["id"])
    assert len(set(ids)) == 60
    frozen = tracker.read_json(root / "experiments/loop-interventions-seed11/swanlab-runs.json")
    assert set(frozen) == {name.replace("/", "-") for name in panels}
    for panel in panels:
        model, bench = panel.split("/")
        run = frozen[f"{model}-{bench}"]
        folder = f"/data0/ziyi/looplora/loop-interventions-seed11/{model}/{bench}-interventions"
        assert run["id"] == "looplora_" + sha256(folder.encode()).hexdigest()[:20]
        assert run["state"] == "FINISHED" and run["project"] == "loora" and run["mode"] == "online"
        assert run["metrics"] == (331 if model == "ouro" else 315)
        assert run["points"] == run["metrics"] * (7 if bench == "trace" else 9)
        assert re.fullmatch("[0-9a-f]{64}", run["digest"])
        assert f"]({run['url']})" in guide
        ids.append(run["id"])
    assert len(set(ids)) == 64
    digest = import_module("experiments.loop-interventions-seed11.tracking").digest
    runs = tracker.read_json(retention.REPORT / "swanlab.json")
    assert len(runs) == 9
    for tag in ("ouro-trace", "inkling-trace", "ouro-crg", "inkling-crg"):
        methods = ["fisher", "inflora"] + (["inflora-archive-5090"] if tag == "ouro-crg" else [])
        for method in methods:
            run = runs[f"{method}/{tag}"]
            folder = "multi-depth-fisher" if method == "fisher" else method
            path = retention.ROOT / "tracking" / tag / folder
            if method == "inflora-archive-5090":
                data = retention.archive_records(retention.REPORT / "inflora-ouro-crg")
            else:
                data = retention.records(retention.REPORT, method, tag)
            assert run["id"] == "looplora_" + sha256(str(path).encode()).hexdigest()[:20]
            assert run["state"] == "FINISHED" and run["project"] == "loora" and run["mode"] == "online"
            assert run["digest"] == digest(data)
            assert run["metrics"] == len({k for point in data for k in point.values})
            assert run["points"] == sum(len(point.values) for point in data)
            assert f"[{run['points']} 点]({run['url']})" in guide
            ids.append(run["id"])
    assert len(set(ids)) == 73
    assert sum(r["metrics"] for r in runs.values()) == 663
    assert sum(r["points"] for r in runs.values()) == 3106
    memory = root / "experiments/working_memory/report"
    with (memory / "swanlab.csv").open(newline="") as stream:
        receipts = list(csv.DictReader(stream))
    assert len(receipts) == 12 and sum(int(r["metrics"]) for r in receipts) == 472
    assert sum(int(r["scalar_points"]) for r in receipts) == 41628
    by_case = {(r["model"], r["benchmark"], r["arm"]): r for r in receipts}
    memory_ids = []
    for arm in ("wm", "wm-lora", "wm-inflora"):
        for panel in panels:
            model, bench = panel.split("/")
            receipt = by_case[model, bench, arm]
            folder = memory / f"{model}-{bench}"
            config = tracker.read_json(folder / f"{arm}.json")["config"]["native_recipe"]
            identifier = "looplora_" + sha256(config["run_dir"].encode()).hexdigest()[:20]
            assert receipt["state"] == "FINISHED" and receipt["url"].endswith(f"/loora/runs/{identifier}")
            assert f"]({receipt['url']})" in guide
            log = folder / f"{arm}-training.csv"
            assert log.stat().st_size > 0 and f"](../../{log.relative_to(root).as_posix()})" in guide
            memory_ids.append(identifier)
    ids = memory_ids + ids
    assert len(set(ids)) == 85
    assert re.findall(r"/loora/runs/(looplora_[0-9a-f]{20})\)", guide) == ids


def test_training_points_keep_optimizer_axis_and_retry_history():
    events = [
        {"event": "training", "stage": 1, "update": 10, "loss": 2.0, "task": "C-STANCE"},
        {"event": "training", "stage": 1, "update": 10, "loss": 2.0, "epoch_end": True},
        {"event": "training", "stage": 2, "update": 1, "loss": 1.4, "regularizer": 0.01},
        {"event": "training", "stage": 2, "update": 1, "loss": 1.5, "regularizer": 0.02},
    ]
    log = StringIO("ordinary worker output\n" + "\n".join(map(json.dumps, events)) + "\n" + json.dumps(events[0]))
    points = list(tracker.training_points(log, {"1": {"updates": 15}}))
    assert [point.step for point in points] == [2, 4, 5]
    assert [point.values["train/optimizer_update"] for point in points] == [10, 16, 16]
    assert points[-1].values["train/regularizer"] == 0.02
    assert "train/task" not in points[0].values


def test_evaluation_points_wait_for_complete_stage_prefix(tmp_path):
    points = {task: {"score": 0.5, "count": 2, "ids_sha256": "a" * 64} for task in TASKS}

    def shard(stage, depth, scores):
        (tmp_path / f"evaluation-{stage}-depth-{depth}.json").write_text(
            json.dumps({"_meta": {"stage": stage, "depth": depth}, str(depth): scores})
        )

    shard(2, 8, points)
    shard(1, 8, {TASKS[0]: points[TASKS[0]]})
    shard(1, 4, points)
    ready, complete = tracker.evaluation_points(tmp_path, TASKS, (4, 8))
    assert complete == 2 and not ready
    frozen = {"4": points, "8": points}
    ready, complete = tracker.evaluation_points(tmp_path, TASKS, (4, 8), frozen)
    assert [(point.stream, point.step) for point in ready] == [("depth_4", 0), ("depth_4", 1), ("depth_8", 0)]

    shard(1, 8, points)
    ready, complete = tracker.evaluation_points(tmp_path, TASKS, (4, 8), frozen)
    assert complete == 3
    depth_eight = [point for point in ready if point.stream == "depth_8"]
    assert [point.step for point in depth_eight] == [0, 1, 2]
    assert depth_eight[0].values["eval/depth_8/trace_macro"] == 50.0
    assert depth_eight[0].values["eval/depth_8/pass_at_1_correct"] == 5


def test_stage_points_record_committed_fisher_diagnostics():
    step = {"loss": 1.4, "calibration": {"trace_sum": 8.0, "captured_trace_sum": 6.0,
                                       "tokens_by_depth": {"2": 16, "3": 16, "4": 16}},
            "private_path": "/private/trace"}
    [point] = tracker.stage_points({"1": step})
    assert point.step == 1
    assert point.values["stage/loss"] == 1.4
    assert point.values["fisher/captured_trace_fraction"] == 0.75
    assert point.values["fisher/calibration_tokens_depth_4"] == 16
    assert "stage/private_path" not in point.values


def test_evaluation_points_reject_different_samples_from_frozen_reference(tmp_path):
    frozen = {task: {"score": 0.5, "count": 2, "ids_sha256": "a" * 64} for task in TASKS}
    wrong = frozen | {"ScienceQA": frozen["ScienceQA"] | {"ids_sha256": "b" * 64}}
    (tmp_path / "evaluation-1-depth-8.json").write_text(
        json.dumps({"_meta": {"stage": 1, "depth": 8}, "8": wrong})
    )
    with pytest.raises(ValueError, match="sample"):
        tracker.evaluation_points(tmp_path, TASKS, (8,), {"8": frozen})

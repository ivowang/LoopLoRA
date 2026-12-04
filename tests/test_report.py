import hashlib
import json

import pytest

from looplora.metrics import summarize_run


def _manifest(path, suite="trace"):
    path.write_text(json.dumps({
        "suite": suite,
        "profile": "benchmark",
        "orders": {"order1": ["first", "second"], "order2": ["second", "first"]},
        "tasks": {task: {"splits": {"test": {"count": 5}}} for task in ("first", "second")},
    }))
    return path


def _result(root, manifest, method, seed, final, *, name=None, **settings):
    path = root / (name or f"{method}-{seed}")
    path.mkdir()
    config = {
        "run_dir": str(path), "manifest": str(manifest), "order": "order1", "model": "ouro",
        "train_depth": 4, "depths": [2, 4], "primary_depths": [4], "seed": seed, "method": method,
        "eval_seed": 3417, "eval_split": "test", "eval_cap": 0, "panel_cap": 2, "eval_batch": 16,
        "max_length": 2048, "max_new_tokens": 0, "dtype": "bfloat16", "train_cap": 0,
        "calibration_cap": 0, "epochs": 1, "effective_batch": 16,
    } | settings
    order = json.loads(manifest.read_text())["orders"][config["order"]]
    eval_keys = ("model", "eval_seed", "eval_split", "eval_cap", "panel_cap", "eval_batch", "max_length",
                 "max_new_tokens", "primary_depths", "depths", "dtype")
    signature = {name: config[name] for name in eval_keys} | {
        "model_revision": ["model-source", "model-revision"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    stage_values = {0: 0.25, 1: 0.60, 2: final} if method != "frozen" else {0: 0.25}
    def point(task, depth, score):
        panel = {"score": score, "count": 2, "ids_sha256": f"{task}-panel"}
        if depth not in config["primary_depths"]:
            return panel | {"seconds": float(seed)}
        return {"score": score, "count": 5, "ids_sha256": f"{task}-full", "seconds": float(seed), "panel": panel}

    scores = {
        str(stage): {
            str(depth): {task: point(task, depth, score) for task in order}
            for depth in config["depths"]
        }
        for stage, score in stage_values.items()
    }
    result = {"meta": {"config": config, "evaluation": signature, "order": order}, "scores": scores, "steps": {}}
    if method != "frozen":
        result["summary"] = summarize_run(scores, order, config["depths"], config["train_depth"])
    destination = path / "results.json"
    destination.write_text(json.dumps(result))
    return destination


def test_report_pairs_only_matching_seeds_and_reports_missing_pairs(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    _result(tmp_path, manifest, "looplora_spectral", 11, 0.53)
    _result(tmp_path, manifest, "looplora_spectral", 22, 0.75)
    _result(tmp_path, manifest, "sd_lora", 11, 0.43)
    _result(tmp_path, manifest, "sd_lora", 22, 0.55)
    _result(tmp_path, manifest, "sd_lora", 33, 0.50)
    _result(tmp_path, manifest, "frozen", 77, None)
    missing = tmp_path / "looplora-44"
    missing.mkdir()

    report = build_report(
        [str(tmp_path / "*" / "results.json"), missing], scope="main", expected_seeds=(11, 22, 33, 44)
    )
    assert report["incomplete"] == [str(missing / "results.json")]
    groups = report["groups"]
    assert [(group["depth"], group["evaluation_set"]) for group in groups] == [(2, "panel"), (4, "primary")]
    primary = groups[1]
    assert primary["frozen_average"] == 0.25
    assert primary["methods"]["looplora_spectral"]["mean"]["average"] == pytest.approx(0.64)
    assert list(primary["methods"]["sd_lora"]["by_seed"]) == ["11", "22", "33"]
    comparison = primary["comparisons"][0]
    assert comparison["paired_seeds"] == [11, 22]
    assert comparison["missing_by_method"] == {"looplora_spectral": [33, 44], "sd_lora": [44]}
    assert comparison["delta"]["average"]["mean"] == pytest.approx(0.15)
    assert comparison["delta"]["average"]["interval_95"] == pytest.approx([-0.48531, 0.78531], abs=1e-4)


def test_single_pair_has_a_difference_without_an_interval(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    paths = [_result(tmp_path, manifest, "looplora_spectral", 11, 0.75), _result(tmp_path, manifest, "sd_lora", 11, 0.40)]
    comparison = build_report(paths, scope="main")["groups"][0]["comparisons"][0]
    assert comparison["paired_seeds"] == [11]
    assert comparison["delta"]["average"]["mean"] == pytest.approx(0.35)
    assert comparison["delta"]["average"]["interval_95"] is None


@pytest.mark.parametrize("setting, value", [("eval_batch", 8), ("max_new_tokens", 16), ("epochs", 3)])
def test_report_rejects_mixed_protocols_within_comparable_runs(tmp_path, setting, value):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    paths = [
        _result(tmp_path, manifest, "looplora_spectral", 11, 0.60),
        _result(tmp_path, manifest, "sd_lora", 11, 0.40, **{setting: value}),
    ]
    with pytest.raises(ValueError, match="protocol"):
        build_report(paths, scope="main")


def test_report_rejects_changed_frozen_evaluation_even_with_same_signature(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    paths = [_result(tmp_path, manifest, "looplora_spectral", 11, 0.60), _result(tmp_path, manifest, "sd_lora", 11, 0.40)]
    second = json.loads(paths[1].read_text())
    second["scores"]["0"]["4"]["first"]["score"] = 0.30
    paths[1].write_text(json.dumps(second))
    with pytest.raises(ValueError, match="[Ff]rozen"):
        build_report(paths, scope="main")


def test_report_never_labels_capped_evaluation_as_main(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    result = _result(tmp_path, manifest, "looplora_spectral", 11, 0.60, eval_cap=12)
    with pytest.raises(ValueError, match="uncapped test"):
        build_report([result], scope="main")
    assert build_report([result], scope="smoke")["scope"] == "smoke"


def test_cli_writes_markdown_and_json_without_combining_order_groups(tmp_path):
    from looplora.report import main

    manifest = _manifest(tmp_path / "manifest.json", suite="trace")
    first = _result(tmp_path, manifest, "looplora_spectral", 11, 0.60, eval_split="dev")
    second = _result(tmp_path, manifest, "sd_lora", 11, 0.40, eval_split="dev", order="order2")
    markdown = tmp_path / "report.md"
    machine = tmp_path / "report.json"
    assert main([
        "--scope", "dev", "--title", "Development results", "--output", str(markdown),
        "--json-output", str(machine), "--compare", "looplora_spectral:sd_lora", str(first.parent), str(second),
    ]) == 0
    text = markdown.read_text()
    assert text.startswith("# Development results\n")
    assert "TRACE development" in text and "Missing" in text and "95%" in text
    rows = json.loads(machine.read_text())["groups"]
    assert {(row["order"], tuple(row["task_order"])) for row in rows} == {
        ("order1", ("first", "second")), ("order2", ("second", "first")),
    }
    assert all(row["comparisons"][0]["paired_seeds"] == [] for row in rows)


def test_different_files_for_same_arm_and_seed_are_ambiguous(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    paths = [_result(tmp_path, manifest, "looplora_spectral", 11, 0.60),
             _result(tmp_path, manifest, "looplora_spectral", 11, 0.55, name="alternate")]
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        build_report(paths, scope="main")


def test_report_checks_frozen_panel_values(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    paths = [_result(tmp_path, manifest, "looplora_spectral", 11, 0.60), _result(tmp_path, manifest, "sd_lora", 11, 0.40)]
    second = json.loads(paths[1].read_text())
    second["scores"]["0"]["4"]["first"]["panel"]["score"] = 0.30
    paths[1].write_text(json.dumps(second))
    with pytest.raises(ValueError, match="[Ff]rozen"):
        build_report(paths, scope="main")


def test_report_matches_primary_counts_to_the_held_out_manifest(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    metadata = json.loads(manifest.read_text())
    metadata["tasks"]["first"]["splits"]["test"]["count"] = 6
    manifest.write_text(json.dumps(metadata))
    result = _result(tmp_path, manifest, "looplora_spectral", 11, 0.60)
    with pytest.raises(ValueError, match="Primary.*count"):
        build_report([result], scope="main")


def test_expected_seeds_add_missing_pairs_without_dropping_completed_pairs(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    runs = [_result(tmp_path, manifest, "looplora_spectral", 11, 0.60), _result(tmp_path, manifest, "sd_lora", 11, 0.40)]
    comparison = build_report(runs, scope="main", expected_seeds=(22,))["groups"][0]["comparisons"][0]
    assert comparison["paired_seeds"] == [11]
    assert comparison["missing_by_method"] == {"looplora_spectral": [22], "sd_lora": [22]}


def test_default_comparisons_do_not_treat_other_orders_arms_as_missing(tmp_path):
    from looplora.report import build_report

    manifest = _manifest(tmp_path / "manifest.json")
    paths = [
        _result(tmp_path, manifest, "looplora_spectral", 11, 0.60),
        _result(tmp_path, manifest, "sd_lora", 11, 0.40),
        _result(tmp_path, manifest, "looplora_spectral", 11, 0.65, order="order2", name="looplora-order2"),
    ]
    groups = build_report(paths, scope="main")["groups"]
    assert all(group["comparisons"] == [] for group in groups if group["order"] == "order2")
    assert all(group["comparisons"][0]["paired_seeds"] == [11] for group in groups if group["order"] == "order1")

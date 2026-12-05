from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from looplora import reproduce
from looplora.reproduce import BUNDLE, compare_results, read_bundle
from looplora.run import write_json


def test_archived_trace_evidence_and_score_grid_are_consistent():
    index, runs = read_bundle(BUNDLE)
    assert len(index["original_source_commit"]) == 40
    for name, (_, reference) in runs.items():
        assert len(index["methods"][name]["stages"]) == 8
        assert compare_results(reference, reference) == 81


def test_replay_comparison_allows_relocated_paths_and_checks_panel_identity():
    _, runs = read_bundle(BUNDLE)
    reference = runs["looplora"][1]
    actual = deepcopy(reference)
    actual["meta"]["config"]["run_dir"] = "/another/results/path"
    actual["scores"]["1"]["4"]["C-STANCE"]["seconds"] = 0
    assert compare_results(actual, reference) == 81
    actual["scores"]["1"]["4"]["C-STANCE"]["panel"]["ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stage 1, depth 4, C-STANCE"):
        compare_results(actual, reference)


def test_replay_comparison_checks_training_counts():
    _, runs = read_bundle(BUNDLE)
    reference = runs["sd-lora"][1]
    actual = deepcopy(reference)
    actual["steps"]["2"]["updates"] -= 1
    with pytest.raises(ValueError, match="Training counters differ at stage 2"):
        compare_results(actual, reference)


def test_replay_checks_weights_before_dispatching_evaluators(tmp_path, monkeypatch):
    _, runs = read_bundle(BUNDLE)
    for name, (original, _) in runs.items():
        root = tmp_path / name
        root.mkdir()
        write_json(root / "config.json", asdict(replace(original, run_dir=str(root))))
        write_json(root / "training.json", {})
    (tmp_path / "model.safetensors").write_bytes(b"unexpected weight blob")
    monkeypatch.setenv("LOOPLORA_OURO_SNAPSHOT", str(tmp_path))

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("Evaluation dispatched workers before rejecting mismatched weights.")

    monkeypatch.setattr(reproduce, "ThreadPoolExecutor", unexpected_dispatch)
    with pytest.raises(ValueError, match="SHA-256 mismatch.*model.safetensors"):
        reproduce.evaluate_all(BUNDLE, tmp_path, ["0"])


def test_evaluate_writes_every_result_before_reporting_a_score_difference(tmp_path, monkeypatch):
    _, runs = read_bundle(BUNDLE)
    methods = ("looplora", "sd-lora")
    for name in methods:
        original, _ = runs[name]
        root = tmp_path / name
        root.mkdir()
        write_json(root / "config.json", asdict(replace(original, run_dir=str(root))))
        write_json(root / "training.json", {})

    def run_worker(command, **kwargs):
        if command[3] == "finalize":
            root = Path(command[5]).parent
            result = deepcopy(runs[root.name][1])
            if root.name == methods[0]:
                result["scores"]["1"]["4"]["C-STANCE"]["score"] += 0.01
            write_json(root / "results.json", result)
        return CompletedProcess(command, 0)

    monkeypatch.setattr(reproduce, "verify_model", lambda *args: None)
    monkeypatch.setattr(reproduce.subprocess, "run", run_worker)
    with pytest.raises(ValueError, match="stage 1, depth 4, C-STANCE"):
        reproduce.evaluate_all(BUNDLE, tmp_path, ["0"], methods=methods)
    assert all((tmp_path / name / "results.json").is_file() for name in methods)


def test_development_report_uses_the_locked_prefix_of_the_trace_order():
    from looplora.report import build_report

    root = BUNDLE / "development"
    report = build_report(
        [root / "looplora-5e-sigma5", root / "sd-lora-5e-lr1e-3"],
        scope="dev",
        manifest=BUNDLE / "trace-manifest.json",
        comparisons=(("looplora_spectral", "sd_lora"),),
        expected_seeds=(11,),
    )
    assert len(report["groups"]) == 2
    assert all(set(group["methods"]) == {"looplora_spectral", "sd_lora"} for group in report["groups"])


def test_reproduce_cli_verifies_an_explicit_bundle(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "archived-experiment"
    selected.symlink_to(BUNDLE, target_is_directory=True)
    monkeypatch.setattr(reproduce, "BUNDLE", tmp_path / "unused-default")
    monkeypatch.setattr("sys.argv", ["reproduce", "verify", "--bundle", str(selected)])
    reproduce.main()
    assert "Archived TRACE artifacts verified." in capsys.readouterr().out


def test_bundle_rejects_runs_for_a_different_locked_order(tmp_path):
    index, _ = read_bundle(BUNDLE)
    write_json(tmp_path / "artifacts.json", index | {"order": "order2"})
    for name in ("trace-manifest.json", "frozen-reference.json", "configs", "reference"):
        (tmp_path / name).symlink_to(BUNDLE / name, target_is_directory=(BUNDLE / name).is_dir())

    with pytest.raises(ValueError, match="Archived data, configuration or frozen reference differs"):
        read_bundle(tmp_path)

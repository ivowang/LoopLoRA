from importlib import import_module
import json
from pathlib import Path

import pytest


comparison = import_module("experiments.trace-native-ce-seed11.comparison")
archive = (Path(__file__).resolve().parents[1]
           / "experiments/trace-crg-shared-fisher-seed11/report/summary.json")


def test_native_ce_comparison_rejects_superseded_trace_results():
    crg, samples = comparison.audited_benchmark(archive, "crg", 4)

    assert len(crg["methods"]) == 8
    assert sum(count for count, _ in samples.values()) == 4000
    with pytest.raises(ValueError, match="native-final supervision"):
        comparison.audited_benchmark(archive, "trace", 4)


def test_resource_report_uses_last_numeric_stage_and_counts_fisher_once():
    crg, _ = comparison.audited_benchmark(archive, "crg", 4)
    runs = crg["methods"]
    ours = comparison.training_resources(runs["ours-rank8"])
    assert ours["peak_trainable_parameters"] == 1572864
    assert ours["final_state_bytes"] == (60 + 90) * 2**20
    assert comparison.training_resources(runs["inflora"])["peak_trainable_parameters"] == 786432
    assert comparison.training_resources(runs["sd-lora"])["peak_trainable_parameters"] == 1572864 + 10
    assert ours["updates"] == 3000
    assert ours["supervised_tokens"] == sum(x["tokens"] for x in runs["lora"]["training"].values())


def test_comparison_writes_audited_resource_tables(tmp_path, monkeypatch):
    # Run the real CRG audit and renderer without requiring the other three studies on disk.
    key = "ouro_crg"
    monkeypatch.setattr(comparison, "COLUMNS", ((key, "crg", 4, "Ouro CRG pass@1"),))
    comparison.consolidate({key: archive}, tmp_path)
    data = json.loads((tmp_path / "comparison.json").read_bytes())
    assert data["resources"]["ours-rank8"][key]["final_state_bytes"] == 150 * 2**20
    markdown = (tmp_path / "comparison.md").read_text()
    assert "| Multi-depth Fisher（秩 8） | 1,572,864 |" in markdown
    assert "| Multi-depth Fisher（秩 8） | 150.00 |" in markdown


def test_ouro_counts_reference_once_and_decomposes_matched_fisher_differences(tmp_path, monkeypatch):
    key = "ouro_crg"
    monkeypatch.setattr(comparison, "COLUMNS", ((key, "crg", 4, "Ouro CRG pass@1"),))
    comparison.consolidate({key: archive}, tmp_path)
    data = json.loads((tmp_path / "comparison.json").read_bytes())
    assert data["coverage"] == {"matrices": 9, "stages": 90, "cells": 900, "predictions": 360000}
    assert data["ablation_coverage"] == {"matrices": 2, "stages": 20, "cells": 200, "predictions": 80000}
    deltas = data["ablation_differences"][key]
    assert set(deltas) == {"without-fisher", "final-fisher", "fisher24"}
    for arm, difference in zip(("without-fisher", "final-fisher", "fisher24"), (.19125, .03575, -.0065)):
        row = deltas[arm]
        assert row["average"] == pytest.approx(difference)
        assert row["immediate"] + row["retention"] == pytest.approx(difference)
    assert "| Ouro CRG | Fisher 2/4 | -0.650 |" in (tmp_path / "comparison.md").read_text()


@pytest.mark.parametrize("field", [
    "coverage", "metrics", "ablation_differences", "run_sha256", "markdown", "reports", "archive_hash",
])
def test_portable_comparison_recovers_every_number_without_the_original_report(tmp_path, monkeypatch, field):
    key = "ouro_crg"
    monkeypatch.setattr(comparison, "COLUMNS", ((key, "crg", 4, "Ouro CRG pass@1"),))
    original = tmp_path / "original-summary.json"
    original.write_bytes(archive.read_bytes())
    comparison.consolidate({key: original}, tmp_path)
    original.unlink()
    comparison.check_published(tmp_path)
    if field == "markdown":
        (tmp_path / "comparison.md").write_text("Obsolete table")
    else:
        path = tmp_path / "comparison.json"
        data = json.loads(path.read_bytes())
        if field == "reports":
            data[field][key]["benchmark"] = "trace"
        elif field == "archive_hash":
            data["reports"][key]["sha256"] = "0" * 64
        else:
            data[field] = {}
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="comparison"):
        comparison.check_published(tmp_path)


@pytest.mark.parametrize("error", ["missing", "extra", "inconsistent", "changed_score"])
def test_benchmark_audits_each_control_even_when_the_main_table_is_intact(tmp_path, error):
    report = json.loads(archive.read_bytes())
    arms = report["benchmarks"]["crg"]["ablations"]
    if error == "missing":
        del arms["fisher24"]
    elif error == "extra":
        arms["unknown"] = arms["without-fisher"]
    elif error == "inconsistent":
        arms["ours-rank8"] = arms["fisher24"]
    else:
        arms["final-fisher"]["metrics"]["average"] += .01
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        comparison.audited_benchmark(path, "crg", 4)


@pytest.mark.parametrize("changed", ["frozen", "queries", "factors", "missing_factors"])
def test_native_inputs_and_first_task_must_match_even_if_other_metadata_agrees(tmp_path, monkeypatch, changed):
    # Construct a reduced formal report with a real pair of identical stage-one adapters.
    labels = {"ours-rank8": "Ours", "without-fisher": "No Fisher"}
    monkeypatch.setattr(comparison.OURO.FISHER_REPORT, "ABLATIONS", labels)
    path = comparison.BUNDLE / "report/ouro-trace"
    runs = {arm: json.loads((path / f"{arm}.json").read_bytes()) for arm in (*comparison.METHODS, "without-fisher")}
    data = runs["lora"]
    settings = comparison.Config(**data["run"]["config"])
    inputs = comparison.evaluation_inputs("trace", 4)
    manifest = comparison.INKLING.BASE.archive()["trace"]["frozen_reference"]["evaluation"]["manifest_sha256"]
    frozen = {"scores": data["frozen_scores"], "sha256": inputs["frozen_sha256"],
              "evaluation": comparison.signature_for_evaluation(settings, manifest), "evaluator": inputs["evaluator"]}
    bench = {"methods": {arm: runs[arm]["run"] for arm in comparison.METHODS},
             "ablations": {arm: runs[arm]["run"] for arm in labels},
             "order": data["order"], "samples": data["samples"], "frozen_reference": frozen,
             "query_cache": {"sha256": inputs["queries_sha256"]}}
    report = {"source_sha256": data["source_sha256"], "benchmarks": {"trace": bench}}
    output = tmp_path / "summary.json"
    output.write_text(json.dumps(report))
    comparison.audited_benchmark(output, "trace", 4)
    if changed == "frozen":
        frozen["evaluator"]["source_sha256"] = report["source_sha256"] = "a" * 64
        meta = {k: frozen[k] for k in ("evaluator", "evaluation")}
        frozen["sha256"] = comparison.json_digest({"meta": meta, "scores": {"0": {"4": frozen["scores"]}}})
    elif changed == "queries":
        bench["query_cache"]["sha256"] = "a" * 64
    elif changed == "factors":
        bench["ablations"]["without-fisher"]["artifacts"]["stage1_factors_sha256"] = "a" * 64
    else:
        for run in bench["ablations"].values():
            del run["artifacts"]["stage1_factors_sha256"]
    output.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        comparison.audited_benchmark(output, "trace", 4)


@pytest.mark.parametrize("field,invalid", [
    ("adapter_state_tensor_bytes", 0), ("trainable_parameters", -1),
    ("trainable_parameters", True), ("tokens", 1.5), ("updates", None),
])
def test_resource_report_rejects_bad_counts(field, invalid):
    run = json.loads(archive.read_bytes())["benchmarks"]["crg"]["methods"]["lora"]
    run["training"]["2"][field] = invalid
    with pytest.raises(ValueError, match="resource"):
        comparison.training_resources(run)


def test_paper_rank8_contributions_use_the_number_of_old_tasks():
    trajectory = import_module("experiments.trace-native-ce-seed11.trajectory")
    paper = (comparison.BUNDLE.parents[1] / "paper.md").read_text()
    for key, name, _, label in comparison.COLUMNS:
        a, b = (trajectory.published(key, arm)[0] for arm in ("ours-rank8", "inflora"))
        n = 8 if name == "trace" else 10
        values = [a["average"] - b["average"], a["immediate"] - b["immediate"],
                  (a["bwt"] - b["bwt"]) * (n - 1) / n]
        assert values[0] == pytest.approx(sum(values[1:]))
        formatted = [f"{100 * v:+.3f}".replace("-", "−") for v in values]
        assert "| " + " | ".join([label.rsplit(" ", 1)[0], *formatted]) + " |" in paper


@pytest.mark.parametrize("change", [
    "stale_bwt", "stale_acquisition", "wrong_frozen_ids", "invalid_early_cell",
    "mismatched_budget", "wrong_rank", "swapped_label", "wrong_order", "repeat_task",
    "wrong_model", "wrong_train_split", "wrong_test_split", "wrong_fisher",
    "wrong_frozen_signature", "wrong_frozen_hash", "missing_artifacts",
])
def test_native_ce_comparison_fails_closed_on_inconsistent_evidence(tmp_path, change):
    report = json.loads(archive.read_bytes())
    benchmark = report["benchmarks"]["crg"]
    task = benchmark["order"][0]
    run = benchmark["methods"]["ours-rank8"]
    if change.startswith("stale_"):
        run["metrics"][change.removeprefix("stale_")] += .01
    elif change == "wrong_frozen_ids":
        benchmark["frozen_reference"]["scores"][task]["ids_sha256"] = "a" * 64
    elif change == "invalid_early_cell":
        run["matrix"]["2"][task]["correct"] += 1
    elif change == "mismatched_budget":
        run["training"]["10"]["tokens"] -= 1
    elif change == "wrong_rank":
        run["config"]["rank"] = 32
    elif change == "swapped_label":
        benchmark["methods"]["o-lora"] = benchmark["methods"]["lora"]
    elif change == "wrong_order":
        benchmark["order"].reverse()
    elif change == "repeat_task":
        benchmark["order"].append(task)
    elif change == "wrong_model":
        run["config"]["model"] = "inkling"
    elif change == "wrong_train_split":
        benchmark["samples"][task]["train_sha256"] = "a" * 64
    elif change == "wrong_test_split":
        benchmark["samples"][task]["test_sha256"] = "a" * 64
    elif change == "wrong_fisher":
        run["config"]["shared_fisher_readouts"] = [4] * 6
    elif change == "wrong_frozen_signature":
        benchmark["frozen_reference"]["evaluation"]["manifest_sha256"] = "a" * 64
    elif change == "wrong_frozen_hash":
        benchmark["frozen_reference"]["sha256"] = "a" * 64
    elif change == "missing_artifacts":
        del run["artifacts"]
    altered = tmp_path / "summary.json"
    altered.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        comparison.audited_benchmark(altered, "crg", 4)


def test_published_inkling_trace_is_portable_between_home_directories(monkeypatch):
    path = comparison.BUNDLE / "report/inkling-trace/lora.json"
    data = json.loads(path.read_bytes())
    other = Path("/home/reviewer/.cache/looplora/data/trace-seed11/manifest.json")
    monkeypatch.setitem(comparison.INKLING.BASE.MANIFESTS, "trace", other)
    comparison.audit_trajectory("trace", 3, "lora", data["run"], data["frozen_scores"], path)


@pytest.mark.parametrize("change", ["journal", "score", "cache", "aux", "readout", "fisher_tokens",
                                    "frozen", "training_file", "penalty", "checkpoint"])
def test_native_audit_binds_early_cells_frozen_scores_and_training(change):
    path = comparison.BUNDLE / "report/ouro-trace/ours-rank8.json"
    data = json.loads(path.read_bytes())
    run, frozen = data["run"], data["frozen_scores"]
    step = run["training"]["2"]
    files = run["artifacts"]["files"]
    if change == "score":
        run["matrix"]["1"]["20Minuten"]["score"] = .95
    elif change == "frozen":
        frozen["20Minuten"]["score"] = .88
    elif change == "readout":
        step["calibration"]["readout_passes"] = {"4": 6}
    elif change == "fisher_tokens":
        step["calibration"]["tokens"] += 1
    elif change == "aux":
        step["auxiliary_loss"] = .1
    elif change == "penalty":
        step["mean_weighted_regularizer"] = 0
    elif change == "journal":
        files["trace/ours-rank8/evaluation-1-depth-4.json"] = "b" * 64
    elif change == "training_file":
        del files["trace/ours-rank8/training.json"]
    elif change == "checkpoint":
        run["artifacts"]["checkpoints"]["1"]["sha256"] = "b" * 64
    else:
        run["matrix"]["2"]["20Minuten"]["seconds"] = 999.
    with pytest.raises(ValueError):
        comparison.audit_trajectory("trace", 4, "ours-rank8", run, frozen, path)


def test_reference_controls_share_the_native_crg_audit():
    ref = comparison.INKLING.BASE.archive()["crg"]
    for method, run in ref["ablations"].items():
        comparison.audit_trajectory("crg", 4, method, run, ref["frozen_reference"]["scores"], archive)


def test_duplicate_ours_entry_must_agree_in_the_main_and_ablation_reports():
    case = {"methods": {"ours-rank8": {"x": 0}}, "ablations": {"ours-rank8": {"x": 1}}}
    with pytest.raises(ValueError):
        comparison.all_runs(case)


def test_ouro_journals_remain_bound_to_their_training_configuration():
    path = comparison.BUNDLE / "report/ouro-trace/o-lora.json"
    data = json.loads(path.read_bytes())
    data["run"]["config"] = json.loads(path.with_name("lora.json").read_bytes())["run"]["config"]
    with pytest.raises(ValueError, match="config"):
        comparison.audit_trajectory("trace", 4, "lora", data["run"], data["frozen_scores"], path)


@pytest.mark.parametrize("field", ["tokens", "target_tokens_by_epoch"])
def test_single_inkling_trajectory_checks_token_counts_against_tokenization_audit(field):
    path = comparison.BUNDLE / "report/inkling-trace/lora.json"
    data = json.loads(path.read_bytes())
    stage = data["run"]["training"]["1"]
    if field == "tokens":
        stage["tokens"] += 1
    else:
        stage[field][0] -= 1
        stage[field][1] += 1
    with pytest.raises(ValueError, match="exposure"):
        comparison.audit_trajectory("trace", 3, "lora", data["run"], data["frozen_scores"], path)


@pytest.mark.parametrize("missing", ["checkpoint", "prediction"])
def test_published_trajectory_requires_all_evidence(missing):
    path = comparison.BUNDLE / "report/inkling-trace/lora.json"
    data = json.loads(path.read_bytes())
    artifacts = data["run"]["artifacts"]
    if missing == "checkpoint":
        del artifacts["checkpoints"]["3"]
    else:
        artifacts["rescored_predictions"].popitem()
    with pytest.raises(ValueError):
        comparison.audit_trajectory("trace", 3, "lora", data["run"], data["frozen_scores"], path)


def test_published_native_trajectories():
    for key, name, depth, _ in comparison.COLUMNS:
        if key == "ouro_crg":
            continue
        directory = comparison.BUNDLE / "report" / key.replace("_", "-")
        runs = {}
        for method in comparison.OURO.ARMS if depth == 4 else comparison.METHODS:
            path = directory / f"{method}.json"
            if not path.is_file():
                continue
            doc = json.loads(path.read_bytes())
            assert (doc["benchmark"], doc["depth"], doc["seed"], doc["auxiliary_depth_weight"]) == (name, depth, 11, 0)
            reference = comparison.INKLING.BASE.archive()[name]
            assert (doc["order"], doc["samples"]) == (reference["order"], reference["samples"])
            runs[method] = doc["run"]
            comparison.audit_trajectory(name, depth, method, doc["run"], doc["frozen_scores"], path)
        assert runs
        comparison.ARCHIVE_REPORT.assert_matched_budgets(runs)


def check_matrix(text, order, run):
    assert "| " + " | ".join(order) + " |" in text
    for stage, task in enumerate(order, 1):
        row = run["matrix"][str(stage)]
        cells = [comparison.ARCHIVE_REPORT.percent(row[test]["score"]) for test in order]
        assert f"| {stage} · {task} | " + " | ".join(cells) + " |" in text


def published_cell(column, method):
    key, name, _, _ = column
    if key == "ouro_crg":
        crg = comparison.INKLING.BASE.archive()["crg"]
        run = (crg["methods"] | crg["ablations"])[method]
        file = "crg-matrices.md" if method in crg["methods"] else "crg-ablations.md"
        path = archive.with_name(file)
        anchor = {"ours-rank8": "multi-depth-fisher-rank-8", "ours-rank32": "multi-depth-fisher-rank-32",
                  "without-fisher": "no-fisher", "final-fisher": "final-fisher", "fisher24": "fisher-24"}.get(method, method)
        sections = path.read_text().split("\n## ")[1:]
        text, = [s for s in sections if s.splitlines()[0].lower().translate(str.maketrans(" ", "-", "()/,")) == anchor]
        order = crg["order"]
        suffix = "#" + anchor
    else:
        path = comparison.BUNDLE / "report" / key.replace("_", "-") / f"{method}.md"
        if key.startswith("inkling_") and method == "final-fisher":
            path = comparison.BUNDLE.parent / "inkling-fisher-ablation-seed11/report" / name / "final-fisher.md"
        assert path.is_file() == path.with_suffix(".json").is_file()
        if not path.is_file():
            return "—"
        data = json.loads(path.with_suffix(".json").read_bytes())
        text, order, run, suffix = path.read_text(), data["order"], data["run"], ""
        fields = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
        values = [comparison.display_score(run["metrics"][k], name, signed=i >= 2) for i, k in enumerate(fields)]
        assert "| " + " | ".join(values) + " |" in text
    check_matrix(text, order, run)
    score = comparison.display_score(run["metrics"]["average"], name)
    return f"[{score}](../{path.relative_to(comparison.BUNDLE.parents[1])}{suffix})"


def test_writing_index_links_every_score_to_its_stage_matrix():
    index = (comparison.BUNDLE.parents[1] / "docs/README.md").read_text()
    known = 0
    for method in comparison.TABLE_METHODS:
        label = comparison.LABELS[method].replace("（", "，").replace("）", "")
        cells = [published_cell(column, method) for column in comparison.COLUMNS]
        known += sum(cell != "—" for cell in cells)
        assert f"| {label} | " + " | ".join(cells) + " |" in index
    assert known == 36
    from experiments.working_memory import archive
    for arm, label in archive.LABELS.items():
        cells = []
        for key, bench, _, _ in comparison.COLUMNS:
            stats, link = archive.published(key, arm)
            cells.append(f"[{comparison.display_score(stats['average'], bench)}]({link})")
        assert f"| {label} | " + " | ".join(cells) + " |" in index
        known += len(cells)
    assert known == 48 and f"已核验 {known} / 48 张主结果矩阵" in index
    pairs = [("ours-rank8", "Multi-depth Fisher（2,3,4）"), ("without-fisher", "无 Fisher"),
             ("final-fisher", "Final Fisher（4）"), ("fisher24", "Fisher(2,4)")]
    for method, label in pairs:
        cells = [published_cell(column, method) for column in comparison.COLUMNS[:2]]
        assert f"| {label} | " + " | ".join(cells) + " |" in index


def test_crg_display_preserves_single_example_differences():
    assert comparison.display_score(1917 / 4000, "crg") == "47.925"
    assert comparison.display_score(1916 / 4000, "crg") == "47.900"
    assert comparison.display_score(-3 / 4000, "crg", signed=True) == "-0.075"
    assert comparison.display_score(.5673092924, "trace") == "56.73"


def test_both_fisher_baselines_have_native_scores_and_only_one_count_per_matrix():
    result = comparison.check_published(comparison.BUNDLE / "report")
    assert result["coverage"] == dict(matrices=36, stages=324, cells=2952, predictions=1842336)
    assert result["ablation_coverage"] == dict(matrices=8, stages=72, cells=656, predictions=409408)
    for key, name, _, _ in comparison.COLUMNS:
        assert len(result["run_sha256"][key]) == 11
        assert result["resources"]["final-fisher"][key] == result["resources"]["ours-rank8"][key]
        delta = result["ablation_differences"][key]["final-fisher"]
        assert delta["average"] == pytest.approx(delta["immediate"] + delta["retention"])
        if key.startswith("inkling_"):
            source = comparison.INKLING_READOUTS / name / "final-fisher.json"
            final = json.loads(source.read_bytes())["run"]
            for metric, value in result["metrics"]["final-fisher"][key].items():
                assert value == final["metrics"][metric]
            assert result["run_sha256"][key]["final-fisher"] == comparison.json_digest(final)


def test_inkling_controls_are_taken_from_the_separate_verified_bundle(tmp_path, monkeypatch):
    path = comparison.BUNDLE.parent / "inkling-fisher-ablation-seed11/report/trace/final-fisher.json"
    data = json.loads(path.read_bytes())
    assert comparison.inkling_control("trace", "final-fisher") == data
    monkeypatch.setattr(comparison, "INKLING_READOUTS", tmp_path)
    target = tmp_path / "trace" / path.name
    target.parent.mkdir()
    data["run"]["config"]["shared_fisher_readouts"][0] = 2
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        comparison.inkling_control("trace", "final-fisher")


def test_published_fisher_labels_preserve_prepared_study_sources():
    for model, study in (("ouro", comparison.OURO), ("inkling", comparison.INKLING.BASE)):
        receipt = comparison.BUNDLE / f"preflight/{model}-preparation.json"
        assert study.study_hashes() == json.loads(receipt.read_bytes())["study_files"]


def test_ouro_archived_pages_still_match_the_frozen_numerical_report():
    pages = import_module("experiments.trace-crg-shared-fisher-seed11.publication")
    rendered = pages.render(json.loads(archive.read_bytes()))
    assert len(rendered) == 6
    for name, text in rendered.items():
        assert text == (archive.parent / name).read_text()
        assert "Ours" not in text and "Multi-depth Fisher" in text


def test_rank8_fisher_and_inflora_gaps_from_individual_trajectories():
    trajectory = import_module("experiments.trace-native-ce-seed11.trajectory")
    section = (comparison.BUNDLE.parents[1] / "paper.md").read_text().split("### 4.7 ")[1].split("### 4.8 ")[0]
    for key, name, _, title in comparison.COLUMNS:
        runs = [trajectory.published(key, arm)[0] for arm in ("ours-rank8", "final-fisher", "inflora")]
        k = 8 if name == "trace" else 10
        row = [title.rsplit(" ", 1)[0]]
        for left, right in zip(runs, runs[1:]):
            gaps = (left["average"] - right["average"], left["immediate"] - right["immediate"],
                    (left["bwt"] - right["bwt"]) * (k - 1) / k)
            row.extend(f"{100 * x:+.3f}".replace("-", "−") for x in gaps)
        assert "| " + " | ".join(row) + " |" in section

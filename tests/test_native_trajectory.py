from copy import deepcopy
from importlib import import_module
import subprocess
import sys

import pytest

from looplora.deferred import _read_json

mod = import_module("experiments.trace-native-ce-seed11.trajectory")


@pytest.mark.parametrize("study,method", [("ouro-trace", "ours-rank8"), ("inkling-trace", "lora"),
                                           ("inkling-crg", "inflora")])
def test_audited_trajectory_table_and_evidence(study, method):
    path = mod.REPORT / study / f"{method}.json"
    data = _read_json(path)
    text = mod.render(study, method, data)
    name = data["benchmark"]
    frozen = data["frozen_scores"]
    assert f"[精确分数和产物摘要]({method}.json)" in text
    assert mod.compare.display_score(data["run"]["metrics"]["average"], name) in text
    matrix = {"0": frozen} | data["run"]["matrix"]
    for i, task in enumerate(["Frozen", *data["order"]]):
        values = [mod.percent(matrix[str(i)][t]["score"]) for t in data["order"]]
        assert f"| {i} · {task} | " + " | ".join(values) + " |" in text
    for field, value in [("depth", 2), ("benchmark", "fake"), ("auxiliary_depth_weight", .2), ("seed", 42),
                         ("order", list(reversed(data["order"]))), ("model", "another")]:
        with pytest.raises(ValueError):
            mod.render(study, method, data | {field: value})
    incomplete = deepcopy(data)
    incomplete["run"]["matrix"].pop("1")
    with pytest.raises(ValueError):
        mod.render(study, method, incomplete)


@pytest.mark.parametrize("study,steps", [("ouro-trace", "2,220"), ("inkling-trace", "2,220"),
                                          ("inkling-crg", "3,000")])
def test_hide_prompt_distinguishes_main_updates_from_replay_calibration(study, steps):
    data = _read_json(mod.REPORT / study / "hide-prompt.json")
    text = mod.render(study, "hide-prompt", data)
    assert f"{steps} 次主监督更新" in text
    assert "路由器和词表残差的校准更新另计" in text


def test_writing_index_regeneration_keeps_prose_and_requires_linked_tables():
    docs = mod.REPORT.parents[2] / "docs/README.md"
    original = docs.read_text()
    assert mod.index_text(original) == original
    stale = original.replace("[56.73]", "[99.99]", 1)
    assert mod.index_text(stale) == original
    with pytest.raises(ValueError):
        mod.index_text(original.replace("## Ouro 秩 8 消融", "## other"))


def test_manuscript_tables_match_audited_trajectories_and_preserve_prose():
    text = (mod.REPORT.parents[2] / "paper.md").read_text()
    assert mod.paper_text(text) == text
    overview = "| Multi-depth Fisher，秩 8 | 56.73 | 48.300 | 65.58 | 47.850 |"
    assert overview in text
    final = "| Final Fisher，秩 8 | 56.85 | 44.725 | 65.88 | 47.800 |"
    assert final in text
    assert mod.paper_text(text.replace(final, "")) == text
    assert "| Final Fisher，秩 8 | 47.800 | 47.850 | +38.850 | -0.056 | +10.000 |" in text
    assert mod.paper_text(text.replace(overview, overview.replace("47.850", "00.000"))) == text
    assert "| Multi-depth Fisher，秩 8 | 56.73 | 56.48 | +34.46 | +0.29 | +13.88 |" in text
    assert "| InfLoRA | 47.925 | 48.050 | +39.275 | -0.139 | +9.750 |" in text
    assert "| Multi-depth Fisher（2,3,4） | 56.73 | +0.29 | 48.300 | +0.056 |" in text
    modified = text.replace("| 56.73 |", "| 99.99 |") + "\nMore prose | 56.73 |\n"
    assert mod.paper_text(modified) == text + "\nMore prose | 56.73 |\n"
    marker = "<!-- results inkling-crg -->"
    for change in ("", marker + "\n" + marker, marker + "\n\nNew paragraph"):
        with pytest.raises(ValueError):
            mod.paper_text(text.replace(marker, change))


def test_review_never_modifies_an_existing_curated_page(tmp_path):
    path = mod.REPORT / "ouro-trace/lora.json"
    data = _read_json(path)
    output = tmp_path / "ouro-trace"
    output.mkdir()
    curated = output / "lora.md"
    curated.write_text("manuscript notes")
    with pytest.raises(ValueError):
        mod.publish("ouro-trace", "lora", data, tmp_path)
    assert curated.read_text() == "manuscript notes"
    curated.unlink()
    mod.publish("ouro-trace", "lora", data, tmp_path)
    assert (output / "lora.json").read_bytes() == path.read_bytes()
    page = curated.read_text() + "\nDiscussion\n"
    curated.write_text(page)
    mod.publish("ouro-trace", "lora", data, tmp_path)
    assert curated.read_text() == page


def test_incomplete_or_leased_evaluations_cannot_be_audited(tmp_path, monkeypatch):
    study = mod.compare.INKLING
    ready = study.planned_jobs(tmp_path)
    monkeypatch.setattr(study.BASE.Job, "complete", lambda job: False)
    with pytest.raises(ValueError):
        mod.require_ready(ready, tmp_path / "trace/lora", 8)
    monkeypatch.setattr(study.BASE.Job, "complete", lambda job: True)
    monkeypatch.setattr(study.BASE, "locked_gpus", lambda lease: (1,))
    with pytest.raises(ValueError):
        mod.require_ready(ready, tmp_path / "trace/lora", 8)
    monkeypatch.setattr(study.BASE, "locked_gpus", lambda lease: ())
    mod.require_ready(ready, tmp_path / "trace/lora", 8)
    with pytest.raises(ValueError):
        mod.require_ready(ready, tmp_path / "trace/lora", 10)


def test_single_card_trajectory_binds_every_checkpoint_and_training_record():
    from importlib import import_module
    from pathlib import Path
    from looplora.run import dataset_hash
    worker = import_module("experiments.trace-native-ce-seed11.packed_training")
    data = _read_json(mod.REPORT / "inkling-trace/lora.json")
    files = data["run"]["artifacts"]["files"]
    outputs = {"training.json": files["trace/lora/training.json"]}
    outputs.update({f"stage-{i}.pt": x["sha256"] for i, x in data["run"]["artifacts"]["checkpoints"].items()})
    record = {"config_sha256": files["trace/lora/config.json"], "outputs": outputs,
              "preflight_sha256": dataset_hash(mod.REPORT.parent / "preflight/inkling-single-receipt.json"),
              "worker_sha256": dataset_hash(Path(worker.__file__)), "status": "complete", "gpu": 0,
              "weights": {"state_sha256": worker.storage.STATE_SHA256, "checked": 693, "expanded": 40}}
    with pytest.raises(ValueError):
        mod.verify("inkling-trace", "lora", data | {"frozen_storage": record})
    mod.verify_published_storage("trace", "lora", record, data["run"]["artifacts"])
    for change in [{"config_sha256": "bad"}, {"worker_sha256": "bad"}, {"status": "started"},
                   {"relative_bias": {}}, {"weights": {}}, {"preflight_sha256": "bad"},
                   {"outputs": outputs | {"stage-6.pt": "bad"}}, {"outputs": outputs | {"training.json": "bad"}}]:
        with pytest.raises(ValueError):
            mod.verify_published_storage("trace", "lora", record | change, data["run"]["artifacts"])


def test_cpu_only_reader_does_not_import_the_triton_training_kernels():
    code = """
import sys
sys.modules['triton'] = None
from importlib import import_module
m = import_module('experiments.trace-native-ce-seed11.trajectory')
for key, arm in [('inkling_trace', 'o-lora'), ('inkling_crg', 'lora'), ('inkling_trace', 'final-fisher'), ('inkling_crg', 'final-fisher')]:
    assert m.published(key, arm)[0] is not None
"""
    subprocess.run([sys.executable, "-c", code], cwd=mod.REPORT.parents[2], check=True)


@pytest.mark.parametrize("field", ["worker", "activation", "fallback", "runtime", "preflight", "weights"])
def test_archived_single_gpu_metadata_rejects_changes(field):
    data = _read_json(mod.REPORT / "inkling-trace/o-lora.json")
    record = data["frozen_storage"]
    if field == "worker":
        record["worker_sha256"] = "0" * 64
    elif field == "activation":
        record["relative_bias"]["calls"]["optimized"] = 0
    elif field == "fallback":
        record["relative_bias"]["calls"]["fallback"] = 1
    elif field == "runtime":
        record["relative_bias"]["runtime_sha256"] = "0" * 64
    elif field == "preflight":
        record["preflight_sha256"] = "0" * 64
    elif field == "weights":
        record["weights"]["state_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        mod.verify("inkling-trace", "o-lora", data)


@pytest.mark.parametrize("name,arm", [("trace", "lora"), ("crg", "inflora")])
def test_inkling_runtime_attribution_requires_the_exact_two_card_inventory(monkeypatch, name, arm):
    study = f"inkling-{name}"
    data = _read_json(mod.REPORT / study / f"{arm}.json")
    mod.verify(study, arm, data)
    data["run"]["artifacts"]["files"][f"{name}/{arm}/training.json"] = "0" * 64
    with pytest.raises(ValueError):
        mod.verify(study, arm, data)
    monkeypatch.setattr(mod, "two_card_inventory", lambda name: {})
    with pytest.raises(ValueError):
        mod.verify(study, arm, data)


@pytest.mark.parametrize("name", ["trace", "crg"])
def test_two_card_inventory_cannot_be_removed_or_truncated(tmp_path, monkeypatch, name):
    import json
    inventory = mod.two_card_inventory(name)
    monkeypatch.setattr(mod.compare, "BUNDLE", tmp_path)
    path = tmp_path / f"preflight/inkling-{name}-two-card.json"
    path.parent.mkdir()
    with pytest.raises(FileNotFoundError):
        mod.two_card_inventory(name)
    inventory.pop(f"{name} ours-rank8 training")
    path.write_text(json.dumps(inventory))
    with pytest.raises(ValueError, match="two-card"):
        mod.two_card_inventory(name)


def test_native_trajectory_requires_finite_terminal_loss_at_each_saved_stage():
    mod.verify_losses({"1": {"loss": 2.}, "2": {"loss": .25, "auxiliary_loss": 0.}})
    for invalid in ({"auxiliary_loss": .2}, {"loss": float("inf")}, {"loss": float("nan")}):
        with pytest.raises(ValueError):
            mod.verify_losses({"1": {"loss": .1}, "2": {"loss": .25} | invalid})


def test_prompt_route_table_counts_seen_tasks_only_and_checks_every_assignment():
    ref = mod.INK.BASE.archive()["crg"]
    matrix = deepcopy(ref["methods"]["hide-prompt"]["matrix"])
    rows = mod.prompt_routes(ref["order"], matrix)
    assert rows[0] == ["1", "400 / 400", "100.00", "100.00"]
    assert rows[-1] == ["10", "3,984 / 4,000", "99.60", "99.60"]
    matrix["1"]["ab"]["route_counts"] = [399, 1]
    with pytest.raises(ValueError):
        mod.prompt_routes(ref["order"], matrix)


def test_fisher_is_a_baseline_in_writing_pages_and_generated_tables():
    repo = mod.REPORT.parents[2]
    for path in ["paper.md", "docs/README.md", "README.md", "docs/guides/swanlab.md",
                 "docs/studies/shared-fisher-lora/method.md"]:
        text = (repo / path).read_text()
        assert "Final Fisher" in text and "Multi-depth Fisher" in text
        for legacy in ("Ours，Fisher", "主方法 Fisher", "LoopLoRA 秩 8", "LoopLoRA 秩 32"):
            assert legacy not in text, path
    for study in ("trace-native-ce", "trace-crg-shared-fisher", "fisher-paths", "inkling-fisher-ablation",
                  "refinement-drift", "mixed-lora", "loop-interventions"):
        for path in (repo / "experiments" / f"{study}-seed11/report").rglob("*.md"):
            text = path.read_text()
            assert "Ours" not in text and "主方法" not in text, path


def test_missing_separate_inkling_trajectory_stays_blank_but_one_sided_publication_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(mod.compare, "INKLING_READOUTS", tmp_path)
    assert mod.published("inkling_crg", "final-fisher") == (None, None)
    page = tmp_path / "crg/final-fisher.md"
    page.parent.mkdir()
    page.touch()
    with pytest.raises(ValueError, match="Missing"):
        mod.published("inkling_crg", "final-fisher")

from copy import deepcopy
from importlib import import_module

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


def test_writing_index_regeneration_keeps_prose_and_requires_linked_tables():
    docs = mod.REPORT.parents[2] / "docs/README.md"
    original = docs.read_text()
    assert mod.index_text(original) == original
    stale = original.replace("[56.73]", "[99.99]", 1)
    assert mod.index_text(stale) == original
    with pytest.raises(ValueError):
        mod.index_text(original.replace("## Ouro 秩 8 消融", "## other"))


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

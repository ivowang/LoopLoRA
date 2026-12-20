from importlib import import_module
from math import fsum
from xml.etree import ElementTree

import pytest

mod = import_module("experiments.trace-native-ce-seed11.stage_transfer")


def test_stage_effects_use_only_older_tasks_and_the_fixed_bwt_denominator():
    order = ["a", "b", "c"]
    matrix = {str(k): {t: {"score": x} for t, x in zip(order, row)}
              for k, row in enumerate([[.8, .7, .2], [.6, .5, .1], [.9, .4, .8]], 1)}
    effects = mod.decompose(order, matrix, 0.)
    assert effects["stages"] == pytest.approx([-.1, .1])
    assert effects["gains"] == pytest.approx(.15)
    assert effects["losses"] == pytest.approx(-.15)
    assert effects["bwt"] == 0.
    # Neither training on a new task nor its pre-training score enters BWT.
    matrix["1"]["b"]["score"] = .3
    matrix["3"]["c"]["score"] = .4
    assert mod.decompose(order, matrix, 0.) == effects
    with pytest.raises(ValueError, match="BWT"):
        mod.decompose(order, matrix, .01)


@pytest.mark.parametrize("bench", ["trace", "crg"])
def test_stage_figure_follows_the_audited_publication_and_reconstructs_bwt(bench):
    order, groups = mod.collect(bench)
    for group in groups.values():
        for arm, effects in group.items():
            assert len(effects["stages"]) == len(order) - 1
            assert fsum(effects["stages"]) == pytest.approx(effects["bwt"])
            assert effects["gains"] + effects["losses"] == pytest.approx(effects["bwt"])
    svg = mod.render(bench, order, groups)
    document = ElementTree.fromstring(svg)
    assert len(document.findall(".//{*}g[@data-arm]")) == sum(map(len, groups.values()))
    assert document.find("{*}title").text.startswith(bench.upper())
    assert "InfLoRA" in svg and "Multi-depth Fisher" in svg and "Ours" not in svg
    for name in ("Ouro-1.4B", "Inkling 2 Mini Base"):
        assert "final-fisher" in groups[name]
    assert sum(map(len, groups.values())) == 22
    assert "−0.00<" not in svg and "+0.00<" not in svg
    assert (mod.REPORT / f"{bench}-stage-transfer.svg").read_text() == svg


def test_collection_refuses_to_hide_missing_arms_in_the_final_report(monkeypatch, tmp_path):
    monkeypatch.setattr(mod.trajectory, "REPORT", tmp_path)
    with pytest.raises(ValueError, match="Missing"):
        mod.collect("trace", require_complete=True)

"""Generated text should keep complete native-depth rows and omit no old tasks."""

from importlib import import_module

import pytest
import torch

report = import_module("experiments.fisher-paths-seed11.report")


@pytest.mark.parametrize("model,bench", report.results.GROUPS)
def test_all_earlier_and_future_tasks_in_the_matrix(model, bench):
    data = report.results.validated(model, bench, report.MAIN)
    text = report.scores(data)
    rows = text.splitlines()
    n = len(data["order"])
    assert len(rows) == n + 3
    assert all(line.count("|") == n + 2 for line in rows)
    assert rows[2].startswith("| 0 · 冻结底座 | ")
    for i, t in enumerate(data["order"], 1):
        assert rows[i + 2].startswith(f"| {i} · {t} | ")


def test_manuscript_section_can_only_replace_own_marker():
    section = "前文\n\n<!-- fisher-paths start -->\nold\n<!-- fisher-paths end -->\n\n后文"
    out = report.insert(section, "new")
    assert out == section.replace("old", "new") == report.insert(out, "new")
    for src in ("no markers", section + section, section.replace("start", "stop")):
        with pytest.raises(ValueError):
            report.insert(src, "new")


def test_terminal_report_uses_paired_passes_for_contrasts():
    a, b = report.summary.CONTRASTS["refinement"]
    group = {
        a: {"forward": {"official": 0.50, "repeat": 0.499}, "reverse": {"official": 0.50, "repeat": 0.51}},
        b: {"forward": {"official": 0.51, "repeat": 0.49}, "reverse": {"official": 0.51, "repeat": 0.51}},
    }
    assert report.repeat_gaps(group, a, b) == pytest.approx([-1.0, 0.9, 0.0])


def test_first_task_summary_links_traces_and_block_products():
    runs = {a: {str(i): {"history": [torch.eye(2)]} for i in range(24)} for a in report.LABELS}
    anchor = report.summary.anchor(runs)
    group = {"model": "inkling", "anchor": anchor}
    cal = {"captured_trace_sum": 48.0}
    records = {a: {"run": {"training": {"1": {"calibration": cal}}}} for a in report.LABELS}
    report.check_anchor(group, records)
    assert "1.0000" in report.anchor_table(group)
    cal["captured_trace_sum"] = 47.0
    with pytest.raises(ValueError):
        report.check_anchor(group, records)
    cal["captured_trace_sum"] = 48.0
    anchor["pairs"]["refinement"]["products"]["0"] = 0
    with pytest.raises(ValueError):
        report.check_anchor(group, records)

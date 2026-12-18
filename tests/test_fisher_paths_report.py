"""Generated text should keep complete native-depth rows and omit no old tasks."""

from importlib import import_module

import pytest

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

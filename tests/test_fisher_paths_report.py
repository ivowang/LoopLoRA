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
    assert report.signed(0.0000821) == "+0.000082"
    assert report.signed(-1e-14) == "0.000"


def test_sensitivity_replaces_one_row_without_changing_the_official_grid():
    def row(*values):
        return {t: {"count": 2, "ids_sha256": t, "score": v} for t, v in zip(("a", "b", "c"), values, strict=True)}

    grid = {"1": row(0.5, 0.3, 0.7), "2": row(0.4, 0.6, 0.4), "3": row(0.3, 0.6, 0.7)}
    data = {"order": ["a", "b", "c"], "run": {"matrix": grid}, "frozen_scores": row(0.2, 0.2, 0.3)}
    original = report.row_scores(data, 4, 1, grid["1"])
    first = report.row_scores(data, 4, 1, row(0.53, 0.36, 0.1))
    last = report.row_scores(data, 4, 3, row(0.4, 0.5, 0.76))
    assert [first[x] - original[x] for x in report.FIELDS] == pytest.approx([0, 1, -1, -1.5, 3])
    assert [last[x] - original[x] for x in report.FIELDS] == pytest.approx([2, 2, 2, 0, 0])
    assert grid["1"] == row(0.5, 0.3, 0.7) and grid["3"] == row(0.3, 0.6, 0.7)
    swapped = row(0.2, 0.2, 0.3)
    swapped["b"]["ids_sha256"] = "a"
    with pytest.raises(ValueError):
        report.row_scores(data, 4, 1, swapped)


def test_same_round_transfer_uses_old_tasks_for_bwt_and_includes_last_in_immediate():
    records, retests = {}, {}
    for model, bench in report.results.GROUPS:
        name = f"{model}-{bench}"
        data = report.results.validated(model, bench, report.MAIN)
        n = len(data["order"])
        last = data["run"]["matrix"][str(n)]
        original = data["run"]["metrics"]["average"]
        reference = {"repeat": original, "scores": last}
        records[name] = dict.fromkeys(report.LABELS, data)
        retests[name] = {a: dict.fromkeys(report.retest.PASSES, reference) for a in report.LABELS}
        # Perturb just an old task in one pass and just the last task in the other.
        for key, task in [("forward", data["order"][0]), ("reverse", data["order"][-1])]:
            delta = 0.01 * (n - 1 if key == "forward" else n)
            row = last | {task: last[task] | {"score": last[task]["score"] + delta}}
            retests[name]["prediction-only"][key] = {"repeat": original + delta / n, "scores": row}
    text = report.repeated_transfer(retests, records)
    assert text.count("Multi-depth Fisher − Prediction-only | 0.000 | 0.000 | -1.000 | 0.000 | -1.000 | 0.000") == 4
    retests[name]["prediction-only"]["forward"]["repeat"] = original
    with pytest.raises(ValueError):
        report.repeated_transfer(retests, records)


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


def test_match_first_stage_to_the_official_matrix_for_every_row():
    score = {"count": 3, "score": 0.5}
    records = {a: {"run": {"matrix": {"1": {"x": score}}}} for a in report.LABELS}
    first = {
        a: {"x": dict(count=3, main=0.5, trial=0.5, delta=0.0, text=0, finish_reason=0)} for a in report.LABELS
    }
    report.check_first(first, records)
    first["final-fisher"]["x"]["trial"] = 0.4
    with pytest.raises(ValueError):
        report.check_first(first, records)


def test_matched_path_table_keeps_kl_and_percentage_units_separate():
    shape = dict(trace_ratio=2.5, cosine=0.75)
    interval = dict(delta=-0.002, lower=-0.004, upper=0.003)
    score = dict(delta=0.3, lower=-0.1, upper=0.4)
    pairs = ("final-path", "multi-path")
    group = dict(
        anchor={"pairs": dict.fromkeys(pairs, shape)},
        score_intervals=dict.fromkeys(pairs, {"A": score}),
        effects=dict.fromkeys(pairs, {"A": 0.3, "BWT": 0.06, "I": 0.25}),
        paired=dict.fromkeys(pairs, {"all": {"R": interval, "counts": {"lower": 4, "total": 7}}}),
    )
    text = report.paths(dict.fromkeys(report.style.TITLE, group))
    assert text.count("+0.300 [-0.100, +0.400]") == 8
    assert text.count("-2.00 [-4.00, +3.00]") == 8
    assert text.count("4 / 7") == 8 and text.count("2.50 / 0.750") == 8


def test_last_task_is_counted_in_final_scores_but_never_in_old_task_retention():
    def arm(immediate, final):
        return {
            "scores": {
                "I": sum(immediate) / 3,
                "I_old_tasks": sum(immediate[:2]) / 2,
                "BWT": sum(y - x for x, y in zip(immediate[:2], final[:2], strict=True)) / 2,
                "A": sum(final) / 3,
            }
        }

    left = arm([50, 40, 70], [49, 39, 70])
    right = arm([52, 40, 60], [50, 40, 60])
    group = {
        "order": ["x", "y", "last"],
        "arms": {report.MAIN: left, "prediction-only": right},
        "effects": {"refinement": {"A": 8 / 3, "BWT": 0}},
    }
    split = report.old_and_last(group, "refinement")
    assert split == pytest.approx(
        dict(old_immediate=-1, old_final=-1, last=10, old_contribution=-2 / 3, last_contribution=10 / 3)
    )
    group["effects"]["refinement"]["A"] = 10 / 3
    with pytest.raises(ValueError):
        report.old_and_last(group, "refinement")


def test_final_sketch_has_no_future_optimizer_step():
    steps = {str(i): {"calibration": {"captured_trace_sum": v}} for i, v in [(3, 996.0), (1, 3.0), (2, 1.0)]}
    assert report.retained_by_use(steps) == pytest.approx((2.0, 996.0, 0.996))
    assert report.retained_by_use({"1": {}, "2": {}}) is None
    steps["2"] = {}
    with pytest.raises(ValueError):
        report.retained_by_use(steps)

"""Verify the writing branch directly from archived numbers, without either inference environment."""
import csv
import gzip
import json
from math import isclose
from pathlib import Path

from experiments.shared_loop.result_view import LABELS, OUTPUT, compile_data, page

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg")


def rows(name):
    with (OUTPUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def cell(value, digits, signed=False):
    x = round(float(value), digits)
    sign = "+" if signed and x else ""
    return format(float(value) if x else 0., f"{sign}.{digits}f").replace("-", "−")


def md(values):
    return "| " + " | ".join(values) + " |"


def paper():
    return (ROOT / "paper.md").read_text().split("### 4.15 ")[1].split("## 5. ")[0]


def test_coverage_and_publication_files():
    matrices = rows("matrices")
    assert len(matrices) == 3280
    assert sum(int(r["n"]) for r in matrices) == 2047040
    payload, changes = compile_data(OUTPUT)
    assert len(changes) == 928
    assert page(payload) == (OUTPUT / "trajectories.html").read_text()
    steps = rows("budget")
    assert len(steps) == 20 and sum(int(r["steps"]) for r in steps) == 52200
    assert sum(int(r["exposures"]) for r in steps) == 832350
    assert sum(int(r["target_tokens"]) for r in steps) == 29868860
    for r in steps:
        name = OUTPUT / "logs" / (r["model"] + "-" + r["benchmark"]) / (r["method"] + ".jsonl.gz")
        with gzip.open(name, "rt") as f:
            assert sum(1 for _ in f) == int(r["steps"])
    audits = rows("audits")
    assert len(audits) == 20 and sum(int(r["count"]) for r in audits) == 11080


def test_all_paper_scores_from_matrices_and_all_main_contrasts():
    doc = paper()
    index = {(r["model"]+"-"+r["benchmark"], r["method"]): r for r in rows("scores")}
    assert len(index) == 40
    for a, name in LABELS.items():
        items = []
        for setting in SETTINGS:
            digits = 2 if setting.endswith("trace") else 3
            score = index[setting, a]
            items.append(" / ".join(cell(score[k], digits) for k in ("F", "I", "L")))
        assert md([name, *items]) in doc
    intervals = json.loads((OUTPUT / "paired.json").read_text())
    pairs = rows("final-switch")
    assert len(pairs) == 24
    for r in pairs:
        m, b, a, c = (r[k] for k in ("model", "benchmark", "method", "control"))
        metrics = intervals[m+"-"+b][a+"/"+c]
        digits = 2 if b == "trace" else 3
        name = m.title() + " " + b.upper()
        point, lo, hi = (cell(x, digits, True) for x in metrics["F"])
        rest = [cell(metrics[k][0], digits, True) for k in ("I", "L", "oldI", "oldF", "last")]
        assert md([name, LABELS[a], LABELS[c], f"{point} [{lo}, {hi}]", *rest]) in doc
        if b == "trace" and "sd-lora" in a:
            counts = [f"{int(r[k]):,}" for k in
                      ("common", "retained_both", "only_treatment", "only_control", "lost_both")]
            assert md([m.title(), LABELS[a], LABELS[c], *counts]) in doc


def test_whitespace_only_changes_scoring_and_keeps_both_uncertainty_sources_separate():
    index = {(r["model"], r["method"], r["control"], r["rule"], r["metric"]): r
             for r in rows("whitespace-pairs")}
    assert len(index) == 1218
    for key, r in index.items():
        if key[-2] == "strict_minus_trimmed":
            x, y = (float(index[(*key[:3], k, key[-1])]["delta"]) for k in ("strict", "trimmed"))
            assert isclose(x-y, float(r["delta"]), abs_tol=1e-9)
    doc = paper()
    for r in rows("final-switch"):
        if r["benchmark"] != "trace":
            continue
        m, a, b = (r[k] for k in ("model", "method", "control"))
        def entry(rule, metric):
            return index[m, a, b, rule, metric]
        lo, hi = (cell(entry("trimmed", "F")[k], 3, True) for k in ("lower", "upper"))
        scores = [cell(entry(rule, metric)["delta"], 3, True)
                  for metric in ("F", "L") for rule in ("strict", "trimmed")]
        scores[1] += f" [{lo}, {hi}]"
        assert md([m.title(), LABELS[a], LABELS[b], *scores]) in doc

"""Prepare paired per-task contrasts, formatting checks and the data for offline figures."""

from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import mean

from looplora import run
from .protocol import ARMS, BENCHES, LABEL, MODELS, ROOT, read, recipe, reference
from .report import (CONTROLS, NAMES, OUTPUT, check_cells, check_scores, checked_eager, control, csv_file,
                     frozen, metrics, table, validate_cached)

ADAPTERS = ("lora", "inflora")
SERIES = dict(LABEL) | {a: CONTROLS[a] for a in ADAPTERS}
WHITESPACE = import_module("experiments.trace-native-ce-seed11.trace_whitespace")


def compact(order, matrix, stats):
    """Convert to points once. No frozen row is needed for the diagonal or final readout."""
    rows = [[100 * matrix[str(i + 1)][task]["score"] for task in order] for i in range(len(order))]
    immediate = [row[i] for i, row in enumerate(rows)]
    backward = [end - start for end, start in zip(rows[-1][:-1], immediate[:-1], strict=True)]
    summary = {"average": mean(rows[-1]), "immediate": mean(immediate), "bwt": mean(backward)}
    if any(not isclose(value, 100 * stats[key], abs_tol=1e-9, rel_tol=0) for key, value in summary.items()):
        raise ValueError("Scores and task stages do not agree.")
    return {"rows": rows, **summary}


def contribution_rows(order, treated, original):
    a, b = treated["rows"], original["rows"]
    rows = []
    for i, task in enumerate(order):
        instant, final = a[i][i] - b[i][i], a[-1][i] - b[-1][i]
        rows.append({"stage": i+1, "task": task, "treatment_immediate": a[i][i], "control_immediate": b[i][i],
                     "treatment_final": a[-1][i], "control_final": b[-1][i], "immediate_delta": instant,
                     "subsequent": final - instant, "final_delta": final})
    if (not isclose(mean(r["subsequent"] for r in rows[:-1]), treated["bwt"]-original["bwt"], abs_tol=1e-9)
            or rows[-1]["subsequent"] != 0.):
        raise ValueError("Per-task contrasts fail to reconstruct BWT.")
    return rows


def split_endpoint(rows):
    if len(rows) < 2 or abs(rows[-1]["subsequent"]) > 1e-9:
        raise ValueError("Expected a terminal task without subsequent training.")
    old = rows[:-1]
    immediate, bwt, endpoint = [mean(r[k] for r in old) for k in ("immediate_delta", "subsequent", "final_delta")]
    over = sum(r["final_delta"] > 1e-9 for r in old)
    under = sum(r["final_delta"] < -1e-9 for r in old)
    last = rows[-1]["final_delta"]
    total = mean(r["final_delta"] for r in rows)
    if (abs(endpoint - immediate - bwt) > 1e-9
            or abs(total - (endpoint*len(old) + last)/len(rows)) > 1e-9):
        raise ValueError("The old and final tasks do not reconstruct the terminal change.")
    return {"old_tasks": len(old), "old_immediate": immediate, "old_bwt": bwt,
            "old_final": endpoint, "new_final": last, "all_final": total,
            "improved": over, "unchanged": len(old)-over-under, "lower": under}


def write_endpoint_page(records):
    if len(records) != 16:
        raise ValueError("Missing comparisons for old tasks.")
    rows = []
    for r in records:
        digits = 2 if r["benchmark"] == "trace" else 3
        rows.append([NAMES[r["model"]] + " " + r["benchmark"].upper(), SERIES[r["treatment"]],
                     SERIES[r["baseline"]], *(f"{r[k]:+.{digits}f}" for k in
                                              ("old_immediate", "old_bwt", "old_final", "new_final", "all_final")),
                     f"{r['improved']} / {r['unchanged']} / {r['lower']}"])
    csv_file(OUTPUT / "old-tasks.csv", records)
    body = "\n\n".join([
        "# 旧任务与末任务的最终分差",
        "[主结果](overview.md) · [未舍入分差](old-tasks.csv) · [逐任务分差](pairs.csv) · [计分格式](format.md)",
        "各列为实验组减对照组，单位为百分点。Ouro 采用零控制器的同路径 eager 复测，Inkling 采用归档 eager 结果。"
        "TRACE 的旧任务为第 1–7 项，末任务为 20Minuten。CRG 的旧任务为第 1–9 项，末任务为 ab。",
        "旧任务即时差和 BWT 差相加得到旧任务最终差。最后一项没有后续训练，末任务差即该项的即时差。"
        "总分差按任务数对旧任务最终差与末任务差加权平均。最后一列统计末行旧任务得分更高、持平和更低的任务数。",
        table(["模型与基准", "实验组", "对照组", "旧任务即时差", "BWT 差", "旧任务最终差", "末任务差", "总分差",
               "旧任务高 / 平 / 低"], rows, 3)])
    (OUTPUT / "old-tasks.md").write_text(body + "\n", encoding="utf8")


def format_counts(row):
    result = {"count": 0, "correct": 0, "valid": 0}
    for cell in row.values():
        if not 0 <= cell["correct"] <= cell["format_valid"] <= cell["count"]:
            raise ValueError("Inconsistent CRG format counters.")
        for key, field in (("count", "count"), ("correct", "correct"), ("valid", "format_valid")):
            result[key] += cell[field]
    return result


def case(model, bench, arm):
    data = reference(model, bench, "lora")[0]
    if arm in ARMS:
        doc = read(OUTPUT / f"{model}-{bench}/{arm}.json")
        validate_cached(model, bench, arm, doc)
        directory = Path(recipe(model, bench, arm).run_dir)
    elif model == "ouro":
        doc = checked_eager(OUTPUT / "ouro-eager", bench, arm)
        directory = ROOT / "ouro-eager-control" / bench / arm
    else:
        _, doc = control(model, bench, arm)
        directory = Path(doc["config"]["run_dir"])
    check_cells(data, doc["matrix"])
    summary = metrics(data["order"], frozen(data), doc["matrix"])
    check_scores(summary, doc["metrics"])
    return doc["matrix"], summary, directory


def trace_format(model, arm, directory, data, samples, matrix, summary):
    # The common helper's prompt flag chooses stage-N/ instead of stage-N-depth-D/.
    short_path = model == "ouro" or arm in ARMS
    counts, adjusted = {}, {}
    for i, row in matrix.items():
        adjusted[i], counts[i] = WHITESPACE.rescore_row(directory, int(i), MODELS[model][2], row, samples,
                                                        prompt=short_path)
    stats = metrics(data["order"], frozen(data), adjusted)
    final = list(counts[str(len(data["order"]))].values())
    additional = sum(x["trimmed_correct"] - x["strict_correct"] for x in final)
    if additional < 0 or len(final) != 4:
        raise ValueError("Incorrect whitespace sensitivity panel.")
    record = {"counts": counts, "trimmed": compact(data["order"], adjusted, stats)}
    formatted = [NAMES[model], SERIES[arm], *(f"{100*v:.2f}" for v in (summary["average"], stats["average"])),
                 f"{100*(stats['average']-summary['average']):+.2f}", f"{100*summary['bwt']:+.2f}",
                 f"{100*stats['bwt']:+.2f}", sum(x["trailing_linefeed"] for x in final), additional]
    return record, formatted


def crg_format(model, arm, matrix):
    order = reference(model, "crg", "lora")[0]["order"]
    stages = {i: format_counts(row) for i, row in matrix.items()}
    diag = format_counts({t: matrix[str(i+1)][t] for i, t in enumerate(order)})
    final = stages[str(len(order))]
    if not all(x["count"] == 4000 for x in [*stages.values(), diag]):
        raise ValueError("Unexpected CRG test size.")
    stats = [f"{100 * x[key] / x['count']:.3f}" for key in ("valid", "correct") for x in (diag, final)]
    return {"stages": stages, "diagonal": diag}, [NAMES[model], SERIES[arm], *stats,
                                                   final["count"] - final["valid"], final["valid"] - final["correct"]]


def write_format_page(trace, crg):
    text = "\n\n".join([
        "# 输出格式复核",
        "[主结果](overview.md) · [每阶段计数和 TRACE 去空白矩阵](format.json) · [逐任务配对分差](pairs.csv)",
        "以下均为原始生成上的离线统计。Ouro 的 LoRA、InfLoRA 对照使用同一 eager 执行路径复测，"
        "Inkling 使用原始 eager 记录。主表的评分规则保持不变。",
        "## TRACE",
        "仅对 C-STANCE、FOMC、NumGLUE-cm、NumGLUE-ds 四个整串匹配任务去掉预测和参考答案的首尾空白。"
        "OP 仍为八任务平均，BWT 同样重算。末两列只统计末阶段这四个任务，分别为以换行结尾的输出数和额外严格匹配的题数。",
        table(["底座", "方法", "原 OP", "去空白 OP", "变化", "原 BWT", "去空白 BWT", "末尾换行", "新增匹配"], trace, 2),
        "## CRG Algorithmic",
        "每项任务均有 400 题，十任务共 4,000 题。即时统计取对角线，最终统计取末行。"
        "格式通过率和正确率均以所有题目为分母。末两列是最终阶段的题数。",
        table(["底座", "方法", "即时格式通过率", "最终格式通过率", "即时 pass@1", "最终 pass@1",
               "格式不通过", "格式通过但答错"], crg, 2)
    ])
    (OUTPUT / "format.md").write_text(text + "\n", encoding="utf8")


def main():
    results, sensitivities, pairs, tables = {}, {}, [], {b: [] for b in BENCHES}
    endpoints = []
    for model in MODELS:
        for bench in BENCHES:
            data = reference(model, bench, "lora")[0]
            key, order = f"{model}-{bench}", data["order"]
            series, sensitivities[key] = {}, {}
            if bench == "trace":
                cfg = recipe(model, bench, "wm")
                samples = {t: run.evaluation_records(cfg, Path(cfg.manifest), t, cfg.train_depth) for t in order}
            for arm in SERIES:
                matrix, summary, directory = case(model, bench, arm)
                series[arm] = compact(order, matrix, summary)
                if bench == "trace":
                    record, row = trace_format(model, arm, directory, data, samples, matrix, summary)
                else:
                    record, row = crg_format(model, arm, matrix)
                sensitivities[key][arm] = record
                tables[bench].append(row)
            for adapter in ADAPTERS:
                for arm in ("wm", "wm-" + adapter):
                    key_fields = {"model": model, "benchmark": bench, "treatment": arm, "baseline": adapter}
                    rows = contribution_rows(order, series[arm], series[adapter])
                    endpoints.append(key_fields | split_endpoint(rows))
                    pairs.extend(key_fields | row for row in rows)
            results[key] = {"order": order, "series": series}
    if len(pairs) != 144:
        raise ValueError("Missing task pairs.")
    csv_file(OUTPUT / "pairs.csv", pairs)
    run.write_json(OUTPUT / "format.json", sensitivities)
    run.write_json(OUTPUT / "trajectories.json", {"labels": SERIES, "runs": results})
    write_format_page(tables["trace"], tables["crg"])
    write_endpoint_page(endpoints)


if __name__ == "__main__":
    main()

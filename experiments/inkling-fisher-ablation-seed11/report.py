"""Render the measured Inkling score and drift tables from verified archives."""

import argparse
import csv
from importlib import import_module
from math import isclose
from statistics import mean

from looplora.deferred import _read_json
from . import results, retest, runner
from .results import LABELS, MAIN, REPORT

style = import_module("experiments.refinement-drift-seed11.report")
table, value = style.table, style.value
percent = results.COMPARE.ARCHIVE_REPORT.percent
score = results.COMPARE.display_score
TITLES = {"trace": "TRACE 官方顺序 1", "crg": "CRG Algorithmic"}
FIELDS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
ARMS = tuple(LABELS)
OLD = "../../trace-native-ce-seed11/report"


def relative(bench, arm):
    if arm == MAIN:
        return f"{OLD}/inkling-{bench}/{arm}.md"
    return f"{bench}/{arm}.md"


def trajectory(bench, arm, data):
    metrics = results.verify(bench, arm, data)
    order = data["order"]
    matrix = {"0": data["frozen_scores"]} | data["run"]["matrix"]
    rows = [[f"{k} · {task}", *[percent(matrix[str(k)][t]["score"]) for t in order]]
            for k, task in enumerate(["冻结底座", *order])]
    detail = []
    for task in order:
        x = metrics["per_task"][task]
        detail.append([task, *[percent(x[f]) for f in ("frozen", "before", "acquired", "final")],
                       percent(x["acquired"] - x["before"], signed=True),
                       percent(x["final"] - x["acquired"], signed=True)])
    labels = ["方法", "最终 OP" if bench == "trace" else "最终 pass@1", "即时分数", "净习得", "BWT", "FWT"]
    values = [LABELS[arm], *[score(metrics[f], bench, signed=i > 1) for i, f in enumerate(FIELDS)]]
    training = data["run"]["training"]
    updates = sum(x["updates"] for x in training.values())
    tokens = sum(x["tokens"] for x in training.values())
    samples = sum(x["count"] for x in data["samples"].values())
    steps = [[k, x["task"], f"{x['updates']:,}", f"{x['tokens']:,}", f"{x.get('calibration', {}).get('tokens', 0):,}",
              f"{x['mean_weighted_regularizer']:.6g}"] for k, x in sorted(training.items(), key=lambda v: int(v[0]))]
    return "\n".join([
        f"# Inkling {bench.upper()} 秩 8 结果 · {LABELS[arm]}", "",
        f"{TITLES[bench]}，种子 11。任务监督仅在第 3 轮，共 {updates:,} 次更新、{tokens:,} 个监督 token。"
        f"vLLM 0.35.0 在每个阶段生成 {samples:,} 条，复核 {len(order) * samples:,} 条预测。"
        f" [实验协议](../../README.md) · [逐项数据与摘要]({arm}.json) · [四组对照](../../../../docs/README.md#inkling-秩-8-消融)", "",
        table(labels, [values]), "",
        "## 逐阶段矩阵", "", table(["训练阶段 · 当前任务", *order], rows), "",
        "## 从学习前到训练结束", "",
        "分数为百分制。净习得为即时减学习前，后续变化为最终减即时，均以百分点计。最后一项不进入 BWT 平均。", "",
        table(["任务", "冻结", "学习前", "即时", "最终", "净习得", "后续变化"], detail), "",
        "## 训练预算", "",
        "标定列按每个任务的目标位置计数，不重复计入同一位置的六次观测。罚项是实际加入目标函数的阶段均值。", "",
        table(["阶段", "任务", "更新步", "监督 token", "标定位置", "加权罚项"], steps, left=2), ""])


def score_table(records, *, docs=False):
    rows = []
    for arm in ARMS:
        row = [LABELS[arm]]
        for b in TITLES:
            metrics = records[b][arm]["run"]["metrics"]
            average = score(metrics["average"], b)
            if docs:
                link = (f"../experiments/trace-native-ce-seed11/report/inkling-{b}/{MAIN}.md" if arm == MAIN
                        else f"../experiments/{runner.HERE.name}/report/{b}/{arm}.md")
                average = f"[{average}]({link})"
            row.extend([average, score(metrics["bwt"], b, signed=True)])
        rows.append(row)
    return table(["秩 8 的标定读出", "TRACE 最终 OP", "TRACE BWT", "CRG 最终 pass@1", "CRG BWT"], rows)


def terminal(group, arm):
    return group["arms"][arm]["profile"]["all"]["terminal"]


def drift_table(groups):
    rows = []
    for b, g in groups.items():
        for arm in ARMS:
            x = terminal(g, arm)
            delta = g["paired"]["all"].get(arm)
            rows.append([b.upper(), LABELS[arm], *[value(x[k]) for k in ("M", "R", "L3")],
                         style.interval(delta["R"]) if delta else "—",
                         f"{delta['counts']['lower']}/{len(g['order']) - 1}" if delta else "—"])
    return table(["基准", "标定", "$M$", "$R$", "$\\mathrm{KL}_3$", "Multi-depth Fisher 减该组的 $\\Delta R$ [95% 区间]",
                  "Multi-depth Fisher $R$ 较低"], rows, left=2)


def directions_table(directions):
    rows = []
    for bench in TITLES:
        last = len(runner.BASE.TASKS[bench])
        for arm in ARMS:
            record = {x["reference"]: x for x in directions if x["bench"] == bench
                      and x["arm"] == arm and int(x["stage"]) == last}
            if set(record) != {MAIN, "fisher2", "final-fisher"} or len({r["U"] for r in record.values()}) != 1:
                raise ValueError("Missing first-task measurements or inconsistent displacement.")
            rows.append([bench.upper(), LABELS[arm], f"{float(record[MAIN]['U']):.3f}",
                         *[f"{float(record[key]['alignment']):.5f}" for key in ("fisher2", "final-fisher", MAIN)]])
    return table(["基准", "训练标定", "$U$", "$a_2$", "$a_3$", "$a_{23}$"], rows, left=2)


def details(bench, group, cells):
    order = group["order"]
    rows = [r for r in cells if r["bench"] == bench and r["subset"] == "all"]
    fields = ("J", "M", "R", "L2", "L3", "I_old", "I_new")
    absolute = [[LABELS[a], *[value(terminal(group, a)[f]) for f in fields]] for a in ARMS]
    body = [f"# Inkling {bench.upper()} 的预测和细化漂移", "",
            "[总表](overview.md) · [各阶段 CSV](cells.csv) · [逐任务差值](task-differences.csv) · [区间](intervals.csv)", "",
            "所有信息量使用 $10^{-3}$ nat。诊断均读出第 2、3 轮。固定参考答案前缀，比较各组自己学完某任务与学完全部任务时的分布。"
            "旧任务等权。$I$ 表示深度与下一 token 的互信息，分别在习得和最终检查点计算。", "",
            table(["标定配置", "$J$", "$M$", "$R$", "第 2 轮 KL", "第 3 轮 KL", "习得时 $I$", "最终 $I$"], absolute), "",
            "## 配对结果", "",
            "差值为 Fisher(2,3) 减对照。逐题区间在每项任务内对相同题目成对重采样。提示聚类区间按相同提示 token 成组重采样。"
            "两者均为固定任务和训练检查点下 2,000 次重采样的 95% 百分位区间。", ""]
    paired = []
    for arm in ARMS[1:]:
        block = group["paired"]["all"][arm]
        x = block["R"]
        paired.append([LABELS[arm], style.interval(block["M"]), style.interval(x),
                       f"[{value(x['prompt_lower'], True)}, {value(x['prompt_upper'], True)}]",
                       style.interval(block["L3"])])
    body += [table(["对照", "$\\Delta M$ 与逐题区间", "$\\Delta R$ 与逐题区间",
                    "$\\Delta R$ 提示聚类区间", "末轮 KL 差与逐题区间"], paired), "",
             "## 各旧任务在末阶段的细化漂移", ""]
    final = {(r["task"], r["arm"]): float(r["R"]) for r in rows if int(r["k"]) == len(order)}
    body += [table(["任务", *LABELS.values()], [[t, *[value(final[t, a]) for a in ARMS]] for t in order[:-1]]), "",
             "## 各训练阶段的细化漂移", "",
             "列为锚点任务，行为后续训练阶段。对角线是同一分布的自比较，尚未学到的任务留空。", "",
             " · ".join(f"T{i} {t}" for i, t in enumerate(order, 1)), ""]
    for arm in ARMS:
        body += [f"### {LABELS[arm]}", "", style.matrix(rows, order, arm), ""]
    return "\n".join(body)


PAIRS = ("official_a", "official_b", "a_b")


def check_retest_row(record, info):
    order = record["order"]
    original = record["run"]["matrix"][str(len(order))]
    if info["scores"]["official"] != original:
        raise ValueError("Wrong terminal reference.")
    for key in ("official", "a", "b"):
        row = info["scores"][key]
        if (set(row) != set(order)
                or any(row[t].get(f) != original[t][f] for t in order for f in ("count", "ids_sha256"))
                or mean(x["score"] for x in row.values()) != info["averages"][key]):
            raise ValueError("Changed samples or average in repeated generation.")
    for pair in PAIRS:
        changes, totals = info["changes"][pair], info["totals"][pair]
        if (set(changes) != set(order) or any(
                r["count"] != original[t]["count"] or r["score_up"] + r["score_down"] + r["score_same"] != r["count"]
                or r["score_up"] + r["score_down"] > r["text"]
                or any(v < 0 or v > r["count"] for v in r.values()) for t, r in changes.items())
                or totals != {k: sum(r[k] for r in changes.values()) for k in changes[order[0]]}):
            raise ValueError("Invalid changes in repeated test answers.")


def replay_table(records):
    rows = []
    for b in TITLES:
        data = _read_json(REPORT / "retest" / f"{b}.json")
        proofs = data["passes"]
        if data["bench"] != b or any(proofs[k]["order"] != list(v) for k, v in retest.PASSES.items()):
            raise ValueError("Incorrect replay order.")
        checks = {a: r["run"]["artifacts"]["checkpoints"][str(len(r["order"]))]["sha256"]
                  for a, r in records[b].items()}
        retest.check_deployment(checks, {k: p["arms"] for k, p in proofs.items()})
        for a in ARMS:
            info = data["arms"][a]
            check_retest_row(records[b][a], info)
            rows.append([b.upper(), LABELS[a], *[score(info["averages"][k], b) for k in ("official", "a", "b")],
                         *[f"{info['totals'][p]['text']:,}" for p in PAIRS]])
    return table(["基准", "标定", "主评", "复测 A", "复测 B", "主评与 A 文本不同", "主评与 B 文本不同",
                  "A 与 B 文本不同"], rows, left=2)


def whitespace_table(data):
    rows = [[LABELS[a], *[percent(data[a][name][key], signed=key == "bwt")
                          for key in ("average", "bwt") for name in ("strict", "trimmed")]] for a in ARMS]
    return table(["标定", "严格 OP", "去空白 OP", "严格 BWT", "去空白 BWT"], rows)


def overview(records, groups, directions, repeats):
    lines = ["# Inkling 秩 8 的 Fisher 标定消融", "",
             "[实验协议](../README.md) · [论文](../../../paper.md#inkling-秩-8-的机制消融) · [原始精度](summary.json)"
             " · [逐阶段数据](cells.csv) · [训练和测量核验](../logs/)", "",
             "## 生成表现与完整矩阵", "",
             "点击配置名查看完整的训练阶段 × 测试任务矩阵。两条 Fisher 基线均列入主表。Multi-depth Fisher 取自末轮监督归档，Final Fisher 与另两个对照取自本批训练。"
             "前两列分数为百分制，其余三项分数为百分点。最后一列是末阶段保留的适配器状态大小，包含历史分支和适用的摘要。", ""]
    for b in TITLES:
        rows = []
        for a in ARMS:
            run = records[b][a]["run"]
            metrics = run["metrics"]
            if not isclose(100 * metrics["average"], groups[b]["arms"][a]["scores"]["A"], abs_tol=1e-9):
                raise ValueError("Report score and drift run disagree.")
            saved = run["training"][str(len(run["matrix"]))]["adapter_state_tensor_bytes"] / 2**20
            rows.append([f"[{LABELS[a]}]({relative(b, a)})",
                         *[score(metrics[f], b, signed=i > 1) for i, f in enumerate(FIELDS)], f"{saved:.2f}"])
        label = "最终 OP" if b == "trace" else "最终 pass@1"
        lines += [f"### {TITLES[b]}", "",
                  table(["配置", label, "即时", "净习得", "BWT", "FWT", "状态 MiB"], rows), ""]
    lines += ["## 最终分差分解", "",
              "下表使用 Fisher(2,3) 减对照。最终分差等于即时分差加上旧任务后续变化的贡献，单位为百分点。"
              "贡献等于 BWT 差乘 $(K-1)/K$，用未舍入值计算。", ""]
    diffs = [[b.upper(), LABELS[a], *[f"{g['differences'][a][k]:+.3f}" for k in ("A", "I", "retention", "BWT")]]
             for b, g in groups.items() for a in ARMS[1:]]
    lines += [table(["基准", "对照", "最终分差", "即时分差", "后续变化贡献", "BWT 差"], diffs, left=2), "",
              "## TRACE 对答案格式的敏感性", "",
              "沿用[既有诊断](../../trace-native-ce-seed11/report/trace-whitespace.md)，只在 C-STANCE、FOMC、"
              "NumGLUE-cm、NumGLUE-ds 上去掉预测和参考答案的首尾空白后复算。"
              "各组使用同一批生成，表 2 采用严格计分。 [各阶段计数](trace-whitespace.json)", "",
              whitespace_table(_read_json(REPORT / "trace-whitespace.json")), "",
              "## 旧任务的漂移", "",
              "表内信息量及差值的单位为 $10^{-3}$ nat。区间按题目在任务内成对重采样，最后一列按旧任务计数。"
              " [TRACE 各任务与阶段](drift-trace.md) · [CRG 各任务与阶段](drift-crg.md) · [配对区间](intervals.csv)"
              " · [逐任务剔除](task-differences.csv)", "", drift_table(groups), "",
              "![四组标定在各旧任务上的细化漂移差值](tasks.svg)", "",
              "![相同首任务权重在后续训练阶段的预测和细化漂移](first-task.svg)", "",
              "## 共享首任务锚点的位移方向", "",
              "四组使用同一首阶段权重。$U$ 是此后所有增量之和的平方范数。每列使用同一份首任务摘要，"
              "$a$ 是相对等方旋转参照的投影能量。下标为生成摘要的标定读出。"
              " [公式](../../refinement-drift-seed11/README.md#位移大小与方向的补充检查) · [全部阶段](directions.csv)", "",
              directions_table(directions), "", "## 首阶段生成复核", "",
              "各组分别与 Multi-depth Fisher 比较 24 对低秩因子和 CPU 重建的 24 个有效投影。文本与终止原因单独比较。", ""]
    checks = []
    for b in TITLES:
        for a in ARMS[1:]:
            data = records[b][a]
            counts = data["first_differences"]
            average = mean(item["score"] for item in data["run"]["matrix"]["1"].values())
            checks.append([b.upper(), LABELS[a], "一致", "一致", f"{100 * average:.3f}",
                           *[f"{sum(x[k] for x in counts.values()):,}" for k in ("count", "text", "finish_reason")]])
    lines += [table(["基准", "对照", "因子", "投影", "首阶段均分", "预测总数", "文本不同", "终止原因不同"],
                    checks, left=2), "", "[Multi-depth Fisher 首阶段的独立复测](retest/trace-first-stage.json)"
              "核对了 TRACE 全部 7,794 道题。原始首阶段检查点与三组对照的输出比较见复测记录。", "",
              "## 末阶段固定权重复测", "",
              "两个独立 vLLM 进程各评测一次，加载配置的顺序相反。每项任务的测试顺序与主评一致。"
              "分数为百分制，文本差异为条数。每次在 TRACE 生成 7,794 条，在 CRG 生成 4,000 条。"
              "各组结果采用首次正式评测分数。 [复测协议](../README.md#末阶段生成复测) · "
              "[TRACE 各任务变化](retest/trace.json) · [CRG 各任务变化](retest/crg.json)", "", repeats, ""]
    return "\n".join(lines)


def replace(source, key, block):
    start, end = f"<!-- {key} start -->", f"<!-- {key} end -->"
    if source.count(start) != 1 or source.count(end) != 1 or source.index(start) >= source.index(end):
        raise ValueError(f"Expected one ordered pair of {key} markers.")
    return source.split(start)[0] + start + "\n\n" + block.strip() + "\n\n" + end + source.split(end)[1]


def build():
    groups = _read_json(REPORT / "summary.json")["groups"]
    groups = {b: groups[b] for b in TITLES}
    records = {b: {a: results.read(b, a) for a in ARMS} for b in TITLES}
    with (REPORT / "directions.csv").open() as f:
        directions = list(csv.DictReader(f))
    with (REPORT / "cells.csv").open() as f:
        cells = list(csv.DictReader(f))
    repeats = replay_table(records)
    files = {REPORT / "overview.md": overview(records, groups, directions, repeats)}
    for b in TITLES:
        files[REPORT / f"drift-{b}.md"] = details(b, groups[b], cells)
        for a in ARMS[1:]:
            files[REPORT / b / f"{a}.md"] = trajectory(b, a, records[b][a])
    return files, records, groups, directions


def render(manuscript, check):
    files, records, groups, directions = build()
    if manuscript:
        if REPORT != runner.HERE / "report":
            raise ValueError("Use the published bundle to update paper tables.")
        paper, docs = runner.HERE.parents[1] / "paper.md", runner.HERE.parents[1] / "docs/README.md"
        text = replace(paper.read_text(), "inkling-scores", score_table(records))
        text = replace(text, "inkling-drift", drift_table(groups))
        files[paper] = replace(text, "inkling-directions", directions_table(directions))
        files[docs] = replace(docs.read_text(), "inkling-links", score_table(records, docs=True))
    for path, text in files.items():
        if check:
            if path.read_text() != text:
                raise ValueError(f"Rebuild {path}.")
        else:
            path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    render(args.manuscript, args.check)

"""Render the verified drift matrices and endpoint contrasts without training dependencies."""

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOCUS = "ours-rank8"
NAMES = {"lora": "LoRA", "o-lora": "O-LoRA", "sd-lora": "SD-LoRA", "inflora": "InfLoRA",
         "hide-prompt": "HiDe-Prompt", "coda-prompt": "CODA-Prompt",
         FOCUS: "Multi-depth Fisher 秩 8", "ours-rank32": "Multi-depth Fisher 秩 32",
         "without-fisher": "无 Fisher", "final-fisher": "Final Fisher（4）", "fisher24": "Fisher(2,4)"}
TITLE = {"ouro-trace": "Ouro TRACE", "ouro-crg": "Ouro CRG", "inkling-trace": "Inkling TRACE",
         "inkling-crg": "Inkling CRG"}
FOUR = ("without-fisher", "final-fisher", "fisher24", FOCUS)
BASELINES = tuple(arm for arm in NAMES if arm not in FOUR and arm != "ours-rank32")
POSITION = {"all": "全答案", "first": "首位置", "rest": "其余位置", "eos": "额外 EOS"}


def value(x, signed=False):
    """All displayed information quantities are 10⁻³ nats. Source CSV and JSON use nats."""
    if x is None:
        return "—"
    y = 1000 * x
    if 0 < abs(y) < .005:
        return f"{y:+.2g}" if signed else f"{y:.2g}"
    return f"{y:+.2f}" if signed else f"{y:.2f}"


def table(columns, rows, left=1):
    def row(cells):
        if len(cells) != len(columns):
            raise ValueError("Unequal table width.")
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([row(columns), row(["---"] * left + ["---:"] * (len(columns) - left)),
                      *(row(values) for values in rows)])


def matrix(rows, order, arm):
    active = {(int(r["i"]), int(r["k"])): float(r["R"]) for r in rows
              if r["arm"] == arm and r["subset"] == "all"}
    n = len(order)
    if set(active) != {(i, k) for k in range(2, n + 1) for i in range(1, k)}:
        raise ValueError("Missing lower triangle.")
    body = [[k] + ["—" if k < i else "0" if k == i else value(active[i, k])
                   for i in range(1, n + 1)] for k in range(1, n + 1)]
    return table(["训练阶段"] + [f"T{i}" for i in range(1, n + 1)], body)


def interval(entry):
    return (f"{value(entry['delta'], True)} "
            f"[{value(entry['lower'], True)}, {value(entry['upper'], True)}]")


def endpoint(group):
    terminal = "L4" if group["model"] == "ouro" else "L3"
    fields = ["J", "M", "R", terminal, "I_old", "I_new"]
    rows = []
    for arm, name in NAMES.items():
        if arm not in group["arms"]:
            continue
        data = group["arms"][arm]
        end = data["profile"]["all"]["terminal"]
        scores = data["scores"]
        precision = 3 if group["bench"] == "crg" else 2
        rows.append([name, *(value(end[f]) for f in fields), f"{scores['I']:.3f}", f"{scores['G']:.3f}",
                     f"{scores['BWT']:+.3f}", f"{scores['A']:.{precision}f}"])
    return table(["方法", "联合 J", "预测 M", "细化 R", "末轮 KL", "旧互信息", "新互信息",
                  "即时", "净习得", "BWT", "最终"], rows)


def contrasts(group):
    terminal = "L4" if group["model"] == "ouro" else "L3"
    paired = group["paired"]["all"]
    rows = []
    for arm, name in NAMES.items():
        if arm not in paired:
            continue
        data = paired[arm]
        counts = data["counts"]
        rows.append([name, interval(data["R"]), interval(data["M"]), interval(data[terminal]),
                     f"{counts['lower']}/{counts['total']}", counts["marginal_nonlower"], counts["terminal_nonlower"]])
    return table(["减去的对照", "ΔR [95%]", "ΔM [95%]", "Δ末轮 KL [95%]", "R 降低", "且 M 未降", "且末轮未降"], rows)


def baseline_table(group):
    """Keep contrasts on the same rows as their acquisition and retention differences."""
    n = len(group["order"])
    last = "L4" if group["model"] == "ouro" else "L3"
    rows = []
    for rank, block in [(8, "paired"), (32, "paired_rank32")]:
        source = group["arms"][f"ours-rank{rank}"]["scores"]
        for arm in BASELINES:
            ref = group["arms"][arm]["scores"]
            scores = [source[k] - ref[k] for k in ("I", "BWT", "A")]
            if not math.isclose(scores[2], scores[0] + (n - 1) / n * scores[1], abs_tol=1e-10):
                raise ValueError("Final score gap differs from immediate plus weighted BWT gap.")
            x = group[block]["all"][arm]
            count = x["counts"]
            if count["total"] != n - 1:
                raise ValueError("Expected all old tasks.")
            rows.append([rank, NAMES[arm], *(f"{v:+.3f}" for v in scores),
                         *(interval(x[f]) for f in ("R", "M", last)), f"{count['lower']}/{count['total']}"])
    return table(["秩", "基线", "Δ即时", "ΔBWT", "Δ最终", "ΔR [95%]", "ΔM [95%]", "Δ末轮 KL [95%]", "R 降低"],
                 rows, 2)


def baselines(groups):
    lines = ["# Multi-depth Fisher 两档秩与六种非 Fisher 基线的比较", "",
             "[各方法的绝对量与机制对照](overview.md) · [测量协议](../README.md) · [配对区间](intervals.csv) · "
             "[全部任务与阶段](cells.csv)", "",
             "以下 48 组比较都用相应秩的 Multi-depth Fisher 减本行基线。秩 8 配对在测量前设定，秩 32 配对在首批 TRACE 结果后追加。"
             "各方法的锚点来自自身轨迹，参数量、提示路由和初始习得程度可能不同。", "",
             "即时、BWT 和最终分差以百分点计，正值表示 Multi-depth Fisher 对应分数较高。"
             "即时和最终分数覆盖全部任务。BWT、细化漂移 R、平均预测漂移 M 和末轮 KL 仅覆盖有后续阶段的旧任务。"
             "最终分差等于即时分差加 $(K-1)/K$ 倍的 BWT 分差。", "",
             "后三项分布差均为 $10^{-3}$ nat，负值表示 Multi-depth Fisher 漂移较小。"
             "方括号为任务内按题配对抽样 2,000 次的 95% 分位区间，仅反映固定任务流的题目变动，未做多重比较校正。"
             "最后一列给出 R 较小的旧任务数及旧任务总数。", ""]
    for key, title in TITLE.items():
        lines += [f"## {title}", "", baseline_table(groups[key]), "",
                  f"[{title} 的各方法原始值和完整矩阵]({key}.md)", ""]
    lines += ["## 按旧任务拆分细化漂移差", "",
              "每列减去列标题所示基线，末行为各旧任务等权平均。负数表示 Multi-depth Fisher 的 R 更低。"
              "每张图采用对称对数色阶，范围由图内绝对差最大值决定。各底座读出集合不同。", ""]
    for rank in (8, 32):
        lines += [f"![秩 {rank} 的 Multi-depth Fisher 分别减去六个基线的细化漂移](baselines-r{rank}.svg)", ""]
    return "\n".join(lines)


def panel_detail(name, group, rows):
    order = group["order"]
    info = group["coverage"]
    arms = [a for a in NAMES if a in group["arms"]]
    fields = ["L2", "L3", "L4", "R24", "R3"] if group["model"] == "ouro" else ["L2", "L3"]
    lines = [f"# {TITLE[name]} 的旧任务漂移", "",
             "[跨方法汇总](overview.md) · [两个秩与六个基线](baselines.md) · "
             "[测量定义](../README.md) · [四个位置集合的全部单元](cells.csv) · "
             "[配对区间](intervals.csv)", "",
             "## 末阶段与习得阶段对比", "",
             "分布量均为 $10^{-3}$ nat。即时、净习得、BWT 和最终分数均用原评测的百分制，BWT 与净习得以百分点表示。"
             "每个方法的锚点取自其自身训练轨迹。", "", endpoint(group), "",
             "## 同题配对差", "",
             "秩 8 Multi-depth Fisher 减去各行方法。每项任务内按题配对重采样 2,000 次，任务等权。"
             "末两列为 R 降低的任务中，M 或末轮 KL 各自没有降低的任务数，两列可重叠。", "", contrasts(group), "",
             "## 按读出和答案位置拆分", "",
             "下表前三类量为逐深度 KL、细化漂移的条件分解（仅 Ouro）和按参考位置划分的细化漂移。"
             "阶段均值先在每个阶段平均旧任务，再对有旧任务的阶段取等权平均。"
             "各位置子集独立汇总有效记录，覆盖范围可能不同。TRACE 的其余位置没有 C-STANCE、FOMC，"
             "ScienceQA 只有 29 题可测额外 EOS。CRG 的其余位置没有 isomorphic_strings。"]
    if group["model"] == "ouro":
        lines.append("Ouro 满足 $R=2R_{24}/3+R_{3\\mid24}$。R3 为归并深度后的后验 KL。")
    by_arm = []
    for arm in arms:
        profile = group["arms"][arm]["profile"]
        end = profile["all"]["terminal"]
        by_arm.append([NAMES[arm], *(value(end[f]) for f in fields),
                       *(value(profile[s]["terminal"]["R"]) for s in POSITION),
                       value(profile["all"]["trajectory"]["R"])])
    lines += ["", table(["方法", *fields, *(s + " R" for s in POSITION.values()), "阶段均值 R"], by_arm), "",
              "## 各任务参考位置", "",
              "表中题数与位置只计一次，每项任务在后续多个阶段使用相同前缀。末任务无后续检查点。"
              "预算截断指参考答案超过该任务主评测的生成上限。", ""]
    coverage = [[f"T{i}", t, group["unique_prompts"][t], *(info[t][f] for f in
                 ("count", "positions", "budget", "truncated", "with_rest", "eos"))]
                for i, t in enumerate(order[:-1], 1)]
    lines += [table(["编号", "任务", "指令种数", "题数", "答案位置", "预算", "截断题数", "有后续位置", "有 EOS"], coverage, 2),
              "", "## 重复指令的敏感性", "",
              "同一指令可对应多条记录。下表比较逐条测试记录抽样与同指令成组抽样的末阶段 ΔR 区间。"
              "两者均以秩 8 Multi-depth Fisher 减去表中方法，保留原始测试记录权重，单位 $10^{-3}$ nat。", "",
              table(["对照", "按记录 ΔR [95%]", "按指令成组 ΔR [95%]"],
                    [[NAMES[arm], interval(d), interval(dict(delta=d["delta"], lower=d["prompt_lower"],
                                                          upper=d["prompt_upper"]))]
                     for arm in arms if arm != FOCUS for d in (group["paired"]["all"][arm]["R"],)]),
              "", "## 原始路由与稳定路由", "",
              "对 HiDe-Prompt 逐阶段核对原始生成路由计数。按任务刚学完与末阶段对同一指令是否选中不同提示分组。"
              "两组均使用各自阶段的共享词表残差。空组用破折号表示。", "",
              table(["任务", "题数", "切换数", "路由未变 R", "路由切换 R"],
                    [[r["task"], r["count"], r["switch"], value(r["stable_R"]), value(r["switch_R"])]
                     for r in group["arms"]["hide-prompt"]["routes"]]), "",
              "## 细化漂移与任务分数变化", "",
              "对每项旧任务，使用六种非 Fisher 基线和两档 Multi-depth Fisher（共八种配置，不含 Final Fisher）计算分布量与遗忘（即时分数减末阶段分数）的 Spearman 相关。"
              "再对每种方法跨旧任务计算同一相关。仅在排序时将分差保留至小数点后十位以避免浮点减法拆开并列值。"
              "并列值使用平均秩，任一变量恒定时不定义相关。"
              "同一任务流中的观察共享检查点，以下为描述性统计。", ""]
    for key, label in (("tasks", "任务"), ("methods", "方法")):
        data = group["association"][key]
        cols = ["R", "M", "J", "L4" if group["model"] == "ouro" else "L3"]
        lines += [table([label, *cols], [[NAMES.get(key, key),
                    *["—" if entry[f] is None else f"{entry[f]:+.3f}" for f in cols]]
                     for key, entry in data.items()]), ""]
    lines += ["## 训练阶段 × 旧任务细化漂移", "",
              "行表示当前训练阶段，列表示旧任务。对角线为同一检查点与自身的理论零值。上三角尚未习得。"
              "其余单元均为真实测量，单位 $10^{-3}$ nat。", "",
              " · ".join(f"T{i} {t}" for i, t in enumerate(order, 1)), ""]
    for arm in arms:
        lines += [f"### {NAMES[arm]}", "", matrix(rows, order, arm), ""]
    return "\n".join(lines)


def overview(data, rows):
    groups, audit = data["groups"], data["audit"]
    lines = ["# 旧任务的预测漂移和细化漂移", "",
             "[论文](../../../paper.md#49-旧任务上的预测漂移与细化漂移) · [测量协议](../README.md) · "
             "[逐单元 CSV](cells.csv) · [配对区间 CSV](intervals.csv) · [未舍入汇总](summary.json) · [核验记录](../logs/) · "
             "[逐项剔除与答题变化](sensitivity.md)", "",
             "[两个秩各自与六个基线的 48 组配对差值、即时分差、BWT 分差和最终分差](baselines.md)", "",
             "每项旧任务使用该方法学完该任务的检查点作为锚点，比较末阶段的全词表预测。"
             "下列分布量均为千分之一 nat，CSV 与 JSON 使用 nat。$J=M+R$，其中 $M$ 是深度平均预测的 KL，"
             "$R$ 是给定候选 token 的深度后验 KL 在旧预测下的期望。末轮 KL 单独计量。"
             "旧、新互信息衡量各自模型内深度与词表预测的依赖。", "",
             "每个前缀采用真实参考答案之前的 token。先平均同一题的参考位置，再平均题，最后等权平均旧任务。"
             "TRACE 的 7 项旧任务共 7,594 题，CRG 的 9 项旧任务共 3,600 题。"
             "首位置、其余位置和 EOS 的单独结果及样本覆盖见各分表。", "",
             " · ".join(f"[{TITLE[g]} 的全部矩阵]({g}.md)" for g in TITLE), "",
             "本报告的分表来自本批 38 条轨迹。读出总图和遗忘散点图还合并了"
             "[Inkling 的 6 条独立轨迹](../../inkling-fisher-ablation-seed11/report/overview.md)，"
             "两条 Fisher 基线在四个设置下均可对照。图中的 MDF 表示 Multi-depth Fisher。", "",
             "![各方法的细化漂移、平均预测漂移与末轮 KL](readouts.svg)", "",
             "即时和最终分数使用原测试的 0–100 量纲，净习得和 BWT 使用百分点。"
             "即时、净习得及最终分数覆盖全部任务，BWT 和漂移只覆盖存在后续阶段的任务。"
             "每套实验的校准方式与参数量可能不同。不同底座的读出集合和词表不同。", ""]
    for key, title in TITLE.items():
        group = groups[key]
        lines += [f"## {title}", "", endpoint(group), "",
                  f"[{title} 的逐任务漂移矩阵、逐读出 KL、位置子集、路由变化和分数相关]({key}.md)", ""]
    lines += ["## 秩 8 Multi-depth Fisher 与所有对照的差值", "",
              "各项均用秩 8 Multi-depth Fisher 减去表中方法。方括号表示 2,000 次任务内按题配对重采样的 95% 分位区间。"
              "区间反映固定任务流的题目变动，不包括训练和顺序的不确定性，未对多重比较校正。"
              "最后两列均以 R 降低的任务为范围，分别统计 M、末轮 KL 没有降低的项数。", ""]
    for name, title in TITLE.items():
        lines += [f"### {title} 的配对差值", "", contrasts(groups[name]), ""]
    lines += ["## Ouro 的秩 8 机制对照", "",
              "下图按旧任务给出细化漂移的差值。括号内的深度只用于标定，所有行均以第 2、3、4 轮测量。", "",
              "![秩 8 Multi-depth Fisher 相对不同对照的各任务细化漂移差](tasks.svg)", "",
              "第三轮对其余两个读出的相对支持度可由归并后的后验 KL 单独计量。"
              "下表满足 $R=2R_{24}/3+R_{3\\mid24}$。", ""]
    conditions, shared = [], []
    for name in ("ouro-trace", "ouro-crg"):
        group = groups[name]
        for a in FOUR:
            end = group["arms"][a]["profile"]["all"]["terminal"]
            conditions.append([TITLE[name], NAMES[a], value(end["R"]), value(2 / 3 * end["R24"]), value(end["R3"]),
                               *(value(end[k]) for k in ("L2", "L3", "L4"))])
            first = next(row for row in rows if row["model"] + "-" + row["bench"] == name
                         and int(row["i"]) == 1 and int(row["k"]) == len(group["order"])
                         and row["arm"] == a and row["subset"] == "all")
            shared.append([TITLE[name], first["task"], NAMES[a], *(value(float(first[f])) for f in ("M", "R", "L4")),
                           f"{float(first['acquired']):.2f}", f"{float(first['score']):.2f}"])
    lines += [table(["基准", "训练配方", "R", "2/3 × R24", "R3", "KL₂", "KL₃", "KL₄"], conditions, 2), "",
              "## 从同一个首阶段出发", "",
              "同一基准内四个秩 8 配方的首阶段权重相同。本测量还核对了全部首任务参考位置的多读出隐状态摘要。"
              "原始 vLLM 行为分数来自独立生成，首阶段重复计量见[论文 §5](../../../paper.md#5-实验范围与重复计量)。", "",
              table(["基准", "首任务", "训练配方", "M", "R", "末轮 KL", "即时分数", "末阶段分数"], shared, 3), "",
              "![Ouro 同一首任务锚点的预测和细化漂移随阶段变化](first-task.svg)", "",
              "[首任务位移在三份 Fisher 摘要上的交叉测量](directions.md)使用同一批检查点，按输入方向随机旋转的解析期望归一化。", "",
              "## 分布变化与生成分数", "",
              "图中每个点代表一个方法在一套任务流上的旧任务宏平均。横轴为细化漂移，纵轴为即时分数减末阶段分数，"
              "即负 BWT。漂移量不区分有利更新和不利更新。图旁列出同一批旧任务的即时分数。", "",
              "本报告的分表来自本批 38 条轨迹。读出总图和遗忘散点图还合并了"
             "[Inkling 的 6 条独立轨迹](../../inkling-fisher-ablation-seed11/report/overview.md)，"
             "两条 Fisher 基线在四个设置下均可对照。图中的 MDF 表示 Multi-depth Fisher。", "",
             "![各方法的细化漂移与遗忘](forgetting.svg)", "",
              "## 数据核验", ""]
    check_rows = [[TITLE[g], a["trajectories"], a["checkpoints"], a["cells"], f"{a['question_pairs']:,}",
                   f"{a['all_positions'] - a['eos']:,}", f"{a['eos']:,}", f"{a['max_error']:.2e}",
                   f"{a['max_group_error']:.2e}" if g.startswith("ouro") else "—"]
                  for g in TITLE for a in (audit[g],)]
    lines += [table(["设置", "轨迹", "检查点", "配对", "逐题配对", "正文位置", "额外 EOS", "联合误差", "归并误差"],
                    check_rows), "",
              "误差均为逐位置最大绝对误差，单位 nat。逐题配对计数包含不同阶段和方法对同一题的重复测量。"
              "预检把加速读出与逐深度独立原生前向逐元素比较，另以相同检查点重复计算。"
              "每个阶段对均核验样本、输入、检查点摘要以及逐位置 KL 非负性和链式法则。", ""]
    return "\n".join(lines)


def render(directory):
    data = json.loads((directory / "summary.json").read_bytes())
    with (directory / "cells.csv").open(encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    for key, group in data["groups"].items():
        selected = [r for r in rows if f"{r['model']}-{r['bench']}" == key]
        (directory / f"{key}.md").write_text(panel_detail(key, group, selected), encoding="utf8")
    if set(data["groups"]) == set(TITLE):
        (directory / "baselines.md").write_text(baselines(data["groups"]), encoding="utf8")
        (directory / "overview.md").write_text(overview(data, rows), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE / "report")
    render(parser.parse_args().directory)

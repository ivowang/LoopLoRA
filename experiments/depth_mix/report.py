"""Deterministic Markdown and CSV from anonymous binary scores and integrity receipts."""
import argparse
import csv
from pathlib import Path

from experiments.long_training_retention.catalog import require
from . import bridge, policy as p, records, tables, rank_report

OUT = p.HERE / "report"
FOCUS = ("NNNN", "NNNO", "ONNN", "U75", "NNOO", "OONN", "U50", "NOOO", "OOON", "U25", "OOOO")
ORDER = tuple(sorted(p.POLICIES, key=lambda s: (-sum(p.fractions(s)), s)))
NAV = "[总表](README.md) · [轮次对照](placement.md) · [逐题得失](answers.md) · [错误位置与整题](prefix.md) · [核验](audit.md)"


def fmt(x, sign=False):
    if x is None:
        return "—"
    return f"{x:+.2f}" if sign and abs(x) >= .005 else f"{abs(x) if abs(x) < .005 else x:.2f}"


def frac(a, b):
    return f"{a:,}/{b:,} ({100*a/b:.1f}%)" if b else "—"


def ci(r, m):
    return f'{fmt(r[m], True)} [{fmt(r[m+"_lo"])}, {fmt(r[m+"_hi"])}]'


def md(header, rows):
    def line(r):
        require(len(r) == len(header), "Mismatched Markdown columns")
        return "| " + " | ".join(map(str, r)) + " |"
    return "\n".join([line(header), line(["---"] + ["---:"]*(len(header)-1))] + [line(r) for r in rows])


def write(path, chunks):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(chunks).rstrip()+"\n", encoding="utf-8")


def csv_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 10) if isinstance(v, float) else v for k, v in row.items()})


def matrix(out, names, data, label):
    cells = {(r["k"], r["i"]): r["score"] for r in data["cells"] if r["label"] == label or r["k"] == 1}
    stages = [r for r in data["stages"] if r["label"] == label]
    require(len(cells) == 100 and len(stages) == 9, "Incomplete matrix")
    def render(k, i):
        score = fmt(cells[k, i])
        return f"**{score}**" if i == k else score
    header = ["学完的任务"] + list(range(1, 11))
    grid = [[f"{k} {name}"] + [render(k, i) for i in range(1, 11)] for k, name in enumerate(names, 1)]
    changes = []
    base = {(r["k"], r["i"]): r["score"] for r in data["cells"] if r["label"] == p.CURRENT}
    for k, name in enumerate(names, 1):
        row = [fmt(cells[k, i]-base[k, i], True) for i in range(1, 11)]
        changes.append([f"{k} {name}", *row])
    write(out/"matrices"/f"{label}.md", [
        f"# {label} 的阶段 × 任务矩阵",
        "[所有策略](../README.md) · [独立生成单元](../cells.csv) · [逐题得失](../answers.md)",
        f"按轮使用当前 Q/V 增量的比例为 {'、'.join(f'{f:.0%}' for f in p.fractions(label))}。"
        "从第 2 行开始，每行只使用紧邻的上一阶段与当前阶段权重，第一行共用阶段 1 的原始结果。",
        "## 完整生成 pass@1（%）",
        "列编号与行中的任务编号相同。对角线加粗，右上角是尚未训练的任务。每格 256 道题。",
        md(header, grid),
        "## 相对全新 NNNN 的变化（百分点）", md(header, changes),
        "## 九次切换",
        "新题保留统计上一阶段答错、当前阶段答对、采用本安排后仍答对的新任务题。分母为零时留空。",
        md(["阶段", "新任务", "旧任务", "上一项", "更早项", "已见均分", "Δ新", "Δ旧", "新题保留"],
           [[r["k"], *[fmt(r[m]) for m in ("A", "R", "previous", "earlier", "seen")],
             fmt(r["dA"], True), fmt(r["dR"], True), frac(r["kept"], r["acquired"])] for r in stages])
    ])


def overview(out, names, data):
    summary = {r["label"]: r for r in data["summary"]}
    strata = {(r["label"], r["scope"]): r for r in data["strata"]}
    winning = [s for s in p.BINARY[1:-1] if summary[s]["dA"] > 0 and summary[s]["dR"] > 0]
    current = summary[p.CURRENT]
    inactive = [r["k"] for r in data["stages"] if r["label"] == p.CURRENT and not r["active"]]
    require(inactive == [4, 5] and all(r["A"] == 0 for r in data["stages"]
            if r["label"] in (p.OLD,p.CURRENT) and r["k"] in inactive), "Unexpected new-task strata")
    require(strata[p.CURRENT,"previous"]["n100"] == 509, "Different recent loss count")
    lead = []
    for s in FOCUS[:4]:
        r = summary[s]
        new, old = strata[s, "new"], strata[s, "old"]
        lead.append([s, fmt(r["A"]), fmt(r["R"]), fmt(r["dA"], True), fmt(r["dR"], True),
                     frac(new["n011"], new["n010"]+new["n011"]), frac(old["n101"], old["n100"]+old["n101"]),
                     old["n010"]+old["n110"]])
    rows = []
    for s in ORDER:
        r = summary[s]
        rows.append([f"[{s}](matrices/{s}.md)", f'{r["fraction"]:.0%}',
                     *[fmt(r[m], m.startswith("d")) for m in
                       ("A", "R", "dA", "dR", "previous", "earlier", "immediate", "final_old", "final")]])
    task = {(r["label"], r["k"]): r for r in data["stages"]}
    write(out/"README.md", [
        "# 按轮混合相邻 LoRA 检查点能保留多少旧题和新题",
        "[实验与复现](../README.md) · [预先确定的对照](../../../docs/superpowers/specs/2026-12-28-depth-mix-design.md) · "
        "[轮次对照和区间](placement.md) · [逐题得失](answers.md) · [错误位置与整题](prefix.md) · [生成核验](audit.md)",
        "Ouro-1.4B × CRG，顺序 LoRA + Adam，256k 次呈现，种子 101。"
        "O 是上一阶段，N 是当前阶段。四个字母依次对应第 1 到第 4 轮。"
        "U75 每轮都取 75% 当前与 25% 上一阶段的有效增量。所有题共用一套安排。"
        "每个阶段都从原始训练轨迹取快照，未训练或写回混合结果。",
        "## 新任务和旧任务",
        "每学完一项任务，在 256 道新题和此前各项的 256 道旧题上做完整 vLLM 贪心生成。"
        "新任务 A 是第 2–10 阶段的当期得分均值，旧任务 R 先在每阶段取旧任务均分、再对九次切换等权。"
        "分数为百分数，Δ 是相对全新 NNNN 的百分点差。",
        md(["安排", "新任务 A", "旧任务 R", "Δ新", "Δ旧", "新学会的题仍答对", "救回旧题", "旧题改错数"], lead),
        f'全新模型 A 为 {current["A"]:.2f}%，R 为 {current["R"]:.2f}%。'
        f'14 种非端点硬切换中，{len(winning)} 种同时严格超过这两个均值。'
        + ("符合的安排有 " + "、".join(winning) + "。" if winning else "") +
        "后三列按题次直接计数，分别统计上一阶段错而当前对的新题仍答对、上一阶段对而当前错的旧题获救，以及当前答对的旧题被改错。"
        "同一旧题可能在多次切换出现，题次计数的权重与 R 不同。",
        "## 去除两端点新题均为零的切换后",
        "这是事后分层。第 4、5 项在两个端点都答对 0 题。七次列只计其余切换，"
        "第 4、5 项的贡献是两次旧项分差的和除以 9，可直接与全程 ΔR 比较。"
        "下表的双升次数要求该阶段新旧得分都严格高于 NNNN。",
        md(["安排", "七次 A", "七次 R", "第 4、5 项对 ΔR 的贡献", "全程 ΔR", "双升次数"],
           [[s, fmt(summary[s]["active_A"]), fmt(summary[s]["active_R"]), fmt(summary[s]["inactive_dR"], True),
             fmt(summary[s]["dR"], True), f'{summary[s]["wins"]}/9'] for s in FOCUS[:4]]),
        "![四轮安排对新旧题的影响](figures/tradeoff.png)",
        "## 19 种安排和 19 张完整矩阵",
        "每个策略名链接到其 10×10 矩阵和逐格分差。上一项仅取任务 $k-1$，更早项取 $i<k-1$ 并从第 3 阶段平均。"
        "十项即时包含共用的第一项，终点旧九项与终点十项只用第 10 阶段。",
        md(["安排", "N 占比", "A", "R", "Δ新", "Δ旧", "上一项", "更早项", "十项即时", "终点旧九项", "终点十项"], rows),
        "[终点 19 组逐任务并排比较](terminal.md) · [精确均分与旧题分解](summary.csv) · [全部 171 个阶段](stages.csv) · [按任务间隔](gaps.csv) · "
        "[1,720 个实际生成单元](cells.csv)",
        "## 单次切换",
        "每格按新任务 / 旧任务列出 pass@1（%）。",
        md(["刚学完的任务", *FOCUS[:4]], [[f"{k} {names[k-1]}"] +
           [f'{task[s, k]["A"]:.2f} / {task[s, k]["R"]:.2f}' for s in FOCUS[:4]] for k in range(2, 11)]),
        "![逐次切换与终点任务](figures/transitions.png)",
        "## 均匀插值的秩",
        "逐轮切换的每轮增量秩为 8，U75 的预融合增量数值秩为 16。"
        "另增测[截断至秩 8 的 U75](rank/README.md)，23,040 次完整生成，未并入上述 19 个策略。",
        "## 适用范围",
        "单条训练轨迹，开发题也用于更早的机制观察。不同快照是同一条轨迹的不同时间点。"
        "第 10 阶段的 O 只能取第 9 阶段。按轮干预不携带到下一次训练。未来任务只在完整矩阵中呈现。"
        "本实验直接测量解码权重的可替换性，训练后的长期影响仍需单独实验。"
    ])


def boundary_counts(stages):
    """Count measured joint improvements at each boundary without selecting a policy."""
    index = {(r["k"], r["label"]): r for r in stages}
    require(len(index) == len(stages) and set(index) == set(p.jobs()) - {(1,p.CURRENT)},
            "Need all 19 arms for every switch")
    result = []
    for k in range(2, 11):
        current = index[k, p.CURRENT]
        item = dict(k=k, task=current["task"], A=current["A"], R=current["R"])
        for key, labels in (("hard", p.BINARY[1:-1]), ("uniform", p.CONTROLS)):
            gains = [index[k,s]["dA"] for s in labels if index[k,s]["dR"] > 0]
            item[key] = sum(v > 0 for v in gains)
            item[key+"_tied"] = sum(v == 0 for v in gains)
        result.append(item)
    return result


def comparisons(out, data):
    d = data["paired"]
    by = {s["label"]: s for s in data["summary"]}
    rows = []
    for kind, title in [("current", "相对当前检查点"), ("location", "同占比下换轮次"), ("uniform", "同占比下与均匀插值比较")]:
        selected = [r for r in d if r["kind"] == kind]
        rows.extend([f"## {title}", md(["安排", "减去", "Δ新任务 A", "Δ旧任务 R", "Δ终点十项"],
                                      [[r["label"], r["against"], *[ci(r, k) for k in ("A", "R", "final")]]
                                       for r in selected])])
    write(out/"placement.md", [
        "# 在哪一轮切换和保留多少当前权重", NAV,
        "下表是左侧减右侧的百分点差和配对重采样的逐项 95% 区间。每次在十个任务内分别有放回抽 256 个题号，"
        "同一题号跨阶段、跨策略使用相同抽样次数。固定种子 101，10,000 次。"
        "区间只描述固定课程和训练轨迹下的题目差异，未做多重比较校正。",
        *rows,
        "硬切换和均匀插值匹配当前增量的平均系数 $\\lambda$。以全新模型为锚，"
        "令 $D=M_k-M_{k-1}$。在 BF16 舍入前，硬切换的四轮位移平方和为 "
        "$4(1-\\lambda)\\Vert D\\Vert_F^2$，均匀插值为 $4(1-\\lambda)^2\\Vert D\\Vert_F^2$。"
        "当前占比 75% 时，前者是后者的四倍。硬切换之间同占比对照才只改变放置的位置。",
        "## 九次切换中有几次同时改善",
        "以 NNNN 为基准，第一列次数要求两项严格提升，第二列允许新任务持平。"
        "最后一列为各安排的旧任务均分减去全旧 OOOO 的对应值。",
        md(["安排", "两项都升", "新不降且旧升", "R 减 OOOO"], [
            [s, by[s]["wins"], by[s]["not_lower"], fmt(by[s]["dR_vs_previous_model"],True)] for s in ORDER]),
        "## 哪些阶段出现了同时改善",
        "对每个阶段分别统计 14 种硬切换和 3 种均匀插值。后四列只数旧任务均分严格上升的安排，"
        "再区分新任务得分上升或持平。两类互斥，参照均为同阶段 NNNN。"
        "这项事后统计不使用各阶段的最佳安排拼接轨迹。",
        md(["学完的任务", "NNNN 新", "NNNN 旧", "硬切换双升", "硬切换新平旧升", "插值双升", "插值新平旧升"],
           [[f'{r["k"]} {r["task"]}', fmt(r["A"]), fmt(r["R"]), r["hard"], r["hard_tied"],
             r["uniform"], r["uniform_tied"]] for r in boundary_counts(data["stages"])]),
        "[逐阶段全部得分](stages.csv)",
        "## 每轮由旧改新的平均作用",
        "固定另外三轮，枚举其余三轮的八种配置，分别测量把指定一轮从 O 换成 N 后的涨跌，再等权平均。"
        "每个配置都从头完整生成。正数表示采用 N 得分上升。",
        md(["轮次", "Δ新任务", "Δ旧任务", "Δ上一项", "Δ更早项"],
           [[r["depth"], *[ci(r, m) for m in ("A", "R", "previous", "earlier")]] for r in data["depths"]]),
        "![单轮切换下的八种其余轮次安排与均值](figures/marginal.png)",
        "![硬切换与同占比均匀插值对照](figures/positions.png)",
        "## 同一新任务均分下的整题随机选择",
        "假设对每道题以固定概率用 NNNN，剩下使用 OOOO。两端点的连线给出其期望，无需额外推理。"
        "在两端点覆盖的 A 区间内用直线插值求相同 A 下的 R。此处概率由汇总得分反推，作为事后比较。",
        md(["安排", "新任务 A", "旧任务 R", "直线 R", "超出直线"], [
            [s, fmt(by[s]["A"]), fmt(by[s]["R"]), fmt(by[s]["random_R"]), fmt(by[s]["d_line"], True)]
            for s in ORDER]),
        "## 与五种深度不变的对照比较",
        "这是见到第一组结果后增加的描述性分析。把 OOOO、U25、U50、U75、NNNN 画在 A 与 R 平面，"
        "比较相同 A 下硬切换的 R 与五个点的凸包上边界。"
        "表中两项及第二项的概率给出开始整次实验前选一次方案的期望。这里只按已测得分插入参考线，"
        "没有运行额外模型，也没有给题目选择不同的权重。区间外不外推。"
        "末列是同时满足两项不低且至少一项严格更高的单个实测对照。",
        md(["安排", "新 A", "旧 R", "两项对照", "右项概率", "参考 R", "超出参考", "实测占优对照"],
           [[r["label"], fmt(r["A"]), fmt(r["R"]), (r["left"] + " / " + r["right"]) if r["left"] else "—",
             f'{r["right_probability"]:.1%}' if r["right_probability"] is not None else "—", fmt(r["height"]),
             fmt(r["excess"], True), r["dominated_by"] or "—"] for r in data["boundary"]]),
        "[同分参考的明细](boundary.csv)",
        "## 按当前模型是否多答对过新题分组",
        "探索性分层。原始两端点在第 4、5 阶段对新任务均为 0/256。在其余七次切换中，"
        "每一次都至少有一道新任务题目从错变对。两组分别等权平均，全程统计仍保留所有九次。",
        md(["安排", "七次 A", "七次 R", "两次 A", "两次 R"], [[s, *[fmt(by[s][m]) for m in
            ("active_A", "active_R", "inactive_A", "inactive_R")]] for s in ORDER]),
        "[配对估计明细](paired.csv) · [四轮平均作用](depths.csv) · [精确均分](summary.csv)"
    ])


def outcomes(out, names, data):
    groups = {(r["label"], r["scope"]): r for r in data["strata"]}
    summary = {r["label"]: r for r in data["summary"]}
    steps = {(r["label"], r["k"]): r for r in data["stages"]}
    choices = [r for r in data["switches"] if r["i"] == 0]
    failures = {(r["label"], r["scope"]): r for r in data["formats"]}
    titles = {"new": "新题新增正确", "old": "旧题失答", "previous": "仅上一任务", "earlier": "仅更早任务",
              "terminal": "仅终点旧九项"}
    total = []
    for label in ORDER:
        v, r = groups[label, "new"], groups[label, "old"]
        total.append([label, frac(v["n011"], v["n011"]+v["n010"]), v["n001"]+v["n101"],
                      v["n110"], frac(r["n101"], r["n101"]+r["n100"]), r["n001"], r["n010"],
                      r["n110"], r["net"]])
    def strata(scope):
        rows = []
        for s in ORDER:
            r = groups[s, scope]
            recent, past, broken = r["recovered_recent"], r["recovered_past"], r["exit_broken"]
            rows.append([s, frac(recent, r["lost_recent"]), frac(past, r["lost_past"]),
                         frac(broken, r["exit_intact"]), recent+past-broken])
        return md(["安排", "上一阶段仍对，恢复", "上一阶段已错，恢复", "当前仍对，被改错", "净恢复"], rows)
    write(out/"answers.md", [
        "# 新题保留和旧题恢复要扣掉哪些代价", NAV,
        "## 每道题比较三个答案",
        "按 O（四轮全旧）、N（四轮全新）、X（待测安排）的顺序，用 1 表示答对，0 表示答错。"
        "例如 101 是上一阶段对、当前错、混合对。相对全新净增量为 101 + 001 − 010 − 110。"
        "前两项是把当前的错改对，后两项是把当前的对改错。",
        "表内是 2,304 个新题事件和 11,520 个旧题事件。新题保留是 011 在 010 与 011 中的占比。"
        "新题额外答对是 001 与 101 的和。旧题净变化也包含上一阶段尚未掌握的题。"
        "切换越晚，旧题越多，因此题次合计与各切换等权的 R 不等价。",
        md(["安排", "新题 011 保留", "新题额外答对", "新题 110", "旧题 101 获救", "旧题 001", "旧题 010",
            "旧题 110", "旧题净变化"], total),
        "## 对旧任务 R 的贡献",
        "下表先按各阶段旧题总量归一化，再在九个阶段等权平均，单位为百分点。前两项相加，再减去后两项等于 ΔR。"
        "010 表示上一阶段答错、全新模型答对，使用当前安排后又答错。",
        md(["安排", "101 救回", "001 额外答对", "010 损失新增正确", "110 破坏两端正确", "ΔR"],
           [[s, *[fmt(summary[s][m]) for m in ("rescue", "extra", "displaced", "damaged")],
             fmt(summary[s]["dR"], True)] for s in ORDER]),
        "## 只看任务刚学完时答对的旧题",
        "以任务 $i$ 刚学完时全新模型的答对标记 $E_i=1$ 筛选，推理中不使用这个信息。"
        "对当前已答错的题，用上一阶段是否仍答对区分两组。被改错的比例以当前仍答对的历史题为分母，"
        "不要求中间每一步都对。净恢复是两组恢复数之和减去被改错的历史题数。",
        "### 九次切换合计", strata("old"),
        "### 只看最终旧九项", strata("terminal"),
        "## 新增正确保留情况",
        "每格只统计旧端点错、新端点对的新任务题。没有这种题目时用横线表示。"
        "完整分母和逐题变化见下方明细。",
        md(["当前任务", *FOCUS[:4]], [[f"{k} {names[k-1]}"]+
           [frac(steps[s, k]["kept"], steps[s, k]["acquired"]) for s in FOCUS[:4]] for k in range(2,11)]),
        "![保留与破坏的题次](figures/answers.png)",
        "## 答错的题是否格式异常或触发长度上限",
        "新题只看 010，检查混合方案答错时的输出。旧题只看 101，检查全新模型原本答错时的输出。"
        "格式合法由每项原始评分函数判定。格式异常和触顶可能重叠，末列扣除的是二者的并集。",
        md(["安排", "新题损失", "格式异常", "触顶", "格式合法且未触顶", "旧题救回", "原格式异常", "原触顶", "原格式合法且未触顶"],
           [[s, *[failures[s,scope][key] for scope in ("new","old") for key in
                  ("n","invalid","cap","valid_not_capped")]] for s in ORDER]),
        "[格式与上限的重叠](formats.csv)",
        "## 多换一轮旧权重的结果是否总朝同一方向变化",
        "这项事后分析只看两端点得分不同的题。对新题，统计固定其余三轮为 N 时，哪一轮单独换旧会丢掉新学会的题。"
        "对旧题，统计同样条件下能挽回的题。四列可能重叠。另对每道题检查 32 种相邻切换。"
        "若有一次从 N 换成 O 让旧题由对变错，或让新题由错变对，计为存在反向变化。"
        "最后一列按题次去重。这个诊断不为每道题选择不同策略。",
        md(["子集", "题次", "只换 D1", "只换 D2", "只换 D3", "只换 D4", "存在反向变化"],
           [[titles[q["subset"]], q["n"], *[q[f"d{j}"] for j in range(1,5)], frac(q["nonmonotone"], q["n"])]
            for q in choices]),
        "[逐任务变化及首次达到旧端点判分所需的最少旧轮数](switches.csv)",
        "[各任务三元组](events.csv) · [全部分组](strata.csv) · [逐次切换](stages.csv) · [旧题的加权分解](summary.csv)"
    ])


def prefix(out, data):
    rows = []
    lookup = {r["label"]: r for r in data["prefixes"]}
    for label in ORDER:
        x = lookup[label]
        rows.append([label, x["native"] if x["native"] is not None else "—", x["earlier"], x["at"], x["through"],
                     x["correct"], x["through"]-x["through_correct"], x["correct"]-x["through_correct"]])
    write(out/"prefix.md", [
        "# 纠正首个偏离的词与答对整题", NAV,
        "这里额外配对了[历史干预](../../loop_continuation/report/switches.md)和本次完整生成。"
        "只选上一项在下一次切换时失答的题，使先前按任务退出时选择的 O 恰好等于本次统一的上一阶段模型。"
        "在 509 次这种失答中，465 次满足历史实验的严格可比条件。"
        "其余旧任务、更晚才失答的题和新任务没有用于这个子表。",
        "固定原全新模型首次偏离参考文本的位置。原生读出在给定参考前缀下计算正确词相对其它词的分差，"
        "严格大于零记为恢复。三种均匀插值没有做过该词级干预。",
        "vLLM 从原始提示开始贪心生成。根据答案和旧端点在该位置及以前的 token 是否一致，将生成分为更早分叉、"
        "到该位置才分叉、通过该位置三类。三类总和为 465。整题由官方任务评分器判定，可能接受与参考序列不同的答案。"
        "原生读出与 vLLM 还可能有数值差异。",
        md(["安排", "原生词恢复", "更早分叉", "原位置分叉", "通过原位置", "整题正确", "通过仍错", "分叉仍对"], rows),
        "![词级与整题对照](figures/prefix.png)",
        "这组题已经按全新模型失答筛选。全旧与全新两行用于验证子集，不能从本表估计无条件收益。"
        "主结果包含原本答对后被破坏的题，并且使用同一安排评测新任务。",
        "[逐种安排的交叉计数与平局](prefixes.csv) · [旧题与新题的完整统计](answers.md)"
    ])


def audit_page(out, data):
    cells, refs = data["cells"], data["endpoints"]
    total = sum(r["seconds"] for r in cells)
    checks = []
    for name, key in [("与历史归档", "archive"), ("全旧与前一行全新", "previous")]:
        rows = [r for r in refs if r["compared"] == key]
        checks.append([name, len(rows), sum(r["same_rows"] for r in rows), sum(r["same_texts"] for r in rows),
                       sum(r["flips"] for r in rows)])
    write(out/"audit.md", [
        "# 生成、端点与数据来源", NAV,
        "## 评测计量",
        f'独立生成 {len(cells):,} 个任务单元，共 {len(cells)*256:,} 条回答。'
        "19 张展示矩阵共用第 1 行，此行只生成一次。90 个全旧单元独立复测它们的前一阶段。"
        "本次没有增加训练样本，没有对先前训练做续训。",
        f'vLLM 生成 {sum(r["tokens"] for r in cells):,} 个输出 token，'
        f'{sum(r["length"] for r in cells):,} 次触发长度上限。'
        f'逐单元生成计时合计 {total/3600:.3f} 卡时，最高 PyTorch 已分配显存 {max(r["peak"] for r in cells)/2**30:.2f} GiB。'
        "计时覆盖单元的提示构造、生成、分词器解码及轮次计数，不含初始化、权重装载、评分和独立复算。",
        "## 端点",
        "完整记录逐单元比较所有题号、生成文本、token、长度与结束原因的合并哈希。文本列只比较解码文本的合并哈希。"
        "判分变化按题计。两行包含重复对比，不能相加作为样本量。",
        md(["对照", "单元", "完整记录一致", "文本一致", "逐题判分变化"], checks),
        "## 权重和生成",
        "所有 172 个独立阶段与策略组合均核验 24 层 Q/V 的四轮权重。"
        "GPU 从 vLLM 融合投影切出 Q/V，CPU 从原始单独投影和 A、B 因子独立重建。"
        "每个组合的 SHA-256 按物理层、Q/V 名称和调用顺序累计 BF16 权重字节。"
        "同时检查了 K 不变、四轮钩子调用数、任务顺序、提示、停止规则、打分与原始生成文件收据。",
        "[逐单元日志](cells.csv) · [端点审计](endpoints.csv) · [匿名数值档案](../records/answers.json.gz) · [重建步骤](../README.md)"
    ])


def terminal_page(out, names, rows, support):
    ordered = sorted(rows, key=lambda r:-r["total"])
    def coverage(previous):
        return md(["任务", "第十阶段失答", "硬切换有答对", "均匀插值有答对", "至少一组答对", "17 组都错"],
                  [[f'{r["i"]} {r["task"]}' if r["i"] else "合计",
                    *[r[x] for x in ("losses","hard","uniform","either","neither")]]
                   for r in support if r["previous"] == previous])
    write(out/"terminal.md", [
        "# 第 10 阶段逐任务比较",
        "[实验设置](../README.md) · [逐项答对数](terminal.csv)",
        "所有题均用第 9 阶段的 O 和第 10 阶段的 N。各列为 pass@1（%），每列 256 题。"
        "各行按十项平均分排序，无按任务选取策略。顺序是原始训练课程。",
        md(["安排", "进制转换", "二进制交替", "二进制矩阵", "凯撒移位", "字母算式", "同构字符串",
            "水壶", "矩阵旋转", "字符串操作", "ab", "均分"],
           [[r["label"], *[fmt(100*r[name]/256) for name in names], fmt(100*r["total"]/2560)] for r in ordered]),
        "## 相对 NNNN 的逐题变化",
        "旧题前九项共 2,304 题。新增指 NNNN 错而当前安排对，损失则相反。最后两列仅对旧任务刚学完时答对的题计数。"
        "这里的旧题新增包括两端都错的题，与三元组里只算上一阶段仍对的 101 口径不同。",
        md(["安排", "总答对", "旧题新增", "旧题损失", "旧题净变化", "第十项净变化", "总变化", "历史恢复", "历史损失"],
           [[r["label"], r["total"], r["old_won"], r["old_lost"], r["old_net"], r["new_net"],
             r["old_net"] + r["new_net"], r["exit_won"], r["exit_lost"]] for r in ordered]),
        "## 在相邻的两个快照之间还能找回哪些旧题",
        "只看原轨迹各任务刚学完时答对、第 10 阶段 NNNN 答错的旧题。再用第 9 阶段的判分划分两组。"
        "硬切换列统计 14 种非端点切换中至少有一种答对的题数，均匀插值列统计三种插值中至少一种答对的题数。"
        "两列可能重叠，倒数第二列按题取并集。这里不含额外秩 8 对照。",
        "该事后统计只用于检查 17 组回答的覆盖范围。它使用了判分信息，未将不同安排拼成一种可部署的策略。"
        "所有混合都答错的题仍可能通过其他检查点、权重系数或训练方式答对。",
        "![终点失答与相邻权重的逐任务覆盖](figures/coverage.png)",
        "### 第 9 阶段仍答对", coverage(1),
        "### 第 9 阶段已经答错", coverage(0),
        "[逐题覆盖计数](support.csv) · [单一安排的恢复与破坏](answers.md)"
    ])


def publish(out, names, data):
    for key, rows in data.items():
        csv_table(out/f"{key}.csv", rows)
    overview(out, names, data)
    terminal_page(out, names, data["terminal"], data["support"])
    for label in p.POLICIES:
        matrix(out, names, data, label)
    comparisons(out, data)
    outcomes(out, names, data)
    prefix(out, data)
    audit_page(out, data)


def run(output=OUT, source=records.FILE):
    names, lookup, prefixes = records.load(source)
    data = tables.compute(names, lookup)
    data["prefixes"] = bridge.summarize(prefixes, lookup)
    publish(output, names, data)
    rank_report.run(output, names, lookup)
    print(f"Reconstructed {len(data['cells'])} cells, {len(data['summary'])} policies")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    cli.add_argument("--source", type=Path, default=records.FILE)
    run(**vars(cli.parse_args()))

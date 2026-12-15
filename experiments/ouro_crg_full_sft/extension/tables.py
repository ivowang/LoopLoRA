"""Readable study tables generated from paired measurements, in benchmark order."""

from statistics import mean

from ..analysis import SEEDS, estimate
from ..tables import fmt, grid, pm
from .compare import PAIRS
from .trace_data import DEPTHS

HEADERS = [f"d={d}" for d in DEPTHS]


def signed(value):
    return fmt(value, signed=True)


def forgetting(report):
    rows = []
    for r in report["runs"]:
        stats = [r["depths"][d]["metrics"]["forgetting"] for d in DEPTHS]
        rows.append([r["seed"], *map(fmt, stats), signed(r["contrasts"]["4-1"]["metrics"]["forgetting"]),
                     "是" if r["strictly_increasing"] else "否"])
    rows.append(["均值 ± SD", *(pm(report["depths"][d]["metrics"]["forgetting"]) for d in DEPTHS),
                 pm(report["contrasts"]["4-1"]["metrics"]["forgetting"]), f'{report["increasing"]}/3'])
    return grid(["洗牌种子", *HEADERS, "F(4) − F(1)", "严格递增"], rows)


def contrasts(report):
    rows = []
    for lo, hi in PAIRS:
        diff = report["contrasts"][f"{hi}-{lo}"]
        point = diff["metrics"]["forgetting"]
        directions = "/".join(str(diff["direction"][k]) for k in ("positive", "tied", "negative"))
        rows.append([f"{hi} − {lo}", *map(signed, point["values"]), pm(point), directions])
    return grid(["较深 − 较浅", *SEEDS, "均值 ± SD", "正 / 零 / 负"], rows)


def metric_rows(report, pairs):
    return [[title, *(pm(report["depths"][d]["metrics"][key]) for d in DEPTHS),
             pm(report["contrasts"]["4-1"]["metrics"][key])] for title, key in pairs]


def coverage(result):
    trace = result["suite"] == "trace"
    tasks = ("C-STANCE、FOMC、ScienceQA 与两项 NumGLUE" if trace else "九个旧任务")
    sections = ["## 共同答对的题最终有多少转错",
                f"限定在{tasks}。按洗牌种子分别取四个深度刚学完时均回答正确的题。"
                "第二组还要求四个深度在学习对应任务之前均答错。右列为配对百分点差。"
                "每个子集受选择条件影响，不能直接外推到全部测试题。"
                "见[各任务的选中题数、转错数和保留数](shared_items.csv)。"
                "均值行只在有题入选的种子上计算，少于两次可用观测时不报告标准差。"]
    for weighting, title in (("micro", "按题数加权的转错率"), ("macro", "非空任务等权的转错率")):
        body = []
        for subset, name in (("common", "共同正确"), ("common_new", "共同新答对")):
            pooled = []
            for s in SEEDS:
                group = result["diagnostics"][s][subset]
                rates = [group["scores"][d][weighting] for d in DEPTHS]
                endpoint = rates[-1]-rates[0] if group["count"] else None
                body.append([name, s, group["count"], group["nonempty"], *map(fmt, rates), signed(endpoint)])
                pooled.append([*rates, endpoint])
            summary = [estimate(col) for col in zip(*pooled, strict=True)]
            body.append([name, "均值 ± SD", "—", "—", *map(pm, summary)])
        sections += [f"### {title}（%）", grid(["子集", "种子", "题数", "非空任务", *HEADERS, "4 − 1"], body)]
    return sections


def crg_detail(result):
    diag = result["diagnostics"]
    rows = []
    for d in DEPTHS:
        transitions = [t for seed in SEEDS for t in diag[seed]["transitions"][d].values()]
        counts = [sum(t[key] for t in transitions) for key in ("lost", "gained", "invalid", "valid_wrong")]
        rows.append([d, *counts, counts[0]-counts[1]])
    changes = [hi-lo for lo, hi in zip(rows[0][1:], rows[-1][1:], strict=True)]
    rows.append(["4 − 1", *(f"{x:+d}" for x in changes)])
    by_task = []
    for task in result["primary"]["order"][:-1]:
        gaps = [sum(diag[s]["transitions"][4][task][field]-diag[s]["transitions"][1][task][field]
                    for s in SEEDS) for field in ("invalid", "valid_wrong")]
        by_task.append([task, *(f"{x:+d}" for x in gaps), f"{sum(gaps):+d}"])
    eos = []
    for d in DEPTHS:
        values = [diag[seed]["rotate"][d] for seed in SEEDS]
        eos.append([d, *(fmt(mean(x[k]["forced"]["greedy_eos"] for x in values)) for k in (8, 9, 10)),
                    *(fmt(mean(x[k]["correct"]/4 for x in values)) for k in (8, 9, 10))])
    return ["## 回答变化与矩阵首行诊断",
            "三个种子每个深度合计 10,800 个旧题题次。净转格式无效和净转有效但错均扣除相应反向恢复，"
            "两者之和等于转错数减去转对数。格式无效时内容也可能有误。",
            grid(["d", "转错", "转对", "净转格式无效", "净转有效但错", "净损失"], rows),
            "逐任务列出四轮减一轮的净损失题次，分母为每任务三个种子共 1,200 题次。"
            "负数表示四轮在该类转换上的净损失更少。仅划分正确与错误之间的转换，未计入错误类别之间的变化。",
            grid(["旧任务", "净转格式无效差", "净转有效但错差", "净损失差"], by_task),
            "在全部 400 道 rotate_matrix 题上输入正确首行，统计下一 token 的首选为 EOS 的百分比。"
            "最后三列为正常贪心生成的正确率。表中数字均为三个种子的均值。"
            "这是沿用上次矩阵分析的探索性诊断，正式成绩始终采用原始生成。",
            grid(["d", "EOS · 8", "EOS · 9", "EOS · 10", "正确 · 8", "正确 · 9", "正确 · 10"], eos)]


def trace_detail(result):
    strict, trimmed = result["primary"], result["trimmed"]
    rows = []
    for t in ("C-STANCE", "FOMC", "NumGLUE-cm", "NumGLUE-ds"):
        for d in (1, 4):
            before, after = [r["depths"][d]["tasks"][t] for r in (strict, trimmed)]
            rows.append([t, d, *(fmt(z[k]["mean"]) for k in ("immediate", "final", "forgetting")
                                  for z in (before, after))])
    ending = []
    for d in DEPTHS:
        for k in (7, 8):
            counts = [result["diagnostics"][s]["ending_format"][d][k] for s in SEEDS]
            ending.append([d, k, *(sum(r[key] for r in counts) for key in
                                   ("count", "trailing_newline", "empty", "correct", "recovered"))])
    science = []
    for d in DEPTHS:
        for k in (0, 5, 8):
            counts = [result["diagnostics"][s]["science"][d][k] for s in SEEDS]
            n = sum(r["count"] for r in counts)
            science.append([d, k, n, *(fmt(100*sum(r[key] for r in counts)/n)
                                       for key in ("leading", "strict_correct", "adjusted_correct"))])
    return ["## 整串匹配对首尾空白的敏感性",
            "仅对四项整串匹配任务，在比较前对预测和参考两端调用 strip()，再次计算完整八任务指标。"
            "其余任务评分完全不变。下表是此规则下的 F，主结果仍为上方的严格判分。",
            forgetting(trimmed),
            "下表对比 d=1、4 的三种子均值。即时和最终分别按原始与去空白规则评分。",
            grid(["任务", "d", "即时", "去空白即时", "最终", "去空白最终", "F", "去空白 F"], rows),
            "在学习最后一个任务 20Minuten 前后，统计四项整串匹配任务的输出。按题次合并三个种子，"
            "每个种子每阶段 2,902 条。末列仅计去掉首尾空白后新增的正确答案，可能涉及不同种类的空白。"
            "换行结尾和空串是输出特征，不代表对应答案一定能通过去空白恢复。此处的合并计数不参与宏平均。",
            grid(["d", "阶段", "题次", "换行结尾", "空串", "严格正确", "去空白新增正确"], ending),
            "## ScienceQA 首字符诊断（探索性）",
            "查看冻结四轮的输出后增加此检查。ScienceQA 主评分只取第一个字符。这里额外测试跳过预测开头的空白，"
            "再取第一个字符与原标签比较。不搜索选项、不改大小写、不评价解释文本。"
            "表中汇总三种子，阶段 0、5、8 分别对应冻结、即时和最终。见[完整计数](scienceqa.csv)。",
            grid(["d", "阶段", "题次", "开头空白 %", "首字符正确 %", "首个非空白字符正确 %"], science),
            "下面仅作敏感性分析。在上方四项整串去空白的基础上，再对 ScienceQA 跳过开头空白后判分，"
            "得到 `whitespace5` 的 F。原始评分 `score` 和预设四项去空白 `trimmed` 不变。",
            forgetting(result["whitespace5"])]


def archives(suite):
    if suite == "crg":
        columns = ["洗牌种子", "d=1", "d=2、3、4"]
        rows = [[s, f"[追加结果](seed{s}/records.zip)", f"[最初三组](../../../report/seed{s}/records.zip)"]
                for s in SEEDS]
    else:
        columns = ["洗牌种子", *HEADERS]
        rows = [[s, *(f"[记录](seed{s}/d{d}/records.zip)" for d in DEPTHS)] for s in SEEDS]
    return grid(columns, rows)


def narrative(result):
    report = result["primary"]
    suite = result["suite"]
    order, counts = report["order"], result["counts"]
    scale = "十项等权 pass@1" if suite == "crg" else "八项异质任务指标的等权平均"
    endpoint = report["contrasts"]["4-1"]
    diff = endpoint["metrics"]
    rows = []
    for t in order[:-1]:
        task = [report["depths"][d]["tasks"][t]["forgetting"]["mean"] for d in DEPTHS]
        rows.append([t, *map(fmt, task), signed(endpoint["per_task"][t]["mean"]),
                     signed(endpoint["leave_one_out"][t]["mean"])])
    lines = [
        f"# Ouro-1.4B 全参数持续微调 · {suite.upper()}",
        f"固定训练深度等于推理深度，学习率 {result['lr']:g}。三个配对洗牌种子，"
        f"{counts['trajectories']} 条训练轨迹，{counts['evaluations']} 次全套评测，"
        f"{counts['generations']:,} 条逐题生成。任务分数按 0 到 100 报告。总体表现采用{scale}。",
        "[实验与复现说明](../../README.md) · [全矩阵](matrix.csv) · [训练预算](training.csv) · "
        "[逐种子指标](metrics.csv) · [逐任务](tasks.csv) · [阶段轨迹](trajectory.csv) · "
        "[配对差](contrasts.csv) · [逐项剔除](leave_one_out.csv) · [完整统计](summary.json)",
        "## 主要结果",
        f"F = −BWT，为前 {len(order)-1} 项各自刚学完到最终的得分下降均值，单位为百分点。"
        "正值表示遗忘，负值表示后续学习带来净改善。严格递增要求三个相邻差均大于零。",
        forgetting(report),
        f"四轮比一轮的平均遗忘差为 **{pm(diff['forgetting'])} 个百分点**。"
        f"同一批旧任务刚学完时相差 {signed(diff['old_immediate']['mean'])} 点，"
        f"最终相差 {signed(diff['old_final']['mean'])} 点，前者减后者即遗忘差。"
        "所有差值先在种子内计算，再报告三个种子的均值和样本标准差。显示数值保留两位小数。",
        contrasts(report),
        "## 新任务习得与旧任务保持",
        "前五行采用全部任务，前向迁移从第二项开始。净习得为即时减去学习前的得分，"
        "前向迁移为学习前减冻结参照。相对遗忘为旧任务平均下降除以旧任务即时均分。"
        "所有 4 − 1 列均为同一指标的配对差。",
        grid(["指标", *HEADERS, "4 − 1"], metric_rows(report, (
            ("冻结", "frozen_average"), ("即时 I", "immediate"), ("最终 A", "average"),
            ("净习得 G", "acquisition"), ("最终减冻结", "gain_from_frozen"),
            ("前向迁移", "forward_transfer"), ("旧任务即时", "old_immediate"), ("旧任务最终", "old_final"),
            ("相对遗忘 %", "relative"), ("参考 ΔNLL", "delta_nll")))),
        "ΔNLL 按每个旧任务最终减即时计算，再等权平均。正值表示参考答案在真实前缀下更难预测。",
        "## 逐项遗忘和敏感性",
        "每格为三种子的平均遗忘量。末列是只在统计时去掉对应任务后重新计算的 F(4) − F(1)。"
        "训练仍包含全部任务。",
        grid(["旧任务", *HEADERS, "4 − 1", "去掉后 4 − 1"], rows),
        "## 逐阶段遗忘",
        "阶段 k 只纳入前 k−1 项已学任务，各自以刚学完的得分为参照。随阶段变化，旧任务集合也在变化。",
        grid(["阶段", "本阶段任务", *HEADERS],
             [[k, order[k-1], *(fmt(report["depths"][d]["trajectory"][k]["forgetting"]["mean"])
                                 for d in DEPTHS)] for k in range(2, len(order)+1)]),
        "## 最终遗忘差出现在哪些训练阶段",
        f"探索性分解。每阶段对已经学过的任务计算本阶段训练前减训练后的分数，求和后统一除以 {len(order)-1}。"
        "每列未舍入的阶段均值之和等于最终 F 或配对差，标准差不相加。"
        "单个深度的负值表示该阶段旧任务平均得分回升。配对差为负表示该阶段四轮的贡献低于单轮，两者可能都为正。"
        "这与上表的分母不同。各阶段的影响依赖此前的训练历史，不能单独解释为任务的因果效应。"
        "见[逐种子、逐阶段、逐旧任务变化](changes.csv)。",
        grid(["阶段", "本阶段任务", *HEADERS, "4 − 1（均值 ± SD）"],
             [[k, order[k-1], *(signed(report["depths"][d]["trajectory"][k]["contribution"]["mean"])
                                 for d in DEPTHS), pm(endpoint["by_stage"][k])]
              for k in range(2, len(order)+1)]),
        *coverage(result),
        *(crg_detail(result) if suite == "crg" else trace_detail(result)),
        "## 逐题记录",
        "每个压缩包包含训练日志和从冻结底座到最终阶段的完整预测，"
        "各自的校验和见同目录下的 `sha256.json`。可按[复核说明](../../REPRODUCE.md)重建整份报告。",
        archives(suite),
        "## 解释范围",
        "三个种子改变训练洗牌，沿用相同底座、任务顺序和测试集。SD 描述洗牌差异，不能当作置信区间。"
        "深度同时影响学习、解码和计算量。d=1 仍使用循环预训练的 Ouro，结果不能分离预训练、"
        "共享权重和额外计算各自的因果影响。",
    ]
    return "\n\n".join(lines)+"\n"

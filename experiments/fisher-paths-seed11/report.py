"""Render stage matrices and the paper section only after the complete paired study verifies."""

from argparse import ArgumentParser
import csv
from importlib import import_module
from math import isclose
from statistics import mean

from looplora.metrics import summarize_depth
from . import manifest, results, summary, terminal as retest, uncertainty
from .runner import ARMS, DEPTH, HERE, MAIN, read

style = import_module("experiments.refinement-drift-seed11.report")
table, value = style.table, style.value
LABELS = results.LABELS
BENCH = {"trace": "TRACE 官方顺序 1", "crg": "CRG Algorithmic"}
FIELDS = ("average", "immediate", "acquisition", "bwt", "forward_transfer")
DISPLAY = ("final-local", "multi-local", "prediction-only")
REPORT = results.REPORT
display = results.INKLING.COMPARE.display_score


def insert(source, block):
    start, end = "<!-- fisher-paths start -->", "<!-- fisher-paths end -->"
    if source.count(start) != 1 or source.count(end) != 1 or source.index(start) >= source.index(end):
        raise ValueError("Missing or duplicate Fisher paths markers.")
    return source[: source.index(start) + len(start)] + "\n" + block.strip() + "\n" + source[source.index(end) :]


def scores(data):
    order = data["order"]
    bench = "trace" if len(order) == 8 else "crg"
    matrix = {"0": data["frozen_scores"]} | data["run"]["matrix"]
    return table(
        ["训练阶段 · 当前任务", *order],
        [
            [f"{i} · {task}", *[display(matrix[str(i)][t]["score"], bench) for t in order]]
            for i, task in enumerate(["冻结底座", *order])
        ],
    )


def signed(x):
    if abs(x) <= 5e-12:
        return "0.000"
    if abs(x) < 0.0005:
        return f"{x:+.6f}" if abs(x) >= 5e-7 else f"{x:+.2g}"
    return f"{x:+.3f}"


def row_scores(data, depth, stage, row):
    """Recompute five scores on a copy, holding all but one generation row fixed."""
    order = data["order"]
    if stage not in (1, len(order)) or row.keys() != set(order):
        raise ValueError("Expected a full initial or terminal row.")
    grid = {"0": data["frozen_scores"]} | data["run"]["matrix"] | {str(stage): row}
    scores = summarize_depth({k: {str(depth): r} for k, r in grid.items()}, order, depth)
    return {key: 100 * scores[key] for key in FIELDS}


def trajectory(data, cells):
    name = f"{data['model']}-{data['benchmark']}"
    bench, arm, run = data["benchmark"], data["arm"], data["run"]
    order, depth = data["order"], DEPTH[data["model"]]
    pred = sum(s["count"] for s in data["samples"].values()) * len(order)
    steps = [run["training"][str(i + 1)] for i in range(len(order))]
    updates = sum(s["updates"] for s in steps)
    tokens = sum(s["tokens"] for s in steps)
    per_task, budgets = [], []
    for task, step in zip(order, steps, strict=True):
        task_scores = run["metrics"]["per_task"][task]
        points = [100 * task_scores[k] for k in ("frozen", "before", "acquired", "final")]
        per_task.append(
            [task, *[f"{x:.3f}" for x in points], signed(points[2] - points[1]), signed(points[3] - points[2])]
        )
        c = step["calibration"]
        budgets.append(
            [
                task,
                step["updates"],
                f"{step['tokens']:,}",
                f"{c['tokens']:,}",
                f"{c['trace_sum']:.3f}",
                f"{c['captured_trace_sum']:.3f}",
                f"{step['mean_weighted_regularizer']:.6g}",
                f"{step['seconds']:.1f}",
                f"{c['seconds']:.1f}",
            ]
        )
    title = "最终 OP" if bench == "trace" else "最终 pass@1"
    block = [
        f"# {style.TITLE[name]} · {LABELS[arm]}",
        "",
        f"[同设置的六组结果](overview.md) · [四组实验](../overview.md) · [定义与运行入口](../../README.md)"
        f" · [未舍入的结果和校验记录]({arm}.json)",
        "",
        f"{BENCH[bench]}，种子 11，秩 8。任务交叉熵只读第 {depth} 轮，保留完整循环求导。"
        f"共 {updates:,} 次更新、{tokens:,} 个训练目标 token，vLLM 在第 {depth} 轮生成并逐题复算 {pred:,} 条结果。",
        "",
        table(
            [title, "即时分数", "净习得", "BWT", "FWT"],
            [[display(run["metrics"][k], bench, signed=i >= 2) for i, k in enumerate(FIELDS)]],
        ),
        "",
        "## 训练阶段与评测任务",
        "",
        "行表示训练刚结束的任务，列表示固定测试集。第 0 行是冻结参照。分数按百分制显示。",
        "",
        scores(data),
        "",
        "## 逐任务表现",
        "",
        "净习得为即时减学习前，后续变化为最终减即时。BWT 取除末任务外的后续变化均值。",
        "",
        table(["任务", "冻结", "学习前", "即时", "最终", "净习得", "后续变化"], per_task),
        "",
        "## 各阶段历史标定",
        "",
        "标定位置只计一次，六次观测共享位置集合。原始迹与压缩后的保留迹在全部 Q/V 投影上求和。"
        "罚项为当前阶段每步加权历史正则的均值，单位与训练损失相同。两类用时以秒计。",
        "",
        table(["任务", "更新", "监督 token", "标定位置", "原始迹", "保留迹", "罚项", "训练", "标定"], budgets),
        "",
        "## 旧任务漂移",
        "",
        "第 $k$ 行是训练后的检查点，列为习得时的锚点任务。按答题位置、样本逐级平均。"
        "对角线为定义上的零，未习得任务用横线表示。单位为 $10^{-3}$ nat。",
        "",
        " · ".join(f"T{i} {t}" for i, t in enumerate(order, 1)),
        "",
    ]
    for field, label in (("M", "预测漂移 M"), ("R", "细化漂移 R"), (f"L{depth}", "末轮 KL")):
        matrix = style.matrix([r | {"R": r[field]} for r in cells], order, arm)
        block.extend([f"### {label}", "", matrix, ""])
    return "\n".join(block)


def compare(name):
    if name == "interaction":
        return "交互差"
    a, b = summary.CONTRASTS[name]
    return f"{LABELS[a]} − {LABELS[b]}"


def terminal(group, arm):
    return group["arms"][arm]["profile"]["all"]["terminal"]


def label_link(arm):
    return f"[{LABELS[arm]}]({arm}.md)" if arm in ARMS else LABELS[arm]


def direction_table(group, directions):
    n = len(group["order"])
    rows = {(r["arm"], r["reference"]): r for r in directions if int(r["stage"]) == n}
    refs = [a for a in LABELS if a != "without-fisher"]
    data = []
    for a in LABELS:
        u = {float(rows[a, r]["U"]) for r in refs}
        if len(u) != 1:
            raise ValueError("The same LoRA update has more than one size.")
        data.append([LABELS[a], f"{u.pop():.3f}", *[f"{float(rows[a, r]['alignment']):.4f}" for r in refs]])
    return table(["训练时的标定", "$U$", *[LABELS[a] for a in refs]], data)


def check_first(first, records):
    origin = records[MAIN]["run"]["matrix"]["1"]
    if first.keys() != records.keys() or any(row.keys() != origin.keys() for row in first.values()):
        raise ValueError("Incomplete first-stage comparison.")
    for a, row in first.items():
        actual = records[a]["run"]["matrix"]["1"]
        for t, cell in row.items():
            n = cell["count"]
            if (
                n != origin[t]["count"]
                or n != actual[t]["count"]
                or cell["trial"] != actual[t]["score"]
                or cell["main"] != origin[t]["score"]
                or cell["trial"] - cell["main"] != cell["delta"]
                or any(type(cell[k]) is not int or not 0 <= cell[k] <= n for k in ("text", "finish_reason"))
                or (cell["delta"] != 0 and not cell["text"])
                or (a == MAIN and (cell["text"] or cell["finish_reason"]))
            ):
                raise ValueError("First-stage sensitivity differs from the original score row.")


def check_anchor(group, records):
    anchor = group["anchor"]
    moments, pairs = anchor["moments"], anchor["pairs"]
    if set(moments) != set(LABELS) - {"without-fisher"} or set(pairs) != set(summary.CONTRASTS) - {"history"}:
        raise ValueError("Incomplete shared-anchor comparisons.")
    for a, m in moments.items():
        target = records[a]["run"]["training"]["1"]["calibration"]["captured_trace_sum"]
        if (
            not isclose(m["trace"], target, rel_tol=1e-5)
            or len(m["blocks"]) != {"ouro": 48, "inkling": 24}[group["model"]]
            or not isclose(sum(m["blocks"].values()), m["norm2"], rel_tol=1e-12)
        ):
            raise ValueError("Invalid first-task sketch trace or norm.")
    for k, row in pairs.items():
        a, b = summary.CONTRASTS[k]
        reference = summary.from_products(row["products"], moments[a], moments[b])
        if any(not isclose(row[v], reference[v], abs_tol=1e-12) for v in ("trace_ratio", "mean_cosine", "cosine")):
            raise ValueError("Incorrect ratio or cosine of first-task metrics.")


def anchor_table(group):
    source = group["anchor"]
    moments = source["moments"]
    rows = []
    for k, (a, b) in summary.CONTRASTS.items():
        if b == "without-fisher":
            continue
        x = source["pairs"][k]
        rows.append(
            [
                compare(k),
                *[f"{moments[t]['trace']:.2f}" for t in (a, b)],
                f"{x['trace_ratio']:.3f}",
                f"{x['cosine']:.4f}",
                f"{x['mean_cosine']:.4f}",
            ]
        )
    return table(["左侧与右侧配置", "左侧保留迹", "右侧保留迹", "左 / 右", "整体余弦", "逐投影平均余弦"], rows)


def score_intervals(group):
    def cell(metric, prefix=""):
        return f"[{signed(metric[prefix + 'lower'])}, {signed(metric[prefix + 'upper'])}]"

    rows = []
    for k in (*summary.CONTRASTS, "interaction"):
        term = group["score_intervals"][k]
        rows.append(
            [
                compare(k),
                *[cell(term[f]) for f in uncertainty.FIELDS],
                *[cell(term[f], "prompt_") for f in uncertainty.FIELDS],
            ]
        )
    return table(["对照", "最终", "即时", "BWT", "最终 · 簇", "即时 · 簇", "BWT · 簇"], rows)


def retained_by_use(steps):
    """The last sketch is stored, but no later optimizer step can use it."""
    stages = [steps[str(i + 1)] for i in range(len(steps))]
    if not any("calibration" in r for r in stages):
        return None
    if len(stages) < 2 or any("calibration" not in r for r in stages):
        raise ValueError("Missing calibration in the chronological trace series.")
    traces = [r["calibration"]["captured_trace_sum"] for r in stages]
    return mean(traces[:-1]), traces[-1], traces[-1] / sum(traces)


def detail(group, records, cells, angles):
    name = f"{group['model']}-{group['bench']}"
    bench, order = group["bench"], group["order"]
    depth = DEPTH[group["model"]]
    scores_by_arm = []
    drifts, costs, gaps, pairs, first, traces = [], [], [], [], [], []
    for a in LABELS:
        metrics = records[a]["run"]["metrics"]
        scores_by_arm.append(
            [label_link(a), *[display(metrics[k], bench, signed=i >= 2) for i, k in enumerate(FIELDS)]]
        )
        vals = terminal(group, a)
        drifts.append(
            [LABELS[a], *[value(vals[f]) for f in ("J", "M", "R", *(f"L{i}" for i in range(2, depth + 1)))]]
        )
        h = group["costs"][a]
        retained = retained_by_use(records[a]["run"]["training"])
        if retained is not None:
            active, last, share = retained
            traces.append([LABELS[a], f"{active:,.3f}", f"{last:,.3f}", f"{share:.2%}"])
        costs.append(
            [
                LABELS[a],
                *[f"{h[k]:.3f}" if h[k] is not None else "—" for k in ("trace", "captured")],
                f"{h['retained']:.1%}" if h["retained"] is not None else "—",
                f"{h['regularizer']:.6g}",
                f"{h['training_seconds'] / 3600:.3f}",
                f"{h['calibration_seconds'] / 3600:.3f}",
            ]
        )
    for c in (*summary.CONTRASTS, "interaction"):
        gap = group["effects"][c]
        gaps.append(
            [
                compare(c),
                *[signed(gap[k]) for k in ("A", "I", "G", "BWT", "retention")],
                *[value(gap[k], True) for k in ("M", "R", f"L{depth}")],
            ]
        )
        if c != "interaction":
            comp = group["paired"][c]["all"]
            x, counts = comp["R"], comp["counts"]
            ci = f"[{value(x['prompt_lower'], True)}, {value(x['prompt_upper'], True)}]"
            pairs.append(
                [
                    compare(c),
                    style.interval(comp["M"]),
                    style.interval(x),
                    ci,
                    style.interval(comp[f"L{depth}"]),
                    f"{counts['lower']} / {counts['total']}",
                ]
            )
    for a in LABELS:
        out = group["first"][a]
        common = row_scores(records[a], depth, 1, records[MAIN]["run"]["matrix"]["1"])
        gaps_first = {f: common[f] - 100 * records[a]["run"]["metrics"][f] for f in FIELDS}
        delta1, delta2 = [100 * out[t]["delta"] for t in order[:2]]
        n = len(order)
        expected = (0.0, -delta1 / n, (delta2 - delta1) / n, delta1 / (n - 1), -delta2 / (n - 1))
        if any(not isclose(gaps_first[f], v, abs_tol=1e-10) for f, v in zip(FIELDS, expected, strict=True)):
            raise ValueError("The common first row affected other stages or tasks.")
        first.append(
            [
                LABELS[a],
                f"{mean(r['trial'] for r in out.values()) * 100:.3f}",
                sum(r["text"] for r in out.values()),
                sum(r["finish_reason"] for r in out.values()),
                *[signed(100 * out[t]["delta"]) for t in order[:2]],
                *[signed(gaps_first[f]) for f in FIELDS[1:]],
            ]
        )
    final = {
        (r["task"], r["arm"]): float(r["R"]) for r in cells if r["subset"] == "all" and int(r["k"]) == len(order)
    }
    k = "OP" if bench == "trace" else "pass@1"
    return "\n".join(
        [
            f"# {style.TITLE[name]} · 循环梯度与预测保留",
            "",
            "[四组实验](../overview.md) · [方法和设置](../../README.md) · [分数与漂移](../summary.json)"
            " · [逐任务差值](../task-differences.csv) · [区间](../intervals.csv) · [各阶段配对](../cells.csv)",
            "",
            "## 任务表现及漂移",
            "",
            "各组任务监督均为末轮交叉熵。三个新增配置的名称链接至逐阶段分数、标定统计和三种漂移矩阵。",
            "",
            table(["配置", k, "即时", "净习得", "BWT", "FWT"], scores_by_arm),
            "",
            f"漂移在相同参考答案前缀上计算，从各自习得时的检查点到最终检查点，按 {len(order) - 1} 项旧任务等权平均。"
            "列中单位为 $10^{-3}$ nat。$J=M+R$，显示值分别舍入。",
            "",
            table(["配置", "联合 J", "预测 M", "细化 R", *[f"第 {i} 轮 KL" for i in range(2, depth + 1)]], drifts),
            "",
            "## 按对照计算差值",
            "",
            "左边配置减右边配置。前五个数值列为百分点，后三列为 $10^{-3}$ nat。"
            "后续变化贡献等于 BWT 差乘 $(K-1)/K$，与即时分差之和为最终分差。"
            "交互差为多读出下的完整减局部，再减去末轮读出下的完整减局部。",
            "",
            table(["对照", "最终", "即时", "净习得", "BWT", "后续变化贡献", "预测 M", "细化 R", "末轮 KL"], gaps),
            "",
            "下表把总分差拆分为前 $K-1$ 项旧任务的贡献和末任务的贡献。旧任务的即时差和最终差均为"
            "旧任务内的等权均值。各贡献等于对应分差乘该组任务数再除以 $K$。单位为百分点。",
            "",
            components("对照", ((compare(name), group, name) for name in summary.CONTRASTS)),
            "",
            "以下为最终、即时和 BWT 分差的 95% 配对重采样区间，单位为百分点。每项任务内各配置和两个阶段使用"
            "相同的抽样下标。前三列按题重采样，后三列将提示 token 完全相同的题合成一簇。"
            "每种重采样均重复 2,000 次，区间仅描述给定训练轨迹和生成记录下的评测集抽样变化。",
            "",
            score_intervals(group),
            "",
            "固定任务和训练种子。每项旧任务内对两组的相同评测题配对重采样 2,000 次，报告 95% 分位区间。"
            "聚类区间将提示 token 完全相同的题成组重采样。末列数值为左侧配置的细化漂移更小的旧任务数。",
            "",
            table(["对照", "预测差与区间", "细化差与区间", "细化差聚类区间", "末轮 KL 差与区间", "R 更小"], pairs),
            "",
            "## 逐任务细化漂移",
            "",
            table(["旧任务", *LABELS.values()], [[t, *[value(final[t, a]) for a in LABELS]] for t in order[:-1]]),
            "",
            "## 标定与训练统计",
            "",
            "原始迹和保留迹的均值包括末任务。保留率为总保留迹除以总原始迹。加权罚项按第二阶段起的优化步数平均。"
            "耗时为各次运行日志报告的阶段用时之和，训练与标定分列，各次运行的 GPU 负载可能不同。",
            "",
            table(["配置", "原始迹", "保留迹", "保留率", "加权罚项", "训练小时", "标定小时"], costs),
            "",
            f"前 {len(order) - 1} 个任务的摘要参与后续训练。最后一项任务 {order[-1]} 的摘要只保存，"
            "未进入任何优化步。下表按摘要的使用情况拆分保留迹。末列的分母是所有阶段的保留迹之和。"
            "迹反映度量的尺度，实际训练中的加权罚项另见上表。",
            "",
            table(["配置", "前 $K-1$ 项保留迹均值", "末项保留迹", "末项占比"], traces),
            "",
            "## 相同首任务锚点的标定尺度与方向",
            "",
            f"首任务 {order[0]} 的各组 LoRA 因子相同。下表仅使用该任务标定后实际保存的秩 24 摘要。"
            "保留迹衡量惩罚项的尺度，整体余弦衡量输入侧各块合并后的二次型相似度。"
            "逐投影平均余弦对 Q/V 各矩阵等权。[计算公式](../../README.md#首任务摘要的尺度与方向)",
            "",
            anchor_table(group),
            "",
            "## 相同首任务锚点的更新方向",
            "",
            f"首任务为 {order[0]}。每行将之后全部阶段的累计权重更新分别投影至各列的首任务 Fisher 摘要。"
            "$U$ 为累计更新的平方范数。其余列为实际投影能量与同尺度各向同性参照之比。"
            " [定义](../../../refinement-drift-seed11/README.md#位移大小与方向的补充检查) · [逐阶段能量](../directions.csv)",
            "",
            direction_table(group, angles),
            "",
            "## 首阶段生成核验",
            "",
            "各组首阶段 LoRA 因子与 Multi-depth Fisher 一致。全任务均分取该行所有任务等权平均。"
            "文本、终止原因和两个任务的分差以同一底座和基准的秩 8 Multi-depth Fisher 为参照。"
            "前两项任务分别涉及首任务即时分数和第二项任务学习前分数。"
            "最后四列为单独将首阶段整行换成 Multi-depth Fisher 的同一行后，各指标相对原矩阵的变化，单位为百分点。"
            "该替换只作敏感性检查，最终分数不变。所有主表保留各自的原始行。",
            "",
            table(
                [
                    "配置",
                    "全任务均分",
                    "文本差异题数",
                    "终止差异题数",
                    *(t + " 分差" for t in order[:2]),
                    "Δ 即时",
                    "Δ 净习得",
                    "Δ BWT",
                    "Δ FWT",
                ],
                first,
            ),
            "",
        ]
    )


def absolute(groups, *, drift=False):
    body = []
    for arm in LABELS:
        row = [LABELS[arm]]
        for key in style.TITLE:
            group = groups[key]
            if drift:
                entry = terminal(group, arm)
                row.append(f"{value(entry['M'])} / {value(entry['R'])}")
            else:
                score = group["arms"][arm]["scores"]
                a = display(score["A"] / 100, group["bench"])
                bwt = display(score["BWT"] / 100, group["bench"], signed=True)
                row.append(f"{a} / {bwt}")
        body.append(row)
    return table(["配置", *style.TITLE.values()], body)


def paired_score(item):
    return f"{signed(item['delta'])} [{signed(item['lower'])}, {signed(item['upper'])}]"


def scales(group, contrast):
    pair = group["anchor"]["pairs"][contrast]
    return f"{pair['trace_ratio']:.2f} / {pair['cosine']:.3f}"


def old_and_last(group, name):
    """Separate the final task, which has no later checkpoint in this stream."""
    n = len(group["order"])
    a, b = (group["arms"][arm]["scores"] for arm in summary.CONTRASTS[name])
    gap = group["effects"][name]
    old_immediate = a["I_old_tasks"] - b["I_old_tasks"]
    old_final = old_immediate + a["BWT"] - b["BWT"]
    last = n * (a["I"] - b["I"]) - (n - 1) * old_immediate
    old_contribution = (n - 1) * old_final / n
    if not isclose(old_contribution + last / n, gap["A"], abs_tol=1e-10) or not isclose(
        old_final - old_immediate, gap["BWT"], abs_tol=1e-10
    ):
        raise ValueError("Old and last task contributions do not reconstruct the score gap.")
    return dict(
        old_immediate=old_immediate,
        old_final=old_final,
        last=last,
        old_contribution=old_contribution,
        last_contribution=last / n,
    )


def components(heading, entries):
    rows = []
    for label, group, name in entries:
        part = old_and_last(group, name)
        rows.append(
            [
                label,
                group["order"][-1],
                *[signed(v) for v in part.values()],
                signed(group["effects"][name]["A"]),
            ]
        )
    return table(
        [heading, "末任务", "旧任务即时差", "旧任务最终差", "末任务差", "旧任务贡献", "末任务贡献", "总分差"],
        rows,
        left=2,
    )


def paths(groups):
    rows = []
    for k, label in (("final-path", "末轮"), ("multi-path", "多读出")):
        for key, title in style.TITLE.items():
            group = groups[key]
            gap = group["effects"][k]
            paired = group["paired"][k]["all"]
            counts = paired["counts"]
            rows.append(
                [
                    label,
                    title,
                    paired_score(group["score_intervals"][k]["A"]),
                    signed(gap["I"]),
                    signed(gap["BWT"]),
                    style.interval(paired["R"]),
                    f"{counts['lower']} / {counts['total']}",
                    scales(group, k),
                ]
            )
    return table(
        ["读出", "设置", "最终分差与区间", "即时分差", "BWT 差", "细化漂移差与区间", "R 更小", "迹比 / 余弦"],
        rows,
        left=2,
    )


def refinement(groups):
    rows = []
    for key in style.TITLE:
        group = groups[key]
        contrast = group["effects"]["refinement"]
        paired = group["paired"]["refinement"]["all"]
        cnt = paired["counts"]
        rows.append(
            [
                style.TITLE[key],
                paired_score(group["score_intervals"]["refinement"]["A"]),
                *[signed(contrast[f]) for f in ("I", "BWT")],
                style.interval(paired["M"]),
                style.interval(paired["R"]),
                f"{cnt['lower']} / {cnt['total']}",
                scales(group, "refinement"),
            ]
        )
    return table(
        [
            "设置",
            "最终分差与区间",
            "即时分差",
            "BWT 差",
            "预测漂移差与区间",
            "细化漂移差与区间",
            "R 更小",
            "迹比 / 余弦",
        ],
        rows,
    )


def links(groups, prefix):
    headers = ["配置", *[f"[{v}]({prefix}{k}/overview.md)" for k, v in style.TITLE.items()]]
    rows = []
    for a in DISPLAY:
        line = [LABELS[a]]
        for k in style.TITLE:
            g = groups[k]
            x = display(g["arms"][a]["scores"]["A"] / 100, g["bench"])
            line.append(f"[{x}]({prefix}{k}/{a}.md)")
        rows.append(line)
    return table(headers, rows)


def paper(groups, path):
    method = path.removesuffix("report/") + "README.md" if path else "../README.md"
    return "\n".join(
        [
            "#### 任务分数与历史分布变化",
            "",
            "每个底座与基准组合新增三条秩 8 训练轨迹。四个设置共 12 条新轨迹，覆盖 108 个阶段、31,320 次优化更新、984 个阶段与任务组合、"
            "614,112 条测试生成和 438 个旧任务与后续阶段的漂移配对。无 Fisher、Final Fisher 和 Multi-depth Fisher 沿用原检查点。"
            f" [完整矩阵与逐任务差值]({path}overview.md) · [汇总数据]({path}summary.json)",
            "",
            "每格为**最终分数 / BWT**。TRACE 使用 OP，CRG 使用 pass@1。最终分数按百分制显示，BWT 以百分点计。"
            "Final Fisher 对应 Ouro 的 Fisher(4) 和 Inkling 的 Fisher(3)。Multi-depth Fisher 的读出集合分别为第 2 至 4 轮和第 2 至 3 轮。",
            "",
            absolute(groups),
            "",
            "下表每格为**预测漂移 M / 细化漂移 R**，单位为 $10^{-3}$ nat。六组均在相同的全套诊断读出上测量。"
            "每项旧任务用自己的习得检查点作锚点，取末阶段差异后对任务等权平均。TRACE 有 7 个旧任务，CRG 有 9 个。",
            "",
            absolute(groups, drift=True),
            "",
            "#### 固定读出集合，改变循环求导路径",
            "",
            "末轮行取 Final Fisher 减 Final Local，多读出行取 Multi-depth Fisher 减 Multi-depth Local。"
            "以下分差均以百分点计，漂移差以 $10^{-3}$ nat 计。方括号内是固定训练轨迹与生成结果后，"
            "在各任务内逐题配对重采样 2,000 次的 95% 分位区间，未做多重比较校正。"
            "“R 更小”统计每对比较中前一配置的 R 低于后一配置的旧任务数。",
            "",
            "首任务的 LoRA 因子逐张量相同。末列使用该锚点保存的输入侧度量，给出两个配置的压缩后迹之比"
            "和二次型的 Frobenius 余弦。各组使用相同正则系数，保留各自的度量尺度。"
            f" [迹与相似度定义]({method}#首任务摘要的尺度与方向)",
            "",
            paths(groups),
            "",
            "#### 联合分布与边缘预测分布",
            "",
            "差值为 Multi-depth Fisher 减 Prediction-only。两组均使用完整循环梯度。"
            f" [按提示聚类的漂移区间]({path}intervals.csv) · [生成分差区间]({path}summary.json) · [逐任务结果]({path}tasks.svg)",
            "",
            refinement(groups),
            "",
            "将同一分差按任务拆开。前 $K-1$ 项旧任务与漂移评测的任务集合相同。末任务的习得与最终评测"
            "使用同一检查点。旧任务贡献为旧任务最终平均分差乘 $(K-1)/K$，末任务贡献为末任务分差除以 $K$。"
            "两项之和等于最终总分差，单位为百分点。",
            "",
            components("设置", ((title, groups[key], "refinement") for key, title in style.TITLE.items())),
            "",
            f"![三种固定读出或梯度路径的比较]({path}paths.svg)",
            "",
            "前两组分别在末轮和多读出标定下取完整梯度减局部梯度。第三组在完整梯度下取联合分布减边缘预测分布。"
            "三列分差共用线性刻度，两列漂移差共用反双曲正弦刻度，刻度标签显示原单位。"
            "所有数值使用未舍入的单元格计算。",
        ]
    )


def overview(groups):
    differences = []
    for c in (*summary.CONTRASTS, "interaction"):
        for key in style.TITLE:
            gap = groups[key]["effects"][c]
            differences.append(
                [
                    compare(c),
                    style.TITLE[key],
                    *[signed(gap[f]) for f in ("A", "I", "BWT")],
                    *[value(gap[f], True) for f in ("M", "R")],
                ]
            )
    return "\n".join(
        [
            "# 循环梯度与细化保留 · 秩 8",
            "",
            "[实验协议](../README.md) · [稿件](../../../paper.md#410-循环梯度与预测保留的消融)"
            " · [未舍入的结果](summary.json) · [阶段与任务配对](cells.csv) · [逐任务差值](task-differences.csv)"
            " · [方向诊断](directions.csv) · [训练记录](../swanlab-runs.json)",
            "",
            "## 阶段矩阵",
            "",
            "点击分数查看每条新轨迹的逐任务生成成绩、训练预算、预测漂移、细化漂移和末轮 KL。"
            "点击列标题查看同一设置下六组结果、标定尺度、更新方向和首阶段生成复核。",
            "",
            links(groups, ""),
            "",
            paper(groups, ""),
            "",
            "## 固定其他条件的差值",
            "",
            "取左侧配置减右侧配置。交互差等于多读出的完整与局部梯度分差减末轮的相应分差，"
            "也等于完整梯度下的多读出与末轮分差减局部梯度下的相应分差。所有漂移仍以 $10^{-3}$ nat 表示。",
            "",
            table(["对照", "设置", "最终", "即时", "BWT", "预测 M", "细化 R"], differences, left=2),
            "",
            "## 逐项旧任务差值",
            "",
            "只列旧任务。BWT 列为该任务上最终减即时的变化量之差。最后一列为剔除该任务后其余旧任务等权的细化漂移差。",
            "",
            "![逐项旧任务与剔除单项后的均值](tasks.svg)",
            "",
        ]
    )


def verify(group, records, cells, angles):
    m, b = group["model"], group["bench"]
    order, arms = group["order"], group["arms"]
    n = len(order)
    if (
        set(arms) != set(LABELS)
        or set(records) != set(LABELS)
        or order != records[MAIN]["order"]
        or len(cells) != len(LABELS) * n * (n - 1) // 2
        or len(angles) != len(LABELS) * (len(LABELS) - 1) * (n - 1)
    ):
        raise ValueError("Missing arms or paired records.")
    check_anchor(group, records)
    check_first(group["first"], records)
    targets = {(a, i, k) for a in LABELS for i in range(1, n) for k in range(i + 1, n + 1)}
    last = {a: [] for a in LABELS}
    for row in cells:
        a, i, k = row["arm"], int(row["i"]), int(row["k"])
        if (
            (a, i, k) not in targets
            or row["task"] != order[i - 1]
            or int(row["count"]) != group["tasks"][row["task"]]["count"]
            or not isclose(float(row["J"]), float(row["M"]) + float(row["R"]), abs_tol=1e-10)
        ):
            raise ValueError("Invalid stage pair.")
        targets.remove((a, i, k))
        if k == n:
            last[a].append(row)
    for a in LABELS:
        rec = records[a]["run"]
        if arms[a]["scores"] != summary.analysis.behavior(order, rec) or group["costs"][a] != results.history(
            rec["training"]
        ):
            raise ValueError("Wrong behavior or calibration records.")
        for k, v in terminal(group, a).items():
            if not isclose(mean(float(x[k]) for x in last[a]), v, abs_tol=1e-12):
                raise ValueError("Drift endpoint does not match the full panel.")
    diff, _ = summary.differences(
        m,
        b,
        order,
        arms,
        group["paired"],
        [
            r
            | {
                "k": int(r["k"]),
                **{k: float(r[k]) for k in (*summary.analysis.keys(m), "score", "acquired", "forgetting")},
            }
            for r in cells
        ],
    )
    if diff != group["effects"]:
        raise ValueError("Inconsistent task weighting or direction of contrast.")
    for name, (a, b) in summary.CONTRASTS.items():
        split = old_and_last(group, name)
        lhs, rhs = (records[k]["run"]["matrix"][str(n)] for k in (a, b))
        gaps = [100 * (lhs[t]["score"] - rhs[t]["score"]) for t in order]
        if not isclose(split["last"], gaps[-1], abs_tol=1e-10) or not isclose(
            split["old_final"], mean(gaps[:-1]), abs_tol=1e-10
        ):
            raise ValueError("Task contributions do not match the terminal row.")
    uncertainty.check(group["score_intervals"], diff)


def repeat_scores(row):
    return (row["forward"]["official"], row["forward"]["repeat"], row["reverse"]["repeat"])


def repeat_gaps(group, a, b):
    return [100 * (x - y) for x, y in zip(repeat_scores(group[a]), repeat_scores(group[b]), strict=True)]


def repeated_transfer(groups, records):
    rows = []
    for k, title in style.TITLE.items():
        depth = DEPTH[k.split("-")[0]]
        by_arm = {}
        for a, trials in groups[k].items():
            data = records[k][a]
            n = len(data["order"])
            original = {f: 100 * data["run"]["metrics"][f] for f in FIELDS}
            by_arm[a] = [original]
            for key in retest.PASSES:
                values = row_scores(data, depth, n, trials[key]["scores"])
                delta = {f: values[f] - original[f] for f in FIELDS}
                if (
                    not isclose(values["average"], 100 * trials[key]["repeat"], abs_tol=1e-10)
                    or not isclose(delta["forward_transfer"], 0, abs_tol=1e-10)
                    or not isclose(delta["immediate"], delta["acquisition"], abs_tol=1e-10)
                    or not isclose(delta["average"], delta["immediate"] + (n - 1) / n * delta["bwt"], abs_tol=1e-10)
                ):
                    raise ValueError("Inconsistent transfer scores with the repeated terminal row.")
                by_arm[a].append(values)
        for name in ("final-path", "multi-path", "refinement"):
            a, b = summary.CONTRASTS[name]
            vals = [
                signed(x[f] - y[f]) for f in ("immediate", "bwt") for x, y in zip(by_arm[a], by_arm[b], strict=True)
            ]
            rows.append([title, compare(name), *vals])
    return table(
        ["设置", "对照", "即时 · 主评", "即时 · 正序", "即时 · 逆序", "BWT · 主评", "BWT · 正序", "BWT · 逆序"],
        rows,
        left=2,
    )


def repeats(groups, records):
    rows, gaps, counts = [], [], []
    name = {"forward": "主评 → 正序", "reverse": "主评 → 逆序", "between": "正序 → 逆序"}
    extra = 0
    for k, title in style.TITLE.items():
        for a in LABELS:
            item = groups[k][a]
            raw, fwd, rev = repeat_scores(item)
            rows.append(
                [
                    title,
                    LABELS[a],
                    *[f"{s * 100:.3f}" for s in (raw, fwd, rev)],
                    signed((fwd - raw) * 100),
                    signed((rev - raw) * 100),
                ]
            )
            for key, pair in name.items():
                totals = item[key]["totals"]
                counts.append(
                    [
                        title,
                        LABELS[a],
                        pair,
                        *[f"{totals[field]:,}" for field in ("count", "text", "finish", "score_up", "score_down")],
                    ]
                )
                if key in retest.PASSES:
                    extra += totals["count"]
    if extra != 283056:
        raise ValueError("Missing terminal predictions.")
    for contrast, (a, b) in summary.CONTRASTS.items():
        for k, title in style.TITLE.items():
            values = repeat_gaps(groups[k], a, b)
            gaps.append([compare(contrast), title, *[signed(v) for v in values]])
    return "\n".join(
        [
            "# 末阶段固定权重复测",
            "",
            "[主评与配对结果](overview.md) · [复测定义](../README.md#末阶段检查点复测) · "
            + " · ".join(f"[{v}]({k}/terminal.json)" for k, v in style.TITLE.items()),
            "",
            f"每个底座与基准各启动两个独立 vLLM 进程，使用相同的六个末阶段检查点，合计 {extra:,} 条额外生成。"
            "正序进程的加载顺序为 " + " → ".join(LABELS[a] for a in retest.ORDER) + "，逆序进程相反。"
            "两次复测的任务顺序、题目顺序、批量和生成上限相同。每次加载和生成结束后都核对实际 Q/V 权重。"
            "主评取每条轨迹原始的全量生成，两次复测单列。训练、标定和漂移测量均沿用原记录。",
            "",
            "## 最终分数",
            "",
            "TRACE 用 OP，CRG 用 pass@1。分差以百分点计，使用未舍入值计算。",
            "",
            table(["设置", "配置", "主评", "正序", "逆序", "正序 − 主评", "逆序 − 主评"], rows, left=2),
            "",
            "## 同轮评测中的方法分差",
            "",
            "每列使用该次评测的两组结果相减。两次复测固定训练检查点，进程独立、配置加载顺序相反。物理卡由队列调度，卡号见各组 JSON。多项因素同时变化，分差无法单独归因于加载顺序。",
            "",
            table(["对照", "设置", "主评分差", "正序分差", "逆序分差"], gaps, left=2),
            "",
            "## 即时分数与 BWT 的复测分差",
            "",
            "仅将末阶段一行换成该次复测值，前面各阶段保留主评结果。即时分数只受最后一项任务影响，"
            "BWT 只受其余任务的末阶段分数影响。各列均为同次评测下左侧配置减右侧配置，单位为百分点。"
            "这些差值描述固定检查点下的解码变化。",
            "",
            repeated_transfer(groups, records),
            "",
            "## 逐题一致性",
            "",
            "三种比较各自配对相同的评测题。文本和终止原因按题计。单题升降按箭头方向比较，CRG 记录正误切换。"
            "TRACE 包含连续得分，升降题数不体现变化幅度。OP 对各任务等权平均。",
            "",
            table(["设置", "配置", "配对", "题数", "文本不同", "终止不同", "单题上升", "单题下降"], counts, left=3),
            "",
        ]
    )


def render(manuscript=False, check=False):
    results.development()
    manifest.verify(REPORT)
    source = read(REPORT / "summary.json")
    groups = source["groups"]
    if set(groups) != set(style.TITLE) or (source["draws"], source["seed"]) != (2000, 11):
        raise ValueError("Invalid benchmark or bootstrap coverage.")
    with (REPORT / "cells.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["subset"] == "all"]
    with (REPORT / "directions.csv").open() as f:
        directions = list(csv.DictReader(f))
    files, replays, record_sets = {}, {}, {}
    for m, b in results.GROUPS:
        name = f"{m}-{b}"
        records = {a: results.validated(m, b, a) for a in LABELS}
        record_sets[name] = records
        cells = [r for r in rows if r["model"] == m and r["bench"] == b]
        angles = [r for r in directions if r["model"] == m and r["bench"] == b]
        verify(groups[name], records, cells, angles)
        if (REPORT / name / "terminal.json").exists():
            replays[name] = retest.verified(m, b, records)
        files[REPORT / name / "overview.md"] = detail(groups[name], records, cells, angles)
        for a in DISPLAY:
            files[REPORT / name / f"{a}.md"] = trajectory(records[a], cells)
    files[REPORT / "overview.md"] = overview(groups)
    if (replays or manuscript) and set(replays) != set(groups):
        raise ValueError("Complete the terminal rechecks on all four settings before publishing.")
    if set(replays) == set(groups):
        manifest.verify_retests(REPORT)
        files[REPORT / "terminal.md"] = repeats(replays, record_sets)
        files[REPORT / "overview.md"] += "\n[末阶段固定权重复测](terminal.md)\n"
    if manuscript:
        if manifest.BUNDLE != HERE:
            raise ValueError("The main manuscript refers to the published bundle. Omit --manuscript on a replay.")
        repo = HERE.parents[1]
        paper_path = repo / "paper.md"
        docs_path = repo / "docs/README.md"
        prefix = f"experiments/{HERE.name}/report/"
        files[paper_path] = insert(paper_path.read_text(), paper(groups, prefix))
        files[docs_path] = insert(docs_path.read_text(), links(groups, "../" + prefix))
    for path, text in files.items():
        if check:
            if path.read_text() != text:
                raise ValueError(f"Changed generated text at {path}.")
        else:
            path.write_text(text)
    print(f"Verified {len(files)} documents, including twelve stage matrices.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", action="store_true")
    parser.add_argument("--check", action="store_true")
    flags = parser.parse_args()
    render(flags.manuscript, flags.check)

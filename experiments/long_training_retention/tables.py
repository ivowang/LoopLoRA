"""Render numeric diagnostics as human-readable task tables on main."""

from argparse import ArgumentParser
from pathlib import Path

from .analysis import TRACE, CRG
from .catalog import read_csv, require
from .combine import REPORT, manifest
from .trajectory import FOCUS, matrix, targets, windows

METHODS = {"fisher": "Multi-depth Fisher", "inflora": "InfLoRA"}


def title(tag):
    m, b = tag.split("-")
    return f"{m.capitalize()} × {b.upper()}"


def table(header, rows, left=1):
    def line(vals):
        require(len(header) == len(vals), "Wrong column count")
        return "| " + " | ".join(map(str, vals)) + " |"

    return "\n".join(
        [line(header), line(["---"] * left + ["---:"] * (len(header) - left)), *(line(row) for row in rows)]
    )


def num(x, signed=False):
    if x in ("", None):
        return "—"
    v = float(x)
    if abs(v) < 0.005:
        return "0.00"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def dose(b):
    return f"{int(b) // 1000}k"


def window(r):
    return dose(r["low"]) + " → " + dose(r["high"])


def interval(r, key):
    return f"{num(r[key], True)} [{num(r[key + '_lo'])}, {num(r[key + '_hi'])}]"


def path_table(rows, order):
    values = matrix(rows, order)
    n = len(order)
    return table(
        ["刚学完", *order],
        [[order[k - 1], *[num(values.get((k, i))) for i in range(1, n + 1)]] for k in range(1, n + 1)],
    )


def budget_tables(root, method, tag, order):
    def select(file):
        return [r for r in read_csv(root / file) if r["method"] == method and r["tag"] == tag]

    curves = select("budgets.csv")
    all_tasks = select("tasks.csv")
    tasks = {(r["budget"], r["task"]): r for r in all_tasks}
    require(len(tasks) == len(all_tasks) == len(curves) * len(order), "Missing observations")
    rows = []
    for r in curves:
        peak = " *" if int(r["archived_peak"]) else ""
        rows.append(
            [
                dose(r["budget"]) + peak,
                *[num(r[k]) for k in ("S", "M", "P", "A", "F", "F_old", "loss", "gain")],
                num(r["drift"], True),
            ]
        )
    blocks = [
        "# " + title(tag) + " · " + METHODS[method],
        "[分析总览](overview.md) · [指标与协议](../../../docs/studies/long-training-retention/README.md)",
        "## 按任务等权的开发集得分",
        "星号标在原机串行得分最高的训练预算。S 和 M 是原机串行与混合终点。A 和 P 分别取本机即时与终点。"
        "F = A − P，最后任务的差为零。旧项 F 只平均非末任务。丢分与得分为即时到终点逐题分差的正负两部分的绝对值均值。",
        table(
            [
                "预算",
                "原串行 S",
                "原混合 M",
                "终点 P",
                "即时 A",
                "净遗忘 F",
                "旧项 F",
                "丢分",
                "得分",
                "P − S",
            ],
            rows,
        ),
    ]
    for key, heading in (("A", "各项刚学完时的表现"), ("P", "学完全部任务后的表现"), ("F", "净遗忘")):
        blocks.extend(
            [
                f"## {heading} {key}",
                table(
                    ["预算", *order],
                    [
                        [dose(r["budget"]), *[num(tasks[r["budget"], t][key], key == "F") for t in order]]
                        for r in curves
                    ],
                ),
            ]
        )
    contrasts = select("contrasts.csv")
    blocks.extend(
        [
            "## 预算变化的配对分解",
            "每格为高预算减低预算，方括号内为按提示簇配对的 95% 区间。保留变差时 ΔF 为正。各行满足 ΔP = ΔA − ΔF。"
            "D = ΔF + ΔA 只在 ΔP < 0、ΔA < 0、ΔF > 0 时用于比较两项损失的大小。",
            table(
                ["预算", "ΔP", "ΔA", "ΔF", "D"],
                [
                    [window(r), *[interval(r, k) for k in ("delta_P", "delta_A", "delta_F", "dominance")]]
                    for r in contrasts
                ],
            ),
        ]
    )
    blocks.extend(
        [
            "## 串行和混合的相对变化",
            "S 和 M 来自同一次归档，按同一批开发题配对。Δ(S − M) 为负表示串行减混合的有符号分差降低。"
            "它既可能来自串行分数下降，也可能来自混合分数上升。P − S 衡量同一串行权重的终点复测差。",
            table(
                ["预算", "原串行 ΔS", "原混合 ΔM", "相对分差 Δ(S − M)", "复测差变化 Δ(P − S)"],
                [
                    [window(r), *[interval(r, "delta_" + k) for k in ("S", "M", "advantage", "drift")]]
                    for r in contrasts
                ],
            ),
        ]
    )
    common = select("common-summary.csv")
    blocks.extend(
        [
            "## 刚学完时都答对的二值题",
            "仅含二值评分旧任务。两列失答统计各预算从即时答对到终点答错的题数。新增和恢复按两次终点的相反方向变化计算。"
            "合并率以共同答对题目数为分母，变化为百分点。等权列忽略无共同答对题的任务。空集保留为横线。",
            table(
                ["预算", "题数", "低档失答", "高档失答", "新增", "恢复", "合并率变化", "等权变化"],
                [
                    [
                        window(r),
                        *[r[k] for k in ("common", "lost_at_low", "lost_at_high", "new_losses", "recovered")],
                        interval(r, "pooled_rate") if r["pooled_rate_lo"] else num(r["pooled_rate"], True),
                        num(r["macro_rate"], True),
                    ]
                    for r in common
                ],
            ),
        ]
    )
    return blocks


def fixed_table(rows, tag):
    from .figures import cohort_rows

    scope = cohort_rows(rows, tag)
    text = (
        f"从 32k 起，固定各档刚学完都答对的 {scope[0]['common']} / {scope[0]['eligible']} 道二值旧题。"
        "每道失答对 F 的贡献按所在任务的全部题数和总任务数折算。原机只统计终点错题。"
        "题目按本机串行即时表现筛选，混合模型的错题数不表示遗忘，不能用于两种方法的整体排名。"
    )
    result = table(
        ["预算", "本机失答", "失答率 %", "对 F 的贡献", "原串行错题", "原混合错题"],
        [
            [
                dose(r["budget"]),
                str(r["lost"]),
                num(r["rate"]),
                num(r["fixed_F"]),
                str(r["wrong_S"]),
                str(r["wrong_M"]),
            ]
            for r in scope
        ],
    )
    return "\n\n".join(["## 固定各档都学会的题目", text, result])


def trajectories(root, tag, order):
    rows = [r for r in read_csv(root / "path.csv") if r["tag"] == tag]
    pairs = [r for r in read_csv(root / "stages.csv") if r["tag"] == tag]
    blocks = [
        "## 已学任务的阶段轨迹",
        "每行对应刚学完的任务，每列对应评测任务。横线表示尚未学习，没有在该单元推理。",
    ]
    for b in targets(tag):
        blocks.extend(["### " + dose(b), path_table([r for r in rows if int(r["budget"]) == b], order)])
    blocks.append("### 各训练阶段的分差")
    blocks.append(
        "头两个数字是该阶段全部旧任务的净损失除以总任务数。即时贡献是新任务两档即时分差除以总任务数。"
        "终点贡献等于即时贡献减去旧项损失变化。三列分别加总得到 ΔA、ΔF 和 ΔP。"
    )
    for group, pair in windows():
        if tag != group:
            continue
        chosen = [r for r in pairs if (int(r["low"]), int(r["high"])) == pair]
        require(len(chosen) == len(order), "Incomplete stage contributions")
        blocks.append("#### " + window(chosen[0]) + ("（补充末档）" if pair != FOCUS[tag] else ""))
        blocks.append(
            table(
                ["新任务", *[dose(b) for b in pair], "即时贡献", "旧项损失变化", "终点贡献"],
                [
                    [
                        r["learned"],
                        num(r["low_F"], True),
                        num(r["high_F"], True),
                        *[interval(r, "delta_" + k) for k in "AFP"],
                    ]
                    for r in chosen
                ],
            )
        )
    return blocks


def boundary(low, high, n, stage):
    """Same T-1 old tasks immediately before and after the last training stage."""
    from statistics import fmean

    require(n > 1, "No old task")
    scale = n / (n - 1)
    out = {}
    for label, matrix_ in (("low", low), ("high", high)):
        before, after = (fmean(matrix_[k, i] for i in range(1, n)) for k in (n - 1, n))
        out["before_" + label] = before
        out["after_" + label] = after
        out["loss_" + label] = before - after
        require(abs(before - after - scale * float(stage[label + "_F"])) < 1e-8, "Stage loss mismatch")
    for key in ("before", "after", "loss"):
        out["delta_" + key] = out[key + "_high"] - out[key + "_low"]
    require(abs(out["delta_loss"] - scale * float(stage["delta_F"])) < 1e-8, "Boundary loss mismatch")
    for suffix in ("lo", "hi"):
        out["delta_loss_" + suffix] = float(stage["delta_F_" + suffix]) * scale
        if "family_F_" + suffix in stage:
            out["family_loss_" + suffix] = float(stage["family_F_" + suffix]) * scale
    return out


def boundary_report(report):
    from .measure import write_csv

    paths = read_csv(report / "path.csv")
    stages = read_csv(report / "stages.csv")
    rows, data = [], []
    for tag, (a, b) in windows():
        order = TRACE if tag.endswith("trace") else CRG
        n = len(order)
        mats = [
            matrix([r for r in paths if r["tag"] == tag and int(r["budget"]) == budget], order)
            for budget in (a, b)
        ]
        (stage,) = [
            r
            for r in stages
            if r["tag"] == tag and (int(r["low"]), int(r["high"]), int(r["stage"])) == (a, b, n)
        ]
        scores = boundary(*mats, n, stage)
        data.append(dict(tag=tag, low=a, high=b, last_task=order[-1], old_tasks=n - 1, **scores))
        rows.append(
            [
                title(tag),
                window(stage),
                *[
                    num(scores["before_" + key]) + " → " + num(scores["after_" + key])
                    for key in ("low", "high")
                ],
                num(scores["delta_before"], True),
                num(scores["delta_after"], True),
                interval(scores, "delta_loss"),
                "[" + num(scores["family_loss_lo"]) + ", " + num(scores["family_loss_hi"]) + "]",
            ]
        )
    write_csv(report / "last-stage.csv", data)
    return table(
        [
            "组别",
            "预算",
            "低档训练前 → 后",
            "高档训练前 → 后",
            "训练前分差",
            "训练后分差",
            "净损失变化",
            "39 项同时区间",
        ],
        rows,
    )


def build(report):
    registry = manifest(REPORT / "weights.jsonl")
    scores = read_csv(report / "budgets.csv")
    keys = {f"{r['method']}/{r['tag']}/{r['budget']}" for r in scores}
    require(len(scores) == len(registry) and keys == registry.keys(), "Cannot publish incomplete cohort")
    names = []
    for tag in FOCUS:
        links = []
        order = TRACE if tag.endswith("trace") else CRG
        for method in METHODS:
            txt = budget_tables(report, method, tag, order)
            if method == "fisher":
                txt.append(fixed_table(read_csv(report / "fixed-cohort.csv"), tag))
                txt.extend(trajectories(report, tag, order))
            name = f"{tag}-{method}.md"
            links.append(f"[{METHODS[method]}]({name})")
            (report / name).write_text("\n\n".join(txt) + "\n", encoding="utf-8")
        names.append([title(tag), *links, "、".join(map(dose, targets(tag)))])
    lines = [
        "# 长程训练的开发集分数与阶段轨迹",
        "[方法与读图](../../../docs/studies/long-training-retention/README.md) · [复算步骤](../README.md) · [原始曲线](archived.csv)",
        "共 56 条分别训练的串行轨迹。每条预算曲线使用种子 101。各页含完整预算表、即时表现、终点表现、净遗忘、预算差分和共同答对子集。"
        "Multi-depth Fisher 页另含各选定预算的阶段表。静态 InfLoRA 在本次快照中尚无峰后预算。",
        table(["模型及基准", "串行方法一", "串行方法二", "补评中间阶段的预算"], names),
        "另有[静态 InfLoRA 在 Ouro CRG 的 128k 和 256k 完整阶段矩阵](inflora-ouro-crg/README.md)。"
        "这是后续归档的原机结果，在独立目录汇总，不拼接到首批曲线上。",
        "## 最后一项训练前后，同一批旧任务的表现",
        "TRACE 的最后一项为 20Minuten，CRG 为 ab。两次均分只取前 7 或 9 项。分差为高预算减低预算。"
        "净损失变化等于训练前分差减训练后分差，亦等于末阶段旧项损失变化乘 T/(T−1)。"
        "净损失变化后的方括号为逐项配对 95% 区间，末列为全部 39 项非首阶段旧任务损失变化的同时 95% 区间。[未舍入数值](last-stage.csv)",
        boundary_report(report),
        "## 图与数值文件",
        " · ".join(
            f"[{title}](figures/{name}.pdf)"
            for name, title in [
                ("changes", "峰后分解"),
                ("fixed-cohort", "固定题目的失答"),
                ("loss-gain", "丢分与得分"),
                ("trace-tasks", "TRACE 分任务"),
                ("crg-tasks", "CRG 分任务"),
                ("trace-last", "Ouro TRACE 末档"),
                ("trace-stages", "TRACE 逐阶段"),
                ("crg-stages", "CRG 逐阶段"),
                ("all-budgets", "完整预算"),
                ("long-budgets", "长程区间"),
                ("inflora-budgets", "InfLoRA"),
            ]
        ),
        "[预算均分](budgets.csv) · [逐任务](tasks.csv) · [两档差分](contrasts.csv) · [剔除任务](by-task.csv) · "
        "[共同答对](common-correct.csv) · [失答率](common-summary.csv) · [失答剔除](common-loo.csv) · [自然停止子集](uncapped.csv)",
        "[固定题目](fixed-cohort.csv) · [固定题目的净遗忘贡献](fixed-contribution.csv) · "
        "[留出检验](held-out.csv) · [选峰计数](selection.csv) · [阶段得分](path.csv) · [逐次转移](transitions.csv) · [阶段贡献](stages.csv)",
        "[权重](weights.jsonl) · [开发题摘要](splits.csv) · [主分析回执](receipts.csv) · [主分析逐题数值](observations.csv.gz) · "
        "[新增阶段回执](intermediate.csv) · [新增阶段逐题数值](intermediate-items.csv.gz)",
    ]
    (report / "overview.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, default=REPORT)
    opt = cli.parse_args()
    build(opt.report)

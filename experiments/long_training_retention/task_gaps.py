"""Compare matched mixed checkpoints to acquisition and terminal scores, without pooling experiments."""

from collections import defaultdict
import csv
import gzip
from math import isclose
from pathlib import Path

import numpy as np

from .analysis import BINARY, CRG, TRACE, clustered, extract, load_table
from .catalog import TAGS, require
from .measure import write_csv
from .paired_history import contributions
from .tables import table

REPORT = Path(__file__).resolve().parent / "report"
OUT = REPORT / "learning-gaps"
SHORT = "seed11-test"
LONG = "seed101-dev"
LABELS = {
    "lora": "LoRA",
    "inflora": "InfLoRA",
    "final-fisher": "Final Fisher",
    "ours-rank8": "Multi-depth Fisher 8",
    "ours-rank32": "Multi-depth Fisher 32",
    "without-fisher": "无 Fisher 的分支",
    "o-lora": "O-LoRA",
    "sd-lora": "SD-LoRA",
}
FIELDS = ("M_P", "M_A", "F", "drift", "M_S", "immediate_minus_forgetting")


def pairs(values):
    """M−S = (M−A) + (A−P) + (P−S). A and P must use the same backend."""
    require(
        values.ndim == 2 and values.shape[1] == 4 and len(values) and np.all((0 <= values) & (values <= 100)),
        "Invalid scores",
    )
    m, a, p, s = values.T
    return np.column_stack((m - p, m - a, a - p, p - s, m - s, (m - a) - (a - p)))


def signs(scores):
    x = np.asarray(scores)
    require(x.ndim == 1 and x.size > 0 and np.isfinite(x).all(), "Invalid task gaps")
    return np.maximum(x, 0).mean(), np.maximum(-x, 0).mean()


BRANCH = ("A", "F", "P", "loss", "gain", "trim_P", "pre", "learn", "trim_F")


def paired_branch_effect(protected, plain):
    require(
        protected.shape == plain.shape
        and plain.ndim == 2
        and plain.shape[1] == 8
        and len(plain)
        and np.array_equal(protected[:, [0, 4]], plain[:, [0, 4]]),
        "Mismatched mixed control or prompt cluster",
    )

    def extract_values(x):
        a, p, tp, pre = x[:, [1, 2, 6, 7]].T
        require(np.isfinite(pre).all() and np.all((pre >= 0) & (pre <= 100)), "Missing pre-stage readout")
        return np.column_stack((a, a - p, p, np.maximum(0, a - p), np.maximum(0, p - a), tp, pre, a - pre))

    return extract_values(protected) - extract_values(plain)


def branch_contrasts(panels):
    total, by_task = [], []
    for (split, tag, budget, arm), tasks in panels.items():
        if split != SHORT or arm not in ("final-fisher", "ours-rank8"):
            continue
        baseline = panels[split, tag, budget, "without-fisher"]
        order = TRACE if tag.endswith("trace") else CRG
        estimates, reps, detail = [], [], []
        base = dict(tag=tag, budget=budget, method=LABELS[arm])
        for i, t in enumerate(order):
            delta = paired_branch_effect(tasks[t], baseline[t])
            trim_f = (tasks[t][:, 5] - baseline[t][:, 5]) - delta[:, 5]
            x = np.column_stack((delta, trim_f))
            require(
                np.allclose(x[:, 2], x[:, 0] - x[:, 1])
                and np.allclose(x[:, 1], x[:, 3] - x[:, 4])
                and np.allclose(x[:, 0], x[:, 6] + x[:, 7]),
                "Inconsistent paired score change",
            )
            estimates.append(x.mean(0))
            reps.append(clustered(x, tasks[t][:, 4], n=2000, seed=1100 + 10 * len(order) + i))
            row = base | dict(task=t, n=len(x), **dict(zip(BRANCH, estimates[-1], strict=True)))
            add_bounds(row, reps[-1], BRANCH)
            detail.append(row)
        contributions(detail, ("A", "F", "P", "pre", "learn"))
        by_task.extend(detail)
        row = base | dict(zip(BRANCH, np.mean(estimates, 0), strict=True))
        add_bounds(row, np.mean(reps, 0), BRANCH)
        total.append(row)
    require(len(total) == 8 and len(by_task) == 72, "Incomplete Fisher control pairs")
    return total, by_task


def inputs(*, add_later_scores=False):
    panels = defaultdict(lambda: defaultdict(list))
    for split, file in [(SHORT, OUT / "fixed.csv.gz"), (LONG, REPORT / "inflora-budgets/items.csv.gz")]:
        with gzip.open(file, "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                tag, k, t = r["tag"], int(r["budget"]), r["task"]
                arm = r["arm"] if split == SHORT else "inflora"
                segment = panels[split, tag, k, arm][t]
                if split == SHORT:
                    require(r["M"] == r["trim_M"], "Recompute mixed whitespace effect")
                require(
                    int(r["item"]) == len(segment)
                    and (TRACE if tag.endswith("trace") else CRG)[int(r["position"]) - 1] == t,
                    "Changed task or item order",
                )
                segment.append(
                    [float(r[key]) for key in ("M", "A", "P", "P", "cluster", "trim_A", "trim_P")]
                    + [float(r["pre"]) if r["pre"] else np.nan]
                    + ([float(r["best_after_A"])] if add_later_scores and split == LONG else [])
                )
    for key, tasks in panels.items():
        yield key, {t: np.asarray(block) for t, block in tasks.items()}
    for (arm, tag), panel in load_table(REPORT / "observations.csv.gz").items():
        if arm != "fisher":
            continue
        for k in sorted(panel):
            if k < 64:
                continue
            cells = {}
            for t in panel[k]:
                scores, ids, details = extract(panel, t, [k])
                cells[t] = np.column_stack(
                    (
                        scores[:, 0, [3, 0, 1, 2]],
                        ids,
                        details["trim_A"],
                        details["trim_P"],
                        np.full(len(ids), np.nan),
                    )
                )
            yield (LONG, tag, k * 1000, "ours-rank8"), cells


def add_bounds(row, samples, fields=FIELDS):
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    for name, (lo, hi) in zip(fields, bounds.T, strict=True):
        row[name + "_lo"], row[name + "_hi"] = lo, hi


def stats(key, cells):
    split, tag, budget, arm = key
    order = TRACE if tag.endswith("trace") else CRG
    require(set(cells) == set(order) and tag in TAGS, "Incomplete tasks")
    n = len(order)
    base = dict(panel=split, tag=tag, budget=budget, method=LABELS[arm])
    draws = 2000 if split == SHORT else 20000
    boot = np.zeros((draws, len(FIELDS)))
    detail = []
    for i, t in enumerate(order, 1):
        data = cells[t]
        m, a, p, s, ids, ta, tp, before = data.T
        size = (
            ((2000, 496, 692, 2000, 2000, 81, 325, 200) if order == TRACE else (400,) * 10)
            if split == SHORT
            else ((256, 256, 256, 256, 256, 41, 162, 200) if order == TRACE else (256,) * 10)
        )
        require(
            len(data) == size[i - 1] and set(ids) == set(range(len(set(ids)))),
            "Incorrect panel size or clusters",
        )
        if split == SHORT:
            require(np.isfinite(before).all() and np.array_equal(p, s), "Original stage scores are required")
        require(i != n or np.array_equal(a, p), "Last stage cannot forget its own task")
        require(np.all(np.isfinite(before)) or np.all(np.isnan(before)), "Missing partial baseline")
        values = pairs(data[:, :4])
        binary = t in BINARY
        if binary:
            require(
                set(np.unique(data[:, :4])) <= {0.0, 100.0}
                and set(before[np.isfinite(before)]) <= {0.0, 100.0},
                "Continuous binary grade",
            )
        record = base | dict(
            position=i,
            task=t,
            n=len(a),
            clusters=len(set(ids)),
            **dict(zip("MAPS", data[:, :4].mean(0), strict=True)),
            **dict(zip(FIELDS, values.mean(0), strict=True)),
        )
        record.update(
            pre=None if np.isnan(before).all() else before.mean(),
            learn=None if np.isnan(before).all() else a.mean() - before.mean(),
            loss=np.maximum(0, a - p).mean(),
            gain=np.maximum(0, p - a).mean(),
            lost=int((a > p).sum()) if binary else None,
            gained=int((p > a).sum()) if binary else None,
            trim_A=ta.mean(),
            trim_P=tp.mean(),
            trim_F=(ta - tp).mean(),
        )
        samp = clustered(
            values, ids, n=draws, seed=10100 + n * 10 + i - 1 if split == LONG else 1100 + n * 10 + i - 1
        )
        boot += samp / n
        add_bounds(record, samp)
        detail.append(record)
    contributions(detail, ("M_A", "F", "M_P"))
    avg = base | dict(tasks=n, questions=sum(d["n"] for d in detail), draws=draws)
    for label in ("M", "A", "P", "S", *FIELDS, "loss", "gain", "trim_A", "trim_P", "trim_F"):
        avg[label] = np.mean([d[label] for d in detail])
    for field in ("M_A", "F", "M_P"):
        avg[field + "_pos"], avg[field + "_neg"] = signs([d[field] for d in detail])
    require(
        isclose(avg["M_S"], avg["M_A"] + avg["F"] + avg["drift"], abs_tol=1.0e-8)
        and isclose(avg["F"], avg["loss"] - avg["gain"], abs_tol=1.0e-8),
        "Unreconciled macro gaps",
    )
    add_bounds(avg, boot)
    return avg, detail


def title(tag):
    a, b = tag.split("-")
    return a.title() + " " + b.upper()


def render(rows, tasks, branch):
    def fmt(v):
        return "—" if v is None else f"{v:.2f}"

    def gap(v):
        return "—" if v is None else f"{v:+.2f}"

    def budget(r):
        return f"{r['budget'] / 1000:g}k"

    desc = [
        "# 同预算的混合终点、即时成绩与最终成绩",
        "[各任务](tasks.csv) · [各项均值和区间](summary.csv) · [复算程序](../../task_gaps.py) · "
        "[高预算 InfLoRA 原机轨迹](../inflora-budgets/README.md) · [混合对照](../../../mixed-lora-seed11/report/comparison.md)",
        "M 为同预算混合 LoRA 终点。A 取每一项刚学完的读出，P 取同一评测环境下的顺序训练终点。"
        "A 由一条训练轨迹的不同检查点构成。S 是该轨迹在原机的终点。每任务等权，末任务的 A − P 为零，仍计入分母。"
        "按题有 M − S = (M − A) + (A − P) + (P − S)。正的 M − A 表示刚学完低于混合终点。"
        "正的 F = A − P 表示后续净丢分。混合可以访问全部任务，因此 M − A 包含训练顺序、正负迁移、适配器和优化等差异。",
        "在原机同时测量即时和终点的行中，P 与 S 共用同一份预测。种子 101 的 Multi-depth Fisher 使用 A800 的 A、P，"
        "原机归档的 M、S。该组 M − A 跨评测环境，原机终点差以 M − S 为准，另列复测差 P − S。",
        "CSV 中的区间在每个任务内按提示簇重抽，所有时点使用同一批抽样。固定预算用截断后 token，重复 2,000 次。"
        "高预算用规范化文本，重复 20,000 次。95% 分位区间未校正多重比较，仅反映给定轨迹的题目抽样。"
        "每项的正、负部分先分别平均，对应 pos、neg 两列，二者之差还原净值。loss、gain 先逐题再逐任务计算。"
        "immediate_minus_forgetting 是 (M − A) − F，随两项分差一同配对重抽。"
        "逐项剔除只改变评测列。两个设置的种子、划分、解码与步数均不同，以下分开列示。",
        "[10 页分项图和配对区间](task-gaps.pdf) · [256k 总览](high-budget.png) · "
        "[Ouro TRACE 八项](trace-256k.png) · [固定预算同结构对照](same-structure.png)",
        "[同一道题上，混合领先的分数何时丢失](paths.md) · [双向分差的 9 页图](paths.pdf) · [共同答对题的失答计数](binary-by-task.csv)",
        "[Ouro CRG 只混合前 i 项的参照](prefix.md) · [五档预算、十项任务的分差](prefix-by-task.csv)",
        "[CRG 答对题交集与倒水题的动作分解](crg-histories.md) · [单页图](crg-histories.pdf)",
        " · ".join(f"[{title(tag)} 逐项表]({tag}.md)" for tag in TAGS),
    ]
    for split, caption in ((LONG, "种子 101 的开发集，完整轨迹从 64k 起"), (SHORT, "种子 11 的固定预算测试集")):
        part = [r for r in rows if r["panel"] == split]
        desc.extend(
            [
                "## " + caption,
                table(
                    ["底座及基准", "预算", "方法", "M", "A", "P", "M − A", "F", "P − S", "M − S"],
                    [
                        [
                            title(r["tag"]),
                            budget(r),
                            r["method"],
                            *[fmt(r[k]) for k in "MAP"],
                            *[gap(r[k]) for k in ("M_A", "F", "drift", "M_S")],
                        ]
                        for r in part
                    ],
                    left=3,
                ),
            ]
        )

    def ci(r, k):
        return f"{r[k]:+.2f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"

    desc.extend(
        [
            "## 种子 11 的同结构 Fisher 对照",
            "下表为各自启用 Fisher 减无 Fisher，两边均为每任务新增秩 8 分支。"
            "A 为即时成绩，P 为最终成绩，F 为 A − P。ΔF 为负时旧任务净损失减少。"
            "每次重抽提示簇时配对两条轨迹，区间按上文固定预算口径。"
            "两边各自训练整条流，后续任务开始前的权重随之变化。"
            "[逐任务贡献与剔除](fisher-tasks.csv) · [完整分差](fisher.csv)",
            table(
                ["底座及基准", "方法", "Δ开训前", "Δ段内", "ΔA", "ΔF", "ΔP", "Δ丢分", "Δ得分"],
                [
                    [
                        title(r["tag"]),
                        r["method"],
                        gap(r["pre"]),
                        gap(r["learn"]),
                        *[ci(r, k) for k in ("A", "F", "P")],
                        gap(r["loss"]),
                        gap(r["gain"]),
                    ]
                    for r in branch
                ],
                left=2,
            ),
        ]
    )
    (OUT / "README.md").write_text("\n\n".join(desc) + "\n")
    for tag in TAGS:
        parts = [
            "# " + title(tag) + " 逐任务分解",
            "[指标、设置与总表](README.md) · [全部数值与区间](tasks.csv)",
            "M、A、P、S 分别为同预算混合终点、刚学完、同环境顺序终点、原机顺序终点。"
            "前为本项开始前的分数，段内为 A 减前。仅列入有对应读出的档案。固定预算的首项由冻结底座计分。"
            "二值任务的丢题与得题按同一批题从 A 到 P 的变化计数。",
        ]
        for r in rows:
            if r["tag"] != tag:
                continue
            block = [x for x in tasks if all(x[k] == r[k] for k in ("panel", "tag", "budget", "method"))]
            parts += [
                f"## {r['panel']} {budget(r)} {r['method']}",
                table(
                    [
                        "任务",
                        "题数",
                        "前",
                        "段内",
                        "M",
                        "A",
                        "P",
                        "M − A",
                        "A − P",
                        "P − S",
                        "M − S",
                        "丢题 / 得题",
                    ],
                    [
                        [
                            x["task"],
                            x["n"],
                            fmt(x["pre"]),
                            gap(x["learn"]),
                            *[fmt(x[k]) for k in "MAP"],
                            *[gap(x[k]) for k in ("M_A", "F", "drift", "M_S")],
                            "—" if x["lost"] is None else f"{x['lost']} / {x['gained']}",
                        ]
                        for x in block
                    ],
                    left=1,
                ),
            ]
        (OUT / f"{tag}.md").write_text("\n\n".join(parts) + "\n")


def main():
    table_rows, tasks = [], []
    panels = dict(inputs())
    for key, cells in sorted(
        panels.items(), key=lambda a: (a[0][0], TAGS.index(a[0][1]), a[0][2], list(LABELS).index(a[0][3]))
    ):
        avg, detail = stats(key, cells)
        table_rows.append(avg)
        tasks.extend(detail)
    require(len(table_rows) == 54 and len(tasks) == 490, "Missing or extra comparison")
    write_csv(OUT / "summary.csv", table_rows)
    write_csv(OUT / "tasks.csv", tasks)
    branch, detail = branch_contrasts(panels)
    write_csv(OUT / "fisher.csv", branch)
    write_csv(OUT / "fisher-tasks.csv", detail)
    render(table_rows, tasks, branch)


if __name__ == "__main__":
    main()

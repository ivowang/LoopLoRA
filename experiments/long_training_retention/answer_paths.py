"""Disjoint score intervals for mixed, acquired and final performance on the very same prompt."""

import csv
import numpy as np

from .analysis import BINARY, CRG, TRACE, clustered
from .catalog import require
from .measure import write_csv
from .tables import table
from .task_gaps import OUT, LABELS, LONG, SHORT, inputs, title

NAMES = tuple(f"map_{i:03b}" for i in range(8))


def partition(scores):
    """Measure all eight joint threshold events in score points, columns ordered as binary MAP."""
    require(
        scores.ndim == 2 and scores.shape[1] == 3 and len(scores) and np.all((0 <= scores) & (scores <= 100)),
        "Expected a nonempty [item, mixed/acquired/final] score matrix in [0,100]",
    )
    m, a, p = scores.astype(float).T
    out = np.column_stack(
        (
            100 - scores.max(1),
            p - np.maximum(m, a),
            a - np.maximum(m, p),
            np.minimum(a, p) - m,
            m - np.maximum(a, p),
            np.minimum(m, p) - a,
            np.minimum(m, a) - p,
            scores.min(1),
        )
    ).clip(min=0)
    bits = np.array([[i >> 2, (i >> 1) & 1, i & 1] for i in range(8)])
    require(
        np.allclose(out.sum(1), 100)
        and np.allclose(out @ bits, scores)
        and np.allclose(out[:, 4] + out[:, 6], np.maximum(m - p, 0))
        and np.allclose(out[:, 1] + out[:, 3], np.maximum(p - m, 0)),
        "Unreconciled joint threshold events",
    )
    return out


def newly_lost(scores, prior):
    """The portion of 110 that did not reach the same score threshold before this task."""
    require(prior.shape == (len(scores),) and np.all((0 <= prior) & (prior <= 100)), "Bad pre-task values")
    m, a, p = scores.astype(float).T
    return (np.minimum(m, a) - np.maximum(p, prior)).clip(min=0)


def share(profile):
    """Percentage of all gross mixed-only points that were attained at acquisition."""
    denom = profile[..., 4] + profile[..., 6]
    return np.divide(
        100 * profile[..., 6], denom, out=np.full_like(denom, np.nan, dtype=float), where=denom > 0
    )


def interval(samples):
    return np.quantile(samples, [0.025, 0.975])


def two_readouts(profile):
    """Per-item oracle restricted to the two observed sequential outputs, and M minus that score."""
    best = profile[..., 1:4].sum(axis=-1) + profile[..., 5:8].sum(axis=-1)
    residual = profile[..., 4] - profile[..., 1:4].sum(axis=-1)
    return best, residual


def describe(avg):
    row = dict(zip(NAMES, avg, strict=True))
    fraction = share(avg)
    best, residual = two_readouts(avg)
    return row | dict(
        mixed_only=avg[4] + avg[6],
        sequential_only=avg[1] + avg[3],
        share_110_pct=None if np.isnan(fraction) else float(fraction),
        net=avg[4] + avg[6] - avg[1] - avg[3],
        best_AP=best,
        M_best_AP=residual,
    )


def analyze(key, tasks):
    split, tag, budget, arm = key
    order = TRACE if tag.endswith("trace") else CRG
    short = split == SHORT
    draws = 2000 if short else 20000
    base = dict(panel=split, tag=tag, budget=budget, method=LABELS[arm])
    require(set(tasks) == set(order), "Incomplete task stream")
    boot = np.zeros((draws, 8))
    post = split == LONG and arm == "inflora"
    later_boot = np.zeros(draws)
    later_fields = ("best_after_A", "M_best_after_A", "M_best_after_A_lo", "M_best_after_A_hi")
    avg = np.zeros(8)
    detail = []
    for i, t in enumerate(order):
        data = tasks[t]
        scores, ids, prior = data[:, :3], data[:, 4], data[:, 7]
        group = partition(scores)
        fresh = None
        if np.isfinite(prior).all():
            fresh = newly_lost(scores, prior)
            require(np.all(fresh <= group[:, 6] + 1e-9), "New loss must be part of 110")
        else:
            require(
                split == LONG and (arm == "ours-rank8" or i == 0) and np.isnan(prior).all(),
                "Missing pre-stage scores",
            )
        if t in BINARY:
            require(np.isin(group, [0, 100]).all(), "Fractional score in a binary task")
        detail.append(
            base
            | dict(
                position=i + 1,
                task=t,
                n=len(scores),
                binary=t in BINARY,
                **describe(group.mean(0)),
                new_110=fresh.mean() if fresh is not None else None,
            )
        )
        if i == len(order) - 1:
            require(np.array_equal(scores[:, 1], scores[:, 2]), "A and P must be identical for the last task")
            old_avg = avg * (len(order) / (len(order) - 1))
            old_share = share(boot)
        avg += group.mean(0) / len(order)
        seed = (1100 if short else 10100) + len(order) * 10 + i
        detail[-1].update(dict.fromkeys(later_fields))
        if post:
            best = data[:, 8]
            two = scores[:, 1:3].max(1)
            require(
                np.all((best >= two) & (best <= 100)) and (i < len(order) - 2 or np.array_equal(best, two)),
                "Unexpected post-training score",
            )
            residual = scores[:, 0] - best
            resampled = clustered(np.column_stack([group, residual]), ids, n=draws, seed=seed)
            later_boot += resampled[:, 8] / len(order)
            detail[-1].update(
                dict(
                    zip(later_fields, (best.mean(), residual.mean(), *interval(resampled[:, 8])), strict=True)
                )
            )
            resampled = resampled[:, :8]
        else:
            resampled = clustered(group, ids, n=draws, seed=seed)
        fractions = share(resampled)
        bounds = interval(fractions) if np.isfinite(fractions).all() else (None, None)
        detail[-1].update(share_110_lo=bounds[0], share_110_hi=bounds[1])
        detail[-1]["M_best_AP_lo"], detail[-1]["M_best_AP_hi"] = interval(two_readouts(resampled)[1])
        boot += resampled / len(order)
    row = base | describe(avg)
    row.update(dict.fromkeys(later_fields))
    if post:
        row.update(
            dict(
                zip(
                    later_fields,
                    (*[np.mean([r[f] for r in detail]) for f in later_fields[:2]], *interval(later_boot)),
                    strict=True,
                )
            )
        )
    boot_share = share(boot)
    require(np.isfinite(boot_share).all(), "Zero mixed-only denominator in an aggregate draw")
    row["share_110_lo"], row["share_110_hi"] = interval(boot_share)
    row["M_best_AP_lo"], row["M_best_AP_hi"] = interval(two_readouts(boot)[1])
    require(np.isfinite(old_share).all(), "Zero mixed-only denominator for the old tasks")
    row["old_share_110_pct"] = float(share(old_avg))
    row["old_share_110_lo"], row["old_share_110_hi"] = interval(old_share)
    row["old_net"] = describe(old_avg)["net"]
    for i in (4, 6):
        row[NAMES[i] + "_lo"], row[NAMES[i] + "_hi"] = interval(boot[:, i])
    row["new_110"] = np.mean([r["new_110"] for r in detail]) if short else None
    # Archived M is invariant to whitespace trimming in the fixed-budget panels.
    if short:
        trim = np.mean([partition(tasks[t][:, [0, 5, 6]]).mean(0) for t in order], axis=0)
        row["trim_100"], row["trim_110"], row["trim_share_110_pct"] = trim[4], trim[6], float(share(trim))
    else:
        row["trim_100"], row["trim_110"], row["trim_share_110_pct"] = None, None, None
    return row, detail


def validate(ref, row):
    x = np.array([row[name] for name in NAMES])
    seq = (x[4] + x[5] - x[2] - x[3], x[2] + x[6] - x[1] - x[5], row["net"], x[2] + x[6], x[1] + x[5])
    require(
        all(row[k] == ref[k] for k in ("panel", "tag", "method"))
        and row["budget"] == int(ref["budget"])
        and row.get("task") == ref.get("task")
        and abs(row["best_AP"] - float(ref["P"]) - float(ref["loss"])) < 1e-8
        and abs(row["best_AP"] - float(ref["A"]) - float(ref["gain"])) < 1e-8
        and abs(row["M_best_AP"] - float(ref["M"]) + row["best_AP"]) < 1e-8
        and np.allclose(seq, [float(ref[k]) for k in ("M_A", "F", "M_P", "loss", "gain")], rtol=0, atol=1e-8),
        "Mismatch against task_gaps",
    )


def matched_binary(left, right):
    """Raw counts on the full matched set and two outcome-dependent subsets."""
    require(
        left.shape == right.shape
        and left.ndim == 2
        and left.shape[1] == 8
        and len(left)
        and np.array_equal(left[:, [0, 4]], right[:, [0, 4]])
        and all(np.isin(x[:, [0, 1, 2, 7]], [0, 100]).all() for x in [left, right]),
        "Expected matching binary panels with the same mixed scores and prompt groups",
    )
    m, la, lp, u = left[:, [0, 1, 2, 7]].astype(bool).T
    ra, rp = right[:, [1, 2]].astype(bool).T
    both = la & ra
    lost = m & la & ~lp
    counts = dict(
        mixed=m,
        left_A=la,
        right_A=ra,
        left_P=lp,
        right_P=rp,
        left_only=la & ~ra,
        right_only=ra & ~la,
        both=both,
        both_lost_left=both & ~lp,
        both_lost_right=both & ~rp,
        left_110=lost,
        left_new_110=lost & ~u,
        right_final_on_left_110=lost & rp,
        right_both_on_left_110=lost & ra & rp,
        right_both_on_left_new_110=lost & ~u & ra & rp,
    )
    return {"n": len(left)} | {k: int(v.sum()) for k, v in counts.items()}


def binary_tables(samples):
    detail, sums = [], []
    for (split, tag, budget, arm), tasks in samples.items():
        if split != SHORT or arm not in ("inflora", "ours-rank8", "final-fisher"):
            continue
        for base in ["lora"] if arm == "inflora" else ["lora", "without-fisher"]:
            left = samples[split, tag, budget, base]
            order = TRACE if tag.endswith("trace") else CRG
            ids = dict(panel=split, tag=tag, budget=budget, left=LABELS[base], right=LABELS[arm])
            group = []
            for t in order:
                if t in BINARY:
                    counts = matched_binary(left[t], tasks[t])
                    group.append(counts)
                    detail.append(ids | dict(task=t) | counts)
            totals = {k: sum(r[k] for r in group) for k in group[0]}
            last = group[-1] if order[-1] in BINARY else {}
            require(not last.get("both_lost_left") and not last.get("both_lost_right"), "Loss on last task")
            sums.append(
                ids | dict(tasks=len(group)) | totals | dict(old_both=totals["both"] - last.get("both", 0))
            )
    require(len(sums) == 20 and len(detail) == 150, "Incomplete binary pairs")
    return sums, detail


def main():
    samples = dict(inputs(add_later_scores=True))
    comparisons, pairs = binary_tables(samples)
    summary, detail = [], []
    inv = {label: k for k, label in LABELS.items()}
    with (OUT / "summary.csv").open() as fp:
        for ref in csv.DictReader(fp):
            key = ref["panel"], ref["tag"], int(ref["budget"]), inv[ref["method"]]
            row, task_rows = analyze(key, samples.pop(key))
            validate(ref, row)
            summary.append(row)
            detail.extend(task_rows)
    with (OUT / "tasks.csv").open() as fp:
        for ref, row in zip(csv.DictReader(fp), detail, strict=True):
            validate(ref, row)
    require(not samples and len(summary) == 54 and len(detail) == 490, "Missing trajectory")
    write_csv(OUT / "paths.csv", summary)
    write_csv(OUT / "paths-by-task.csv", detail)
    write_csv(OUT / "binary-counts.csv", comparisons)
    write_csv(OUT / "binary-by-task.csv", pairs)
    render(summary, detail, comparisons)


def render(rows, detail, comparisons):
    def block(r):
        return [title(r["tag"]), f"{r['budget'] / 1000:g}k", r["method"]]

    def fmt(y):
        return "—" if y is None else f"{round(float(y), 10):.2f}"

    def scores(r):
        return [fmt(r[k]) for k in ("map_100", "map_110", "map_011", "map_001", "net")]

    text = [
        "# 混合终点领先的部分，顺序模型刚学完时拿到过多少",
        "[均值分解](README.md) · [9 页分解图](paths.pdf) · [54 组完整统计](paths.csv) · [490 行逐任务数据](paths-by-task.csv) · [计算脚本](../../answer_paths.py)",
        "对同一道题，按混合终点 M、顺序即时 A、顺序终点 P 的次序记录三次结果。混合是独立训练的参照。"
        "例如 110 表示混合答对、顺序模型刚学完答对、最终答错。100 表示混合答对、顺序模型这两次都错。"
        "这两类合起来是混合一侧的全部优势。011 和 001 是顺序一侧的全部优势。两侧相减为 M − P。",
        table(
            ["代码", "混合", "顺序即时", "顺序终点", "含义"],
            [
                ["100", "对", "错", "错", "即时未得，最终仍未得"],
                ["110", "对", "对", "错", "即时曾得，后来丢失"],
                ["011", "错", "对", "对", "即时独有的优势保留到最终"],
                ["001", "错", "错", "对", "顺序模型后来取得的优势"],
                ["010", "错", "对", "错", "即时独有的优势随后消失"],
                ["101", "对", "错", "对", "即时缺失，最终追上"],
                ["111", "对", "对", "对", "三者均得"],
                ["000", "错", "错", "错", "三者均未得"],
            ],
            left=5,
        ),
        "二值任务以每种组合的题数除以本任务题数，乘 100。MeetingBank、Py150 和 20Minuten 为连续指标。"
        "对同一道题，在 0 到 100 之间取相同阈值，记录 M、A、P 中哪些值超过它。各组合的区间长度就是对应分数。"
        "例如三次为 80、70、20 时，100 对应 10 分，110 对应 50 分，111 和 000 各对应 20 分。连续指标在此只表示分值高低，不能解释为逐条事实的记忆。",
        "对一道题，100 项为 $[M-\\max(A,P)]_+$，110 项为 $[\\min(M,A)-P]_+$，两项之和是 $[M-P]_+$。"
        "正部函数 $[x]_+=\\max(x,0)$。表内先在每项任务内取平均，再对全部任务等权。"
        "最右列是 110 除以 100 与 110 两项之和，表示混合单侧优势中顺序即时也拿到过的比例。"
        "这个分母没有减去顺序一侧的优势。净遗忘 F 另包含 010 并扣除 001 和 101。"
        "例如混合和顺序终点即使同分，逐题也可以各有优势。",
        "区间为条件于给定轨迹的配对提示簇重抽 95% 分位区间。每次重抽均先求宏平均，再取比值。"
        "固定预算与长程预算分别为 2,000 与 20,000 次。末任务参与平均，其 110 必为零。最后一列另报排除末项后的同一比例。"
        "逐任务比值遇到零分母时留空。若任何一次重抽出现零分母，该项的比值区间留空。"
        "结果只涉及这些读出，无法说明训练中间是否曾答对，或以后是否还能恢复。"
        "种子 101 的 Multi-depth Fisher 使用原机的 M 和本机复测的 A、P。此时净值为 M − P，原机 M − S 另含 P − S。",
    ]
    for split, name in [(SHORT, "固定预算测试集，种子 11"), (LONG, "长程开发集，种子 101")]:
        keep = [r for r in rows if r["panel"] == split]
        text += [
            "## " + name,
            table(
                [
                    "底座和基准",
                    "预算",
                    "方法",
                    "100",
                    "110",
                    "011",
                    "001",
                    "M − P",
                    "110 占混合领先部分的比例 %",
                    "仅旧项 %",
                ],
                [
                    [
                        *block(r),
                        *scores(r),
                        f"{r['share_110_pct']:.1f} [{r['share_110_lo']:.1f}, {r['share_110_hi']:.1f}]",
                        f"{r['old_share_110_pct']:.1f} [{r['old_share_110_lo']:.1f}, {r['old_share_110_hi']:.1f}]",
                    ]
                    for r in keep
                ],
                left=3,
            ),
        ]
    text += [
        "## 如果每题可在即时答案与最终答案中选得分更高的一次",
        "对每道题取 $J=\\max(A,P)$，再先按题、后按任务平均。等价于保留终点取得的全部分数，并把所有即时到终点丢失的分数逐题补回。"
        "因此 $J=P+[A-P]_+=A+[P-A]_+$。J 需要知道参考答案。下表是对已观察到的两份输出作选择，"
        "没有重训或解码。J 不代表某个可用的检查点，也不限制另一种学习算法可能取得的成绩。"
        "若 M − J 为正，仅从这两份答案中选择仍达不到混合终点。若为负，无法据此推断存在能实现该分数的模型。",
        "选列固定预算的普通 LoRA 和 256k 的已测组。两种种子和划分分开解释。"
        "高预算 Multi-depth Fisher 的 M、J 来自不同设备。仅在相同任务流内配对。全部预算和各项区间见 CSV 中的 best_AP、M_best_AP 列。",
        table(
            [
                "底座和基准",
                "预算",
                "顺序方法",
                "混合 M",
                "顺序最终 P",
                "补回丢分 J − P",
                "逐题取高 J",
                "M − J 与区间",
            ],
            [
                [
                    *block(r),
                    fmt(r["best_AP"] + r["M_best_AP"]),
                    fmt(r["best_AP"] - r["map_010"] - r["map_110"]),
                    fmt(r["map_010"] + r["map_110"]),
                    fmt(r["best_AP"]),
                    f"{r['M_best_AP']:+.2f} [{r['M_best_AP_lo']:+.2f}, {r['M_best_AP_hi']:+.2f}]",
                ]
                for r in rows
                if (r["panel"] == SHORT and r["method"] == "LoRA") or r["budget"] == 256000
            ],
            left=3,
        ),
        "## 如果还能在刚学完以后的所有任务边界中选择",
        "仅对表内已有完整阶段输出的静态 InfLoRA 计算。对任务 i 的同一道题，从第 i 项刚学完起到第 T 项结束为止，取该题的最高分 K。"
        "K − J 表示只在两个端点之间出现过的额外分数。最后两项因没有中间阶段，K 与 J 相等。"
        "每道题用参考答案逐题选优，较早任务有更多次选择机会。没有观测到任务内部的峰值。所有数字仅作回顾性描述。",
        table(
            ["底座和基准", "预算", "J", "K", "K − J", "M − K 与区间"],
            [
                [
                    title(r["tag"]),
                    f"{r['budget'] / 1000:g}k",
                    fmt(r["best_AP"]),
                    fmt(r["best_after_A"]),
                    fmt(r["best_after_A"] - r["best_AP"]),
                    f"{r['M_best_after_A']:+.2f} [{r['M_best_after_A_lo']:+.2f}, {r['M_best_after_A_hi']:+.2f}]",
                ]
                for r in rows
                if r["best_after_A"] is not None
            ],
            left=2,
        ),
        "## 固定预算普通 LoRA 的开训前读出与空白处理",
        "U 为本项开训前读出。在 110 中，本项开训前也未达到相同分数的部分为 $[\\min(M,A)-\\max(P,U)]_+$，CSV 记为 new_110。"
        "二值任务中这要求 U 错、A 对、P 错、M 对。高预算只在有 U 的分项行列出。去空白仅对四项整串匹配做敏感性分析。"
        "表中前两列数值为原评分，最后两列为去掉输出首尾空白后的情况。",
        table(
            ["底座和基准", "110", "其中开训前未得", "去空白 110", "去空白 110 占比 %"],
            [
                [
                    title(r["tag"]),
                    *[fmt(r[k]) for k in ("map_110", "new_110", "trim_110", "trim_share_110_pct")],
                ]
                for r in rows
                if r["panel"] == SHORT and r["method"] == "LoRA"
            ],
        ),
    ]
    text += [
        "## 256k 静态 InfLoRA 的逐任务分解",
        "每项单独计分，按训练顺序排列。计数列只适用于二值题。110 占比的分母是同一任务的 100 和 110 之和。",
    ]
    for tag in dict.fromkeys(r["tag"] for r in rows):
        keep = [
            r
            for r in detail
            if r["panel"] == LONG and r["tag"] == tag and r["method"] == "InfLoRA" and r["budget"] == 256000
        ]
        if keep:
            text += [
                "### " + title(tag),
                table(
                    ["任务", "题数", "100", "110", "011", "001", "M − P", "110 题数", "110 占比 %"],
                    [
                        [
                            r["task"],
                            r["n"],
                            *scores(r),
                            round(r["map_110"] * r["n"] / 100) if r["binary"] else "—",
                            fmt(r["share_110_pct"]),
                        ]
                        for r in keep
                    ],
                ),
            ]
    text += [
        "## 固定预算下，两种顺序方法刚学完时共同答对的题",
        "每行配对两种顺序方法。只看二值任务，按题数相加。TRACE 的五项题量不同，题数之和不等同于八项等权的主分。"
        "前三个计数按即时答题是否正确划分。另列旧任务中两者共同答对的题数。CRG 末项 ab 没有后续任务，不会失答。"
        "TRACE 的末项为连续指标，不在二值题中。各自的失答数均取自旧项共同答对题。方法不同时，共同答对集合会变化。"
        "最后一列以左侧方法的 110 题为分母，分子为其中右侧方法即时与最终均答对的题数。两种子集按结果选取，不能从子集比例推断总体的处理效应。",
        "[按基准汇总](binary-counts.csv) · [150 行逐任务题数](binary-by-task.csv)",
        table(
            [
                "底座和基准",
                "左侧",
                "右侧",
                "仅左对",
                "仅右对",
                "共同对",
                "旧项共同对",
                "左失答",
                "右失答",
                "右侧两次均对 / 左侧 110",
            ],
            [
                [
                    title(r["tag"]),
                    r["left"],
                    r["right"],
                    r["left_only"],
                    r["right_only"],
                    r["both"],
                    r["old_both"],
                    r["both_lost_left"],
                    r["both_lost_right"],
                    f"{r['right_both_on_left_110']} / {r['left_110']}",
                ]
                for r in comparisons
            ],
            left=3,
        ),
    ]
    (OUT / "paths.md").write_text("\n\n".join(text) + "\n")


if __name__ == "__main__":
    main()

"""Four readouts of the same model. All panels come from published tables."""

from io import BytesIO
import argparse
from pathlib import Path

import numpy as np

from experiments.exposure_dynamics.figures import style, INK, MUTED, GRID, TEAL, BLUE
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from .report import LOOPS, SEEDS, FOLDER, audit, read
from .design import readout_names

BROWN = "#BC602D"
MAGENTA = "#994971"
SERIES = {
    "warm": ("共同起点", "#83919A", "D"),
    "MCI": ("分块 MCI", BROWN, "o"),
    "RR": ("轮换 RR", BLUE, "s"),
    "MIX": ("同批 MIX", TEAL, "^"),
}
BREAK = (
    ("gap", "总差", INK),
    ("offset", "整体偏好替换量", MAGENTA),
    ("rest", "剩余差", TEAL),
)


def keyset(group, obj, arm):
    if obj not in ("sft", "rl") or group not in ("main", "pilot") or arm not in SERIES:
        raise ValueError("Unexpected series")
    if arm == "warm":
        return ["start"]
    if group == "main":
        return [f"{s}-{obj}-{arm}@192" for s in SEEDS]
    if arm == "RR":
        raise ValueError("No pilot round-robin arm")
    return [("seq" if arm == "MCI" else "mixed") + "-" + obj + "-192"]


def series(rows, keys, name):
    chosen = [r for r in rows if r["key"] in keys]
    values = {(r["key"], int(r["loop"])): float(r[name]) for r in chosen}
    if len(chosen) != 4 * len(keys) or set(values) != {
        (k, d) for k in keys for d in range(1, 5)
    }:
        raise ValueError("Incomplete or duplicate state")
    y = np.array([[values[k, d] for d in range(1, 5)] for k in keys])
    if not np.isfinite(y).all() or not np.all((y >= 0) & (y <= 100)):
        raise ValueError("Not a percentage")
    return y


def order_effects(pairs, group, obj, order):
    seed = "101" if group == "pilot" else "mean"
    r = [
        v
        for v in pairs
        if (v["seed"], v["objective"], v["order"]) == (seed, obj, order)
    ]
    b = {x["loop"]: x for x in r}
    if set(b) != set(map(str, LOOPS)) or len(r) != len(LOOPS):
        raise ValueError("Missing or repeated contrast")
    val = np.array(
        [
            [[float(b[str(d)][k + h]) for h in ("", "_lo", "_hi")] for d in LOOPS]
            for k, _, _ in BREAK
        ]
    )
    if (
        not np.isfinite(val).all()
        or (val[:, :, 1] > val[:, :, 2]).any()
        or not np.allclose(val[0, :, 0], val[1, :, 0] + val[2, :, 0], atol=3e-6, rtol=0)
    ):
        raise ValueError("Inconsistent decomposition")
    return val


def slot_values(rows):
    keys = readout_names("pilot")
    r = {(z["key"], int(z["loop"])): z for z in rows}
    if (
        len(rows) != 20
        or set(r) != {(k, d) for k in keys for d in range(1, 5)}
        or not all(int(t["n"]) == 128 for t in rows)
    ):
        raise ValueError("Incomplete position control")
    cols = ("letter", "slot", "usual_hit", "odd_hit", "tied_letter", "tied_slot")
    y = np.array(
        [[[float(r[k, d][c]) for c in cols] for d in range(1, 5)] for k in keys]
    )
    if not np.allclose(
        y[:, :, 0] - y[:, :, 1],
        [[float(r[k, d]["label_effect"]) for d in range(1, 5)] for k in keys],
        atol=2e-6,
        rtol=0,
    ):
        raise ValueError("Different label effect")
    return y


def header(fig, title, caption, explanation, footer):
    fig.text(0.042, 0.954, title, fontsize=18.5, va="top")
    fig.text(0.042, 0.891, caption, fontsize=11, color=MUTED, va="top")
    fig.text(0.042, 0.078, explanation, fontsize=10.2, va="top")
    fig.text(0.042, 0.04, footer, fontsize=9.8, va="top", color=MUTED)


def info(group):
    return "第一阶段  ·  101" if group == "pilot" else "第二阶段  ·  211、307、401 等权"


def legend(fig, items, ncols):
    handles = [
        Line2D([], [], lw=2.0, c=c, marker=m, markersize=5, label=t)
        for t, c, m in items
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.857),
        frameon=False,
        ncol=ncols,
        fontsize=10.8,
        columnspacing=2.1,
    )


def curves(group, rows):
    fig, axes = plt.subplots(2, 3, figsize=(13.7, 8.4))
    header(
        fig,
        "同一份权重在四次循环中的选择",
        f"Ouro  ·  MMLU-Pro  ·  {info(group)}  |  1,536 题，每题 10 种选项轮换。纵轴为百分比，灰线为 10%。",
        "左图先逐次决策再平均。中图只看正确选项不在 A 的情况。右图把十次分数对齐到选项内容，先取均值再做一次决策。",
        "横轴为同一次前向的第 1 至第 4 轮，训练只监督第 4 轮。"
        + ("小点为各训练种子。" if group == "main" else "")
        + "最高分并列时选择字母顺序靠前者。",
    )
    arms = [k for k in SERIES if group == "main" or k != "RR"]
    legend(fig, [SERIES[k] for k in arms], len(arms))
    fig.subplots_adjust(
        left=0.092, right=0.973, top=0.742, bottom=0.152, wspace=0.22, hspace=0.36
    )
    for j, (m, label) in enumerate(
        zip(
            ("hit", "first_error", "canonical_hit"),
            ("逐次答对率", "错误选择 A 的比例", "按内容合并十次读出的答对率"),
            strict=True,
        )
    ):
        ys = [
            [series(rows, keyset(group, obj, k), m) for k in arms]
            for obj in ("sft", "rl")
        ]
        hi = min(
            100, max(20, 10 * np.ceil(max(y.max() for a in ys for y in a) / 10 + 0.26))
        )
        step = 10 if hi <= 60 else 20
        for i, lab in enumerate(("SFT", "GRPO")):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label, fontsize=12.6, pad=10)
            if j == 0:
                ax.set_ylabel(lab, fontsize=13, labelpad=15, weight="bold")
            ax.set(
                xlim=(0.82, 4.18),
                ylim=(0, hi + 1),
                xticks=range(1, 5),
                yticks=np.arange(0, hi + 1, step),
            )
            ax.axhline(10, lw=1.1, color="#ABB9C1", ls="--")
            ax.grid(axis="y", color=GRID, lw=0.7)
            for k, y in zip(arms, ys[i], strict=True):
                _, c, marker = SERIES[k]
                x = np.arange(1, 5)
                if len(y) > 1:
                    for row, dx in zip(y, (-0.043, 0, 0.043), strict=True):
                        ax.scatter(x + dx, row, color=c, s=12, alpha=0.45)
                ax.plot(
                    x,
                    y.mean(0),
                    color=c,
                    marker=marker,
                    ms=6,
                    mec="white",
                    mew=0.7,
                    lw=2 if k != "warm" else 1.5,
                )
            ax.tick_params(pad=4, labelsize=10)
    return fig


def exchange(group, pairs):
    tasks = ["MCI"] if group == "pilot" else ["MCI", "RR"]
    fig, axes = plt.subplots(
        len(tasks), 2, figsize=(12.6, 6.4 if len(tasks) == 1 else 9.0), squeeze=False
    )
    header(
        fig,
        "对换整体选项偏好，能还原多少分差？",
        f"Ouro  ·  MMLU-Pro  ·  {info(group)}  |  均与同批混合比较，单位为百分点。横线是 95% 逐题配对区间。",
        "总差等于偏好替换量与剩余差之和。第 4 轮减第 3 轮保留题目配对。校准用另 512 题，不读取答案。",
        "对称替换双方的十维平均偏好，再对 1,536 题的十次选项轮换计算正确率。剩余差不能直接解释为知识遗忘。",
    )
    legend(fig, [(t, c, "o") for _, t, c in BREAK], 3)
    vals = {
        (i, j): order_effects(pairs, group, obj, k)
        for i, k in enumerate(tasks)
        for j, obj in enumerate(("sft", "rl"))
    }
    width = max(1, np.ceil(max(abs(v).max() for v in vals.values())))
    ticks = [-width, -width / 2, 0, width / 2, width]
    fig.subplots_adjust(
        left=0.118,
        right=0.958,
        top=0.716 if len(tasks) == 1 else 0.76,
        bottom=0.177 if len(tasks) == 1 else 0.132,
        wspace=0.25,
        hspace=0.42,
    )
    for (i, j), a in vals.items():
        ax = axes[i, j]
        obj = ("SFT", "GRPO")[j]
        ax.set_title(obj + "   ·   " + tasks[i] + " − MIX", fontsize=12.2, pad=8)
        ax.set(
            xlim=(-width * 1.07, width * 1.07),
            ylim=(4.52, -0.52),
            yticks=np.arange(5),
            yticklabels=["第 1 轮", "第 2 轮", "第 3 轮", "第 4 轮", "第 4 − 3 轮"],
            xticks=ticks,
        )
        ax.grid(axis="x", lw=0.7, c=GRID)
        ax.axvline(0, color="#8396A0", lw=1)
        ax.axhline(3.5, color=GRID, lw=0.9)
        for h, (_, _, c) in enumerate(BREAK):
            for j2, (m, lower, upper) in enumerate(a[h]):
                q = j2 + (h - 1) * 0.215
                ax.plot([lower, upper], [q, q], color=c, lw=1.6, solid_capstyle="round")
                ax.scatter(m, q, color=c, s=31, ec="white", lw=0.55, zorder=4)
    return fig


def slot(cross):
    y = slot_values(cross)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.1))
    header(
        fig,
        "把字母 A 和第一个选项分开",
        "Ouro  ·  MMLU-Pro  ·  种子 101  |  128 题，每题 10 种内容排列 × 10 种字母起点。均为第 4 轮，单位为百分比。",
        "左侧在所有排列上比较选 A 和选首位。右侧在同一批题上比较字母从 A 开始与从其他字母开始时的答对率。",
        "两侧均按题等权。字母起点改变也改变提示模板，需结合右图的答对率看待左侧的偏好。",
    )
    fig.subplots_adjust(left=0.155, right=0.96, top=0.73, bottom=0.19, wspace=0.36)
    ticks = ["共同起点", "SFT 分块", "SFT 混合", "GRPO 分块", "GRPO 混合"]
    for j, (a, b, title) in enumerate(
        ((0, 1, "选 A  /  选在首位的内容"), (2, 3, "常规顺序  /  字母起点改变"))
    ):
        ax = axes[j]
        hi = min(100, max(20, 10 * np.ceil(y[:, 3, [a, b]].max() / 10 + 0.55)))
        ax.set_xlim(0, hi + 1)
        ax.set_ylim(4.6, -0.6)
        ax.set_yticks(range(5), ticks)
        ax.set_xticks(np.arange(0, hi + 1, 10 if hi <= 70 else 20))
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(10, color="#ABB9C1", lw=0.9, ls="--")
        left, right = title.split("  /  ")
        ax.text(
            0.47,
            1.07,
            left,
            transform=ax.transAxes,
            va="center",
            ha="right",
            color=BLUE,
            fontsize=12.3,
        )
        ax.text(
            0.5,
            1.07,
            "/",
            transform=ax.transAxes,
            va="center",
            ha="center",
            color=MUTED,
        )
        ax.text(
            0.53,
            1.07,
            right,
            transform=ax.transAxes,
            va="center",
            ha="left",
            color=BROWN,
            fontsize=12.3,
        )
        for i in range(5):
            u, v = y[i, 3, a], y[i, 3, b]
            ax.plot([u, v], [i - 0.1, i + 0.1], color="#97AAB6", lw=1.5)
            for h, val, c in ((-0.1, u, BLUE), (0.1, v, BROWN)):
                ax.scatter(val, i + h, color=c, s=61, ec="white", lw=0.8, zorder=3)
                side = 1 if val < hi * 0.8 else -1
                ax.annotate(
                    f"{val:.1f}",
                    (val, i + h),
                    xytext=(7 * side, -5 * np.sign(h)),
                    textcoords="offset points",
                    ha="left" if side > 0 else "right",
                    va="center",
                    fontsize=10,
                    color=c,
                )
    return fig


def compose(group, levels, pairs, cross):
    with mpl.rc_context(style()):
        figs = {
            group + "-levels": curves(group, levels),
            group + "-exchange": exchange(group, pairs),
        }
        if group == "pilot":
            figs["pilot-letter-slot"] = slot(cross)
        out = {}
        for k, fig in figs.items():
            f = BytesIO()
            fig.savefig(f, dpi=170)
            plt.close(fig)
            out[k] = f.getvalue()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=["pilot", "main"])
    ap.add_argument("--folder", type=Path, default=FOLDER)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    audit(args.folder, args.group)
    levels = read(args.folder / (args.group + "-levels.csv"))
    pairs = read(args.folder / (args.group + "-pairs.csv"))
    cross = (
        read(args.folder / "pilot-letter-slot.csv") if args.group == "pilot" else None
    )
    for name, data in compose(args.group, levels, pairs, cross).items():
        dest = args.folder.parent / "figures" / (name + ".png")
        if args.check:
            if dest.read_bytes() != data:
                raise ValueError("Stale figure " + name)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print("verified", name)

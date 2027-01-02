"""Question-matched corrections versus category controls on previously unseen orderings."""

from io import BytesIO
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from matplotlib import pyplot as plt, rc_context
from matplotlib.lines import Line2D

from experiments.exposure_dynamics.figures import style, INK, MUTED, GRID, GOLD
from experiments.order_scale.panels import read_csv
from .figures import keyset, SERIES, MAGENTA, TEAL, BLUE
from .permutation_effects import AXES
from .permutation import need
from .permute_report import audit, FOLDER

METHODS = ("raw", "global", "foreign", "local", "aligned")
TITLES = ["原始读出", "减全局偏好", "减同领域他题偏好", "减本题偏好", "按原内容聚合"]
OBJS = ("sft", "rl")
OBJ = ["监督微调  SFT", "在线强化学习  GRPO"]


def groups(group):
    return ("MCI",) if group == "pilot" else ("MCI", "RR")


def prepare_data(group, levels, pairs):
    seed = "101" if group == "pilot" else "mean"
    bykey = {(r["key"], r["loop"]): r for r in levels}
    bypair = {
        (r["objective"], r["order"], r["loop"]): r for r in pairs if r["seed"] == seed
    }
    need(
        len(bykey) == len(levels)
        and len(bypair) == len([r for r in pairs if r["seed"] == seed]),
        "Repeated chart entry",
    )
    abs_vals = {}
    deltas = {}
    for obj in OBJS:
        for arm in (*groups(group), "MIX"):
            refs = keyset(group, obj, arm)
            a = np.array(
                [
                    [
                        [float(bykey[k, str(i)][name]) for name in METHODS]
                        for i in range(1, 5)
                    ]
                    for k in refs
                ]
            )
            need((a >= 0).all() and (a <= 100).all(), "Bad percentage")
            abs_vals[obj, arm] = a.mean(0)
        for arm in groups(group):
            v = [bypair[obj, arm, str(i)] for i in range(1, 5)]
            mean = np.array([[float(row[m]) for m in METHODS] for row in v])
            absolute = abs_vals[obj, arm] - abs_vals[obj, "MIX"]
            parts = np.array([[float(row[k]) for k in AXES] for row in v])
            need(
                np.allclose(mean, absolute, atol=4e-6, rtol=0)
                and np.allclose(parts.sum(1), mean[:, 0], atol=4e-6, rtol=0),
                "Pair direction or components disagree",
            )
            intervals = np.array(
                [
                    [
                        float(v[3][m + s]) if m != "foreign" else np.nan
                        for s in ("_lo", "_hi")
                    ]
                    for m in METHODS
                ]
            )
            deltas[obj, arm] = mean, intervals, parts
    return abs_vals, deltas


def legend(fig, names, colors, shapes, y=0.835):
    handles = [
        Line2D([], [], marker=m, color=c, ls="", ms=8, label=t)
        for t, c, m in zip(names, colors, shapes, strict=True)
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=len(handles),
        bbox_to_anchor=(0.52, y),
        loc="center",
        columnspacing=2,
    )


def headline(fig, group, title, body, foot, note):
    state = "种子 101" if group == "pilot" else "三个新种子的等权均值"
    fig.text(0.036, 0.961, title, va="top", fontsize=19)
    fig.text(
        0.037,
        0.895,
        f"MMLU-Pro  ·  {state}   |   {body}",
        va="top",
        fontsize=11,
        color=MUTED,
    )
    fig.text(0.037, 0.082, foot, va="top", fontsize=10.3)
    fig.text(0.037, 0.047, note, va="top", fontsize=9.8, color=MUTED)


def correct(group, data):
    levels, pairs = data
    arms = (*groups(group), "MIX")
    fig = plt.figure(figsize=(14.3, 9.6))
    headline(
        fig,
        group,
        "同一道题，换三种新排列后还能校正吗？",
        "第 4 轮，1,536 道题。每题 3 种新排列均未用于估计偏好。每个点对题目等权。",
        "下排为相对同批混合的分差与 95% 逐题配对区间。同领域错配由 8 道其他题提供参考，供体重叠，只画均值。",
        "本题偏好和内容聚合使用同题十个额外循环移位。内容聚合直接用这十次读出的平均分选答案。原始主评另使用 vLLM。",
    )
    legend(fig, *zip(*(SERIES[a] for a in arms), strict=True))
    grid = fig.subplots(
        2,
        2,
        squeeze=False,
        gridspec_kw=dict(
            left=0.17, right=0.97, top=0.733, bottom=0.161, hspace=0.37, wspace=0.22
        ),
    )
    limits = np.concatenate([v[3] for v in levels.values()])
    span = limits.max() - limits.min()
    pad = max(1.0, span * 0.08)
    lim = [limits.min() - pad, limits.max() + pad]
    dx = max(
        1.0,
        max(np.nanmax(abs(v[1])) for v in pairs.values()) * 1.12,
        max(np.max(abs(v[0][3])) for v in pairs.values()) * 1.12,
    )
    for i, obj in enumerate(OBJS):
        for r in range(2):
            ax = grid[r, i]
            ax.set_yticks(range(5), TITLES if i == 0 else [""] * 5)
            ax.set_ylim(4.5, -0.5)
            ax.set_xlim(lim if r == 0 else [-dx, dx])
            ax.axhspan(2.57, 3.43, color="#EDF6F4", zorder=0)
            ax.grid(axis="x", color=GRID, lw=0.75)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6)
            ax.set_title(
                OBJ[i] + "  ·  " + ("正确率（%）" if r == 0 else "减 MIX（百分点）"),
                fontsize=12,
                pad=10,
            )
            if r == 1:
                ax.axvline(0, color=MUTED, lw=1)
            which = arms if r == 0 else groups(group)
            for j, a in enumerate(which):
                y = np.arange(5) + 0.175 * (j - (len(which) - 1) / 2)
                _, c, m = SERIES[a]
                if not r:
                    x = levels[obj, a][3]
                else:
                    v, ci, _ = pairs[obj, a]
                    x = v[3]
                    use = np.isfinite(ci).all(1)
                    ax.hlines(y[use], ci[use, 0], ci[use, 1], color=c, lw=1.7, zorder=2)
                ax.scatter(
                    x, y, color=c, s=51, edgecolor="white", lw=0.55, marker=m, zorder=3
                )
    return fig


def decomposition(group, data):
    _, pairs = data
    fig = plt.figure(figsize=(14, 8.6))
    headline(
        fig,
        group,
        "串行和混合的分差，随轮次怎样变？",
        "同一题、同一新排列，互换两种调度的四部分读出分数。每轮分别计算全部 16 种组合。",
        "彩色分项按精确 Shapley 值分摊，同一轮的四项之和为黑色菱形。横轴为串行减同批混合的正确率差，单位为百分点。",
        "对齐内容和位置偏好由原十次循环移位估计。新排列残差包含顺序反应和估计误差。各项是分数替换的结果。",
    )
    colors = [BLUE, MAGENTA, GOLD, TEAL, INK]
    legend(
        fig,
        ["对齐内容", "全局偏好", "题目位置偏差", "新排列残差", "总差"],
        colors,
        "ssssD",
    )
    grid = fig.subplots(
        len(groups(group)),
        2,
        squeeze=False,
        gridspec_kw=dict(
            left=0.09, right=0.965, bottom=0.162, top=0.725, hspace=0.48, wspace=0.19
        ),
    )
    limit = 0.1
    for k, (_, _, terms) in pairs.items():
        limit = max(
            limit, np.maximum(terms, 0).sum(1).max(), -np.minimum(terms, 0).sum(1).min()
        )
    for r, a in enumerate(groups(group)):
        for i, o in enumerate(OBJS):
            ax = grid[r, i]
            raw, _, v = pairs[o, a]
            plus, minus = np.maximum(v, 0), np.minimum(v, 0)
            axis = np.arange(1, 5)
            ax.set_ylim(4.5, 0.5)
            ax.set_yticks(axis, [f"第 {k} 轮" for k in axis])
            ax.tick_params(length=0, pad=6)
            ax.set_title(OBJ[i] + f"   ·   {a} − MIX", pad=9, fontsize=12)
            ax.set_xlim(-limit * 1.09, limit * 1.09)
            ax.axvline(0, color=MUTED, lw=1.0)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for j in range(4):
                baseline = np.where(
                    v[:, j] > 0, plus[:, :j].sum(1), minus[:, :j].sum(1)
                )
                ax.barh(
                    axis,
                    v[:, j],
                    height=0.47 if group == "pilot" else 0.56,
                    left=baseline,
                    color=colors[j],
                    zorder=2,
                )
            ax.scatter(
                raw[:, 0],
                axis,
                s=54,
                marker="D",
                color=INK,
                edgecolor="white",
                lw=0.65,
                zorder=3,
            )
    return fig


def visual(group, scores):
    out = {}
    with rc_context(style()):
        for name, fn in (("correction", correct), ("parts", decomposition)):
            stream = BytesIO()
            f = fn(group, scores)
            f.savefig(stream, dpi=170, facecolor="white")
            plt.close(f)
            out[name] = stream.getvalue()
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("pilot", "main"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    audit(a.group, a.folder)
    data = prepare_data(
        a.group,
        *[read_csv(a.folder, a.group + "-perm-" + k) for k in ("levels", "pairs")],
    )
    for k, b in visual(a.group, data).items():
        out = a.folder.parent / "figures" / f"{a.group}-perm-{k}.png"
        if a.check:
            need(out.read_bytes() == b, "Stale PNG " + k)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b)
        print("verified", k)

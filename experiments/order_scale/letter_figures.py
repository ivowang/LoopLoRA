"""Matched switches in the dev suite and MMLU-Pro, plus a held-out forecast plot."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt, rc_context
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from experiments.exposure_dynamics.figures import style, INK, MUTED, GRID, TEAL, BLUE
from . import panels, letter_calibration as lc
from .figures import frame, BROWN, TARGET
from .panels import INTERNAL, OBJECTIVES, MMLU, read_csv, ref, SEEDS


def counts(a, b):
    if a.shape != b.shape or not a.size or not np.isin([a, b], [0, 1]).all():
        raise ValueError("Unmatched binary scores")
    won, lost = int((a > b).sum()), int((a < b).sum())
    return won, lost, won - lost


def split(folder, review):
    keys = [r["key"] for r in read_csv(folder, "states")]
    obs = panels.recover(folder, keys)
    seeds = (211,) if review else SEEDS
    result = np.zeros((2, 2, 4, 3), int)
    for idx, obj in enumerate(OBJECTIVES):
        a, b = [
            [keys.index(ref(s, obj, o, 192)) for s in seeds] for o in ("MCI", "MIX")
        ]
        for j, name in enumerate(INTERNAL):
            z = obs[name].success
            result[0, idx, j] = counts(z[a], z[b])
        result[0, idx, 3] = result[0, idx, :3].sum(0)
        z = obs[MMLU]
        p = lc.pieces(z.success[a], z.success[b], z.aux[a], z.aux[b], z.first_gold)
        for j, k in enumerate(("gold_A", "error_A", "other", "total")):
            result[1, idx, j] = ((p[k] > 0).sum(), (p[k] < 0).sum(), p[k].sum())
        if not np.array_equal(result[1, idx, 3], result[1, idx, :3].sum(0)):
            raise ValueError("Missing terminal switches")
    return result


def plot_parts(z, review):
    suffix = "训练种子 211" if review else "三个训练种子的题次合计"
    fig = frame(
        "分块与混合的净差，由哪些题的得失构成？",
        f"Ouro  ·  {suffix}  ·  完整预算 2,304 道训练题  ·  分块按数学、代码、指令依次训练（MCI），混合每步三域各 4 题（MIX）",
        "每行看同一批题。左栏是三领域开发集，右栏是 MMLU-Pro 原序题。数字标在柱外，深色菱形和右端数字表示分块减混合的净差。",
        "仅一侧答对时，正确项为 A、答错一方选 A、双方都没选 A 三种情况互斥。这里只按选项记录得失，不能从分差推出可校正的比例。",
        size=(14, 8.5),
    )
    fig.legend(
        handles=[
            Patch(color=BROWN, label="仅混合正确"),
            Patch(color=TEAL, label="仅分块正确"),
            Line2D([], [], ls="none", marker="D", ms=6, color=INK, label="净差"),
        ],
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.034, 0.85),
        frameon=False,
    )
    titles = ("三领域  ·  每种子 288 题", "MMLU-Pro  ·  每种子 12,032 题")
    labels = [
        ["数学", "代码", "指令", "三域合计"],
        ["正确项为 A", "错选 A", "其余分歧", "全体合计"],
    ]
    for col in range(2):
        n = float(max(1, z[col, :, :, :2].max()))
        for row in range(2):
            ax = fig.add_axes([0.158 + col * 0.473, 0.514 - row * 0.351, 0.286, 0.247])
            if not row:
                ax.set_title(titles[col], fontsize=13, pad=10)
            ax.set(
                xlim=(-n * 1.28, n * 1.28),
                ylim=(3.64, -0.61),
                xticks=[],
                yticks=range(4),
                yticklabels=labels[col],
            )
            ax.tick_params(axis="y", length=0, pad=8, labelsize=10.4)
            ax.axhspan(2.49, 3.53, facecolor="#F3F6F8")
            ax.axvline(0, color=MUTED, lw=0.8)
            ax.text(
                -0.31,
                1.03,
                TARGET[OBJECTIVES[row]],
                weight="bold",
                fontsize=12,
                transform=ax.transAxes,
            )
            if not row:
                ax.text(
                    1.044,
                    1.025,
                    "净差",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=9.6,
                    color=MUTED,
                )
            for j, (won, lost, d) in enumerate(z[col, row]):
                for value, color, direction in ((lost, BROWN, -1), (won, TEAL, 1)):
                    ax.barh(j, direction * value, height=0.46, color=color, alpha=0.95)
                    ax.text(
                        direction * (value + 0.043 * n),
                        j,
                        str(value),
                        ha="left" if direction > 0 else "right",
                        va="center",
                        fontsize=10,
                        color=color,
                    )
                ax.scatter(
                    d,
                    j,
                    color=INK,
                    edgecolors="white",
                    linewidths=0.9,
                    s=45,
                    marker="D",
                    zorder=3,
                )
                txt = f"{d:+,}".replace("-", "−") if d else "0"
                ax.text(
                    1.044,
                    j,
                    txt,
                    ha="center",
                    va="center",
                    weight="bold",
                    fontsize=10.6,
                    transform=ax.get_yaxis_transform(),
                )
    return fig


def predict_grid(rows):
    index = {
        (r["objective"], int(r["orders"]), r["model"], str(r["seed"])): float(
            r["topic_rmse"]
        )
        for r in rows
    }
    if len(index) != len(rows) or len(rows) != 64:
        raise ValueError("Incomplete or duplicate holdout errors")
    return np.array(
        [
            [
                [
                    [index[(obj, n, m, str(s))] for s in (*SEEDS, "all")]
                    for m in lc.MODELS
                ]
                for n in (8, 6)
            ]
            for obj in OBJECTIVES
        ]
    )


def plot_validation(z):
    fig = frame(
        "只用其他学科的信息，能预测调度分差吗？",
        "MMLU-Pro  ·  留出一个训练种子和一个学科  ·  预测同种子下各调度相对均值的偏离  ·  均方根误差越小越好（百分点）",
        "空心圆从上到下为种子 211、307、401。菱形为跨种子、按各学科题数加权的均方根误差。斜率只用其他种子在其他学科上的结果拟合。",
        "历史同序只看其他种子的分数。选 A 频率可用本种子在其他学科的无标签选择。实际分差另外使用本种子在其他学科上的正确答案。",
        size=(13.9, 8.3),
    )
    labels = ["预测零分差", "历史同序", "选 A 频率", "其他学科实际分差"]
    colors = [MUTED, BLUE, TEAL, BROWN]
    limit = max(0.05, z.max() * 1.15)
    for i, obj in enumerate(OBJECTIVES):
        for j, n in enumerate((8, 6)):
            ax = fig.add_axes([0.186 + j * 0.419, 0.535 - i * 0.363, 0.356, 0.251])
            if i == 0:
                ax.set_title(
                    "六种分块、RR、MIX" if n == 8 else "仅六种分块", fontsize=13, pad=10
                )
            ax.set_xlim(0, limit)
            ax.set_ylim(3.6, -0.6)
            ax.set_yticks(range(4), labels if j == 0 else [""] * 4)
            ax.tick_params(length=0, labelsize=10)
            if j == 0:
                ax.set_ylabel(TARGET[obj], labelpad=15, weight="bold", fontsize=12)
            ax.set_axisbelow(True)
            ax.grid(axis="x", lw=0.75, color=GRID)
            for k, color in enumerate(colors):
                values = z[i, j, k]
                ax.hlines(k + 0.32, 0, values[3], color=color, lw=1.6, alpha=0.75)
                ax.scatter(
                    values[:3],
                    k + np.array([-0.31, -0.1, 0.11]),
                    facecolor="white",
                    edgecolor=color,
                    s=24,
                    zorder=3,
                )
                ax.scatter(
                    values[3],
                    k + 0.32,
                    facecolor=color,
                    edgecolor="white",
                    lw=0.7,
                    marker="D",
                    s=44,
                    zorder=4,
                )
                ax.text(
                    1.04,
                    k,
                    f"{values[3]:.2f}",
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    color=color,
                    weight="bold",
                )
    return fig


def render(folder, review, check):
    lc.generate(folder, True, review=review)
    todo = [("letter-parts", plot_parts, (split(folder, review), review))]
    if not review:
        todo.append(
            (
                "letter-prediction",
                plot_validation,
                (predict_grid(read_csv(folder, "letter-errors")),),
            )
        )
    with rc_context(style()):
        for name, fn, args in todo:
            f = fn(*args)
            stream = BytesIO()
            f.savefig(stream, dpi=165, facecolor="white")
            plt.close(f)
            p = folder.parent / "figures" / (name + ".png")
            if check:
                if p.read_bytes() != stream.getvalue():
                    raise ValueError("Stale " + name)
            else:
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(stream.getvalue())
            print("verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    render(
        args.folder or (lc.REVIEW if args.review else panels.PUBLIC),
        args.review,
        args.check,
    )

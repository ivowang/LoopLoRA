"""Render the paired two-word diagnostic from aggregate data only."""

from argparse import ArgumentParser
from pathlib import Path
from io import BytesIO

from experiments.exposure_dynamics.figures import style, INK, TEAL, GRID, MUTED, BLUE
from matplotlib import pyplot as plt, rc_context
import numpy as np
from .binary import validate, read_csv, TABLES, KEYS, BUDGETS, filter_data

BROWN = "#AE541F"
PURPLE = "#874881"


def render(folder):
    data = read_csv(folder, "binary")
    with rc_context(style()):
        fig = plt.figure(figsize=(15.1, 9.9))
        fig.text(0.04, 0.93, "回答偏好和区分两类题的能力如何变化？", fontsize=19)
        fig.text(
            0.04,
            0.878,
            "Ouro  ·  字符串同构  ·  阶段 8 → 9   |   同一批 139 道 True 和 117 道 False，比较两个候选词在首个回答位置的分数。",
            color=MUTED,
            fontsize=11.4,
        )
        grid = fig.subplots(
            3,
            3,
            gridspec_kw=dict(
                left=0.13,
                right=0.97,
                top=0.766,
                bottom=0.174,
                hspace=0.32,
                wspace=0.235,
                width_ratios=(1, 1, 1.16),
            ),
        )

        def title(x, t):
            fig.text(x, 0.818, t, fontsize=12)

        title(0.126, "两个类别的召回率（%）")
        title(0.408, "平衡准确率（%）")
        title(0.68, "跨类排序 AUROC（%）")
        for i, n in enumerate(BUDGETS):
            x = [filter_data(data, budget=n, mask=m)[0] for m in KEYS]

            def column(k):
                return np.array([float(r[k]) for r in x])

            a, b, c = grid[i]
            a.text(
                -0.39,
                0.50,
                f"{n // 1000}k",
                transform=a.transAxes,
                va="center",
                fontsize=13,
            )
            for ax, xs, xlabels, lim, yt in (
                (a, [0, 1], ["原权重", "新权重"], (0, 118), [0, 50, 100]),
                (
                    b,
                    [0, 1, 2, 3],
                    ["原权重", "新权重", "校正均值", "再校正尺度"],
                    (44, 96),
                    [50, 70, 90],
                ),
                (c, [0, 1, 2, 3], list(KEYS), (62, 104), [70, 80, 90, 100]),
            ):
                ax.set_xlim(
                    -0.46 if ax is a else -0.5, max(xs) + (0.54 if ax is a else 0.49)
                )
                ax.set_ylim(lim)
                ax.set_xticks(xs, xlabels if i == 2 else [""] * len(xs))
                ax.set_yticks(yt)
                ax.tick_params(labelsize=9.8, length=0)
                ax.grid(axis="y", color=GRID, lw=0.8)
                ax.set_axisbelow(True)
                ax.spines[:].set_visible(False)
            for k, color, name in (
                ("raw_tpr", BLUE, "True"),
                ("raw_tnr", BROWN, "False"),
            ):
                u = column(k)[[0, -1]]
                a.plot([0, 1], u, "o-", color=color, lw=2.1)
                a.annotate(
                    f"{u[0]:.1f}",
                    (0, u[0]),
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    color=color,
                    fontsize=10,
                )
                a.annotate(
                    f"{u[1]:.1f}",
                    (1, u[1]),
                    xytext=(8, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    color=color,
                    fontsize=10,
                )
            v = np.r_[
                column("raw_balanced")[[0, -1]],
                column("location_balanced")[-1],
                column("scale_balanced")[-1],
            ]
            b.plot(np.arange(4), v, color="#92A1A8", lw=1.1)
            for j, (value, color) in enumerate(
                zip(v, (INK, PURPLE, TEAL, TEAL), strict=True)
            ):
                b.scatter([j], [value], s=44, color=color)
                b.annotate(
                    f"{value:.1f}",
                    (j, value),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    fontsize=10.5,
                )
            for j, (value, color) in enumerate(
                zip(column("auc"), (INK, TEAL, TEAL, PURPLE), strict=True)
            ):
                c.plot([j, j], [70, value], color=color, lw=1.5)
                c.scatter([j], [value], color=color, s=44)
                c.annotate(
                    f"{value:.1f}",
                    (j, value),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10.5,
                    color=color,
                )
            delta, lo, hi = (float(x[-1][k]) for k in ("auc_delta", "lo", "hi"))
            c.text(
                1.5,
                64.8,
                f"全换减原值    {delta:+.1f}  [{lo:+.1f}, {hi:+.1f}]",
                fontsize=10,
                ha="center",
                va="center",
                color=PURPLE,
            )
        for j, (color, k) in enumerate(
            (
                (BLUE, "True"),
                (BROWN, "False"),
                (INK, "原权重"),
                (PURPLE, "四轮换新"),
                (TEAL, "读出校正或只换两轮"),
            )
        ):
            fig.text(
                [0.044, 0.122, 0.220, 0.331, 0.442][j],
                0.098,
                "●   " + k,
                fontsize=10.5,
                color=color,
            )
        fig.text(
            0.04,
            0.046,
            "中列各校正用其余三折题目的均值和标准差。右列仅使用未经校正的分数，四位数依次对应四轮，1 表示换新。区间按正负两类分别配对抽样。",
            fontsize=10.4,
            color=MUTED,
        )
        f = BytesIO()
        fig.savefig(f, dpi=170)
        plt.close(fig)
        return f.getvalue()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    validate(a.folder)
    result = render(a.folder)
    dest = a.folder.parent / "figures" / "binary.png"
    if a.check:
        if result != dest.read_bytes():
            raise ValueError("Stale binary figure")
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(result)
    print("verified", dest.name)

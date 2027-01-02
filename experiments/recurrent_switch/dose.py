"""Each point is a particular assignment of new Q/V weights to the four loops."""

from io import BytesIO
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from experiments.exposure_dynamics.figures import style, INK, GRID, TEAL
from matplotlib import pyplot as plt, rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from experiments.order_scale.panels import read_csv
from . import MASKS, BUDGETS, TASKS
from .figures import LABELS, ordered, put, RED
from .evidence import TABLES


def trajectories(rows, metric):
    data = ordered(rows, metric)
    x = np.array([[float(r["m" + m]) for m in MASKS] for r in data], float)
    if not np.isfinite(x).all() or x.shape != (len(TASKS) * len(BUDGETS), 16):
        raise ValueError("Incomplete intervention")
    return (x - x[:, :1]).reshape(len(TASKS), len(BUDGETS), 16)


def diagram(rows, metric):
    curves = trajectories(rows, metric)
    free = metric == "success_pct"
    measure = (
        "整题通过率变化（百分点）"
        if free
        else "正确前缀下的正文平均对数概率变化（nat / token）"
    )
    with rc_context(style()):
        fig, axes = plt.subplots(3, 4, figsize=(15.2, 10))
        fig.subplots_adjust(
            left=0.091, right=0.976, bottom=0.141, top=0.754, wspace=0.3, hspace=0.42
        )
        put(
            fig,
            "换了几轮，换在哪几轮？",
            "Ouro  ·  CRG  ·  串行 LoRA   |   "
            + measure
            + "，每项 256 题。每列为一个任务，同列使用相同刻度。",
            "横轴为改用下一阶段 Q/V 的轮数。纵轴为相对未替换的变化。每格都保持四轮总计算。点的位置略有左右错开，方便查看重叠。",
            "灰线按替换次数对所有排列等权平均。中间两个彩色点都只换两轮。第 1 位是第 1 轮，1 表示使用新权重。",
        )
        handles = [
            Line2D(
                [],
                [],
                marker=m,
                color=c,
                label=label,
                ms=6,
                lw=0 if label != "同次数均值" else 1.6,
            )
            for label, m, c in (
                ("前两轮换新  1100", "o", TEAL),
                ("后两轮换新  0011", "s", RED),
                ("其他排列", "o", "#90A2AE"),
                ("同次数均值", "", INK),
            )
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.861),
            frameon=False,
            ncol=4,
            fontsize=10.8,
        )
        for j, task in enumerate(TASKS):
            lo, hi = curves[j].min(), curves[j].max()
            pad = max((hi - lo) * 0.14, 0.0001)
            for i, b in enumerate(BUDGETS):
                ax = axes[i, j]
                if i == 0:
                    ax.set_title(LABELS[task], fontsize=12, pad=9)
                if j == 0:
                    ax.set_ylabel(
                        f"{b // 1000}k", fontsize=13, labelpad=10, weight="bold"
                    )
                ax.set(ylim=(lo - pad, hi + pad), xlim=(-0.26, 4.26), xticks=range(5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.grid(axis="y", color=GRID, lw=0.7)
                ax.axhline(0, color="#99ACB8", ls="--", lw=0.9)
                ax.tick_params(labelsize=9.5, pad=4)
                y = curves[j, i]
                means = []
                for k in range(5):
                    ix = [idx for idx, x in enumerate(MASKS) if x.count("1") == k]
                    means.append(y[ix].mean())
                    for idx, adj in zip(
                        ix,
                        np.linspace(0.17, -0.17, len(ix)) if len(ix) > 1 else [0],
                        strict=True,
                    ):
                        c, m, s = (
                            (TEAL, "o", 70)
                            if idx == 12
                            else (RED, "s", 64)
                            if idx == 3
                            else ("#90A2AE", "o", 26)
                        )
                        ax.scatter(
                            k + adj,
                            y[idx],
                            c=c,
                            marker=m,
                            s=s,
                            zorder=4 if idx in (3, 12) else 3,
                            ec="white",
                            lw=0.6,
                        )
                ax.plot(range(5), means, color=INK, lw=1.4, alpha=0.86)
        f = BytesIO()
        fig.savefig(f, dpi=165)
        plt.close(fig)
        return f.getvalue()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=TABLES)
    p.add_argument("--teacher-only", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    rows = read_csv(args.folder, "all-masks")
    for metric in (
        ["answer_logp"] if args.teacher_only else ["answer_logp", "success_pct"]
    ):
        data = diagram(rows, metric)
        dst = args.folder.parent / "figures" / ("assignments-" + metric + ".png")
        if args.check:
            if dst.read_bytes() != data:
                raise ValueError("Stale figure")
        else:
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(data)
        print("verified", metric)

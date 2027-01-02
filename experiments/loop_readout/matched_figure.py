"""Attribute changes in the overall gap to four disjoint groups held at loop three."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt, rc_context
from experiments.exposure_dynamics.figures import style, MUTED, TEAL, GRID, INK
from experiments.order_scale.panels import read_csv
from .matched import FOLDER, audit, need, contributions
from .figures import SERIES


def render(group, order, rows):
    groupname = "种子 101" if group == "pilot" else "三个种子合并"
    pairs = [contributions(items) for items in rows]
    cap = max(
        100 * np.abs(count).max() / n.sum() for n, s, m in pairs for count in (s, m)
    )
    span = max(100 * np.abs(s - m).max() / n.sum() for n, s, m in pairs)
    col = SERIES[order][1]
    with rc_context(style()):
        fig = plt.figure(figsize=(14.45, 8.8))
        fig.text(0.038, 0.928, "校正读出后，哪些作答让分差发生了变化？", fontsize=19)
        fig.text(
            0.038,
            0.872,
            f"MMLU-Pro   ·   {groupname}    |    1,536 题 × 3 个新排列。按第 3 轮原始对错分组，比较第 4 轮减本题偏好前后的正确次数。",
            fontsize=11,
            color=MUTED,
        )
        grid = fig.subplots(
            2,
            2,
            gridspec_kw=dict(
                left=0.171,
                right=0.958,
                top=0.732,
                bottom=0.156,
                hspace=0.405,
                wspace=0.16,
                width_ratios=(1.32, 1),
            ),
        )

        def bar(a, x, y, c, h):
            a.barh(y, x, height=h, color=c, zorder=2)
            a.annotate(
                f"{x:+.2f}" if x else "0",
                (x, y),
                xytext=(5 if x >= 0 else -5, 0),
                textcoords="offset points",
                va="center",
                ha="right" if x < 0 else "left",
                color=c,
                fontsize=10,
            )

        for i, ((n, s, m), obj) in enumerate(zip(pairs, ("SFT", "GRPO"), strict=True)):
            weights = 100 / n.sum()
            left, right = grid[i]
            for j, (a, lim) in enumerate(zip((left, right), (cap, span), strict=True)):
                a.set_ylim(3.55, -0.55)
                a.set_xlim(-max(lim * 0.55, 0.05), max(lim * 1.3, 0.1))
                floor = min(
                    100 * z.min() / total.sum()
                    for total, x, y in pairs
                    for z in ((x, y) if j == 0 else (x - y,))
                )
                a.set_xlim(
                    min(
                        a.get_xlim()[0],
                        floor - 0.31 * lim,
                    ),
                    a.get_xlim()[1],
                )
                a.set_yticks([])
                a.set_xticks([])
                a.spines[:].set_visible(False)
                a.axvline(0, color="#8598A1", lw=1)
                for v in (0.5, 1.5, 2.5):
                    a.axhline(v, color=GRID, lw=0.7, zorder=-1)
            left.set_title(
                obj + "     对各自总正确率的贡献", loc="left", pad=9, fontsize=12.5
            )
            right.set_title(
                f"对分差的贡献      合计   {weights * sum(s - m):+.2f} 分",
                loc="left",
                pad=9,
                fontsize=12.5,
            )
            for j, name in enumerate(
                ("都错", "都对", "仅 " + order + " 对", "仅 MIX 对")
            ):
                left.text(
                    -0.041,
                    j,
                    f"{name}    {n[j]:,}",
                    ha="right",
                    va="center",
                    transform=left.get_yaxis_transform(),
                    color=INK,
                )
                bar(left, weights * s[j], j - 0.18, col, 0.235)
                bar(left, weights * m[j], j + 0.18, TEAL, 0.235)
                bar(right, weights * (s[j] - m[j]), j, INK, 0.36)
        fig.text(0.038, 0.789, "第 3 轮    次数", color=MUTED, fontsize=11)
        fig.text(0.392, 0.789, f"■  {order}", color=col, fontsize=11.5)
        fig.text(0.459, 0.789, "■  MIX", color=TEAL, fontsize=11.5)
        fig.text(0.84, 0.789, f"■  {order} 减 MIX", color=INK, fontsize=11.5)
        fig.text(
            0.038,
            0.088,
            "每组贡献是该组净增的正确次数除以全部作答次数，再乘 100。左侧同色四项之和等于该模型的总分变化，右侧四项之和等于分差变化。",
            fontsize=10.5,
        )
        fig.text(
            0.038,
            0.043,
            "分差增加既可能来自一方多答对，也可能来自另一方多答错。每题的偏好用十个旧排列估计。所有校正只修改末轮读出。",
            color=MUTED,
            fontsize=10.2,
        )
        buf = BytesIO()
        fig.savefig(buf, dpi=170)
        plt.close(fig)
        return buf.getvalue()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("pilot", "main"))
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    audit(a.group, a.folder)
    table = read_csv(a.folder, a.group + "-held-strata")
    seed = "101" if a.group == "pilot" else "mean"
    for order in ("MCI",) if a.group == "pilot" else ("MCI", "RR"):
        rows = [
            [
                r
                for r in table
                if r["order"] == order and r["seed"] == seed and r["objective"] == obj
            ]
            for obj in ("sft", "rl")
        ]
        data = render(a.group, order, rows)
        path = a.folder.parent / "figures" / f"{a.group}-matched-{order}.png"
        if a.check:
            need(path.read_bytes() == data, "Stale chart")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        print("verified", path.name)

"""How different groups of previously correct decisions contribute to total losses."""

from argparse import ArgumentParser
from pathlib import Path
from io import BytesIO
import numpy as np
from matplotlib import pyplot as plt, rc_context
from experiments.exposure_dynamics.figures import style, INK, MUTED, TEAL, GRID
from experiments.order_scale.panels import read_csv
from .figures import SERIES
from .corrections import audit, CLASSES, need, FOLDER


def loss_table(p):
    need([r["subset"] for r in p] == list(CLASSES), "All four groups required")
    out = []
    for i, k in enumerate(("mix_only", "seq_only")):

        def lost(j):
            return int(p[j]["neither"]) + int(p[j][k])

        out.append([lost(3), lost(4 + i)])
    return np.array(out)


def render(group, order, rows):
    with rc_context(style()):
        fig = plt.figure(figsize=(14.8, 8.6))
        label = "种子 101" if group == "pilot" else "三个种子的计数合并"
        fig.text(
            0.037, 0.933, "同一批作答，最后一轮纠正了什么、又改错了什么？", fontsize=19
        )
        fig.text(
            0.037,
            0.872,
            f"MMLU-Pro   ·   {label}   |   1,536 题 × 10 个排列。前两列按第 3 轮的共同结果分组，右列含所有改错作答。",
            fontsize=11,
            color=MUTED,
        )
        grid = fig.subplots(
            2,
            3,
            squeeze=False,
            gridspec_kw=dict(
                left=0.117,
                right=0.931,
                bottom=0.19,
                top=0.724,
                hspace=0.58,
                wspace=0.46,
                width_ratios=(1.0, 1.0, 1.52),
            ),
        )
        segments = ["#365A77", "#9DB7C7"]
        for j, (p, name) in enumerate(zip(rows, ("SFT", "GRPO"), strict=True)):
            loss = loss_table(p)
            for i, (key, title) in enumerate(
                zip(
                    (0, 3, None),
                    ("同错后答对", "同对后保住", "从对变错的总次数"),
                    strict=True,
                )
            ):
                a = grid[j, i]
                a.set_ylim(1.57, -0.61)
                a.set_yticks([0, 1], [order, "MIX"] if not i else ["", ""])
                a.tick_params(length=0, pad=7)
                a.set_axisbelow(True)
                a.grid(axis="x", color=GRID, lw=0.75)
                if not i:
                    a.set_ylabel(name, labelpad=16, fontsize=13, fontweight="bold")
                if i < 2:
                    r = p[key]
                    n = int(r["n"])
                    d = np.array([float(r[k]) for k in ("seq", "mix")])
                    a.set_title(f"{title}（%）  ·  {n:,} 次", fontsize=11, pad=11)
                    a.set_xlim(0, max(1, d.max() * 1.27) if i == 0 else 100)
                    a.barh([0, 1], d, color=[SERIES[order][1], TEAL], height=0.49)
                    for q, v in enumerate(d):
                        inside = i == 1 and v > 42
                        a.annotate(
                            f"{v:.2f}",
                            xy=(v, q),
                            xytext=((-6 if inside else 5), 0),
                            textcoords="offset points",
                            ha="right" if inside else "left",
                            va="center",
                            color="white" if inside else INK,
                            fontsize=11,
                        )
                else:
                    a.set_title(title, fontsize=11, pad=11)
                    most = max(1, loss.sum(1).max())
                    a.set_xlim(0, most * 1.18)
                    for k, color in enumerate(segments):
                        a.barh(
                            [0, 1],
                            loss[:, k],
                            left=loss[:, :k].sum(1),
                            height=0.49,
                            color=color,
                        )
                    for q, v in enumerate(loss):
                        for k, u in enumerate(v):
                            if u / most > 0.115:
                                a.text(
                                    v[:k].sum() + u / 2,
                                    q,
                                    f"{u:,}",
                                    ha="center",
                                    va="center",
                                    color="white" if k == 0 else INK,
                                    fontsize=10,
                                )
                        a.annotate(
                            f"{v.sum():,}",
                            (v.sum(), q),
                            xytext=(6, 0),
                            textcoords="offset points",
                            va="center",
                        )
        fig.text(
            0.04,
            0.103,
            "右列深色部分来自第 3 轮双方都对的作答，浅色部分来自只有该方法答对的作答。两部分之和是该方法所有从对改错的次数。",
            fontsize=10.5,
        )
        fig.text(
            0.04,
            0.055,
            "第 3、4 轮使用相同训练检查点。各排列计入次数，统计区间按题配对。图中的保留只描述增加一轮计算后的变化。",
            fontsize=10.2,
            color=MUTED,
        )
        f = BytesIO()
        fig.savefig(f, dpi=170)
        plt.close(fig)
        return f.getvalue()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("pilot", "main"))
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    audit(a.folder, a.group)
    results = read_csv(a.folder, a.group + "-corrections")
    seed = "101" if a.group == "pilot" else "mean"
    for order in ["MCI"] if a.group == "pilot" else ["MCI", "RR"]:
        rows = [
            [
                r
                for r in results
                if r["seed"] == seed and r["order"] == order and r["objective"] == obj
            ]
            for obj in ("sft", "rl")
        ]
        path = a.folder.parent / "figures" / f"{a.group}-moves-{order}.png"
        data = render(a.group, order, rows)
        if a.check:
            need(path.read_bytes() == data, "Stale chart")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        print("verified", path.name)

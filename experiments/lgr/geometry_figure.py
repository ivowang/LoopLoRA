"""Geometry of the four candidate directions and out-of-probe comparisons."""

import csv
import json

import numpy as np

from .geometry import METHODS, TASKS
from .metrics import require


def plot(plt, report):
    import matplotlib as mpl
    from matplotlib import colors
    from matplotlib.patches import Arc, FancyArrowPatch

    with mpl.rc_context():
        ink = "#172942"
        sub = "#4B6074"
        grid = "#DCE5EE"
        accent = "#2055BE"
        warm = "#B54D1F"
        green = "#007865"
        red = "#B34028"
        mpl.rcParams.update(
            {
                "font.family": mpl.rcParams["font.family"],
                "text.color": ink,
                "font.size": 11,
                "pdf.fonttype": 42,
                "axes.unicode_minus": False,
                "xtick.color": sub,
                "ytick.color": sub,
            }
        )
        with (report / "geometry-response.csv").open() as f:
            rows = [x for x in csv.DictReader(f) if x["period"] == "all"]
        with (report / "geometry-steps.csv").open() as f:
            angles = np.array(
                [float(row["max_rotation_deg"]) for row in csv.DictReader(f) if row["positive"] == "True"]
            )
        metrics = json.loads((report / "geometry-summary.json").read_text())
        require(tuple(r["method"] for r in rows) == METHODS, "Unmatched geometry methods")
        require(
            len(angles) == metrics["n"] and np.isclose(np.median(angles), metrics["median_angle_deg"]),
            "Mismatched geometry steps",
        )
        angle = metrics["median_angle_deg"]
        phi = np.deg2rad(angle / 2)
        c, s = np.cos(phi), np.sin(phi)
        fig = plt.figure(figsize=(14, 7.7), dpi=145)

        def tx(x, y, text, size=11, col=ink, weight="normal", ha="left"):
            return fig.text(x, y, text, fontsize=size, ha=ha, va="center", color=col, weight=weight)

        tx(
            0.034,
            0.952,
            "固定 Adam 步长与一阶下降量后，跨轮更新还能怎样调整？",
            21,
            weight="bold",
        )
        tx(
            0.035,
            0.894,
            "Ouro-1.4B   /   CRG 256k   /   第 8 → 9 项（string_manipulation）  /  原 LGR 轨迹上的局部估计",
            12,
            sub,
        )
        fig.add_artist(
            plt.Line2D([0.035, 0.965], [0.855, 0.855], lw=1, color=grid, transform=fig.transFigure)
        )
        tx(0.035, 0.809, "A    等一阶下降量的几何截面", 14, weight="bold")
        tx(0.035, 0.759, "以最大转角的中位数为例，取两方向张成的平面", 10.6, sub)
        axis = fig.add_axes([0.033, 0.495, 0.358, 0.251])
        axis.set_aspect("equal", adjustable="box")
        axis.axis("off")
        axis.set_xlim(-0.025, 1.148)
        axis.set_ylim(-0.256, 0.256)
        a = np.linspace(-0.255, 0.255, 300)
        axis.plot(np.cos(a), np.sin(a), lw=1.2, color="#9AAFC3", zorder=0)
        axis.fill([0, c, c], [0, s, -s], color="#EAF0F8", zorder=0)
        axis.plot([0, 1.06], [0, 0], lw=1.2, color=sub, ls=(0, (4, 3)))
        axis.plot([c, c], [-s, s], lw=1.15, ls=(0, (2, 2)), color="#627991")
        axis.text(1.07, 0, "$-g_{\\parallel}$", va="center", fontsize=11, color=sub)
        for sign, col in [(1, accent), (-1, warm)]:
            axis.add_patch(
                FancyArrowPatch(
                    (0, 0),
                    (c, sign * s),
                    shrinkA=0,
                    shrinkB=0,
                    arrowstyle="-|>",
                    mutation_scale=16,
                    color=col,
                    lw=2.4,
                )
            )
        axis.scatter([0], [0], s=19, color=ink, zorder=5)
        axis.add_patch(Arc((0, 0), 1.04, 1.04, theta1=-angle / 2, theta2=angle / 2, lw=1.1, color=ink))
        axis.text(0.681, 0.036, f"{angle:.2f}°", fontsize=14, ha="center", va="center", weight="bold")
        axis.text(0.72, -0.058, "最大转角", fontsize=10.2, color=sub, ha="center")
        axis.text(0.802, s + 0.018, "Adam", weight="bold", color=accent, ha="center", fontsize=11.5)
        axis.text(0.771, -s - 0.039, "最远可行方向", color=warm, ha="center", fontsize=11.4)
        axis.text(0.08, 0.111, "同一投影长度", fontsize=11.2, color=sub, ha="left")
        tx(0.035, 0.472, "每一步的最大可行转角", 11.8, weight="bold")
        ax = fig.add_axes([0.069, 0.239, 0.299, 0.187])
        ordered = np.sort(angles)
        ax.plot(ordered, np.arange(1, len(ordered) + 1) * 100 / len(ordered), color=accent, lw=2.2)
        ax.set_xlim(0, 180)
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.set_xticks([0, 45, 90, 135, 180], ["0°", "45°", "90°", "135°", "180°"])
        ax.tick_params(length=0, pad=5, labelsize=9.5)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.plot([angle, angle], [0, 50], lw=1, ls="--", color=accent)
        ax.scatter([angle], [50], color=accent, s=26, zorder=5)
        ax.text(
            35,
            45,
            f"最大转角中位数 {angle:.2f}°",
            fontsize=10.4,
            color=accent,
            va="center",
        )
        ax.text(168, 80, "累计步数占比", color=sub, ha="right", fontsize=9.5)
        tx(0.035, 0.161, "同一步长下，当前批一阶下降量的最大相对提升", 10.6, sub)
        tx(0.035, 0.114, f"中位数  +{metrics['median_room_pct']:.2f}%", 14, accent, "bold")
        fig.add_artist(
            plt.Line2D([0.403, 0.403], [0.102, 0.818], lw=1, color=grid, transform=fig.transFigure)
        )
        tx(0.428, 0.809, "B    旧任务的局部平方扰动相对 Adam 的变化", 14, weight="bold")
        tx(
            0.428,
            0.759,
            "在同一步比较，负数表示估计扰动减少。每个单元格都使用当步探针计分。",
            10.5,
            sub,
        )
        cols = [0.667, 0.787, 0.906]
        for x, t, label in zip(
            cols,
            ["当步全用", "当步留一", "此前 32 步"],
            ["八项参与选向", "其余七项选向", "只用此前记录"],
        ):
            tx(x, 0.702, t, 11.6, weight="bold", ha="center")
            tx(x, 0.668, label, 9.3, sub, ha="center")
        keys = TASKS + ["task_mean_pct", "pooled_pct"]
        names = [k.replace("_", " ") for k in keys[:8]] + ["八项等权均值", "全部扰动总量"]
        for i, (k, label) in enumerate(zip(keys, names)):
            y = 0.615 - i * 0.0515 - (0.018 if i >= 8 else 0.0)
            tx(0.428, y, label, 11.3 if i < 8 else 11.6, ink, "normal" if i < 8 else "bold")
            for x, row in zip(cols, rows):
                v = float(row[k])
                col = green if v < 0 else red
                tint = 0.055 + min(abs(v) / 37, 0.99) * 0.25
                shade = np.array(colors.to_rgb(col)) * tint + (1 - tint) * np.ones(3)
                fig.add_artist(
                    plt.Rectangle(
                        (x - 0.058, y - 0.0243),
                        0.116,
                        0.0486,
                        color=shade,
                        lw=0,
                        transform=fig.transFigure,
                        zorder=0,
                    )
                )
                tx(
                    x,
                    y,
                    f"{v:+.2f}%",
                    11,
                    ink if abs(v) < 1 else col,
                    "bold" if i >= 8 else "normal",
                    ha="center",
                )
        fig.add_artist(
            plt.Line2D([0.428, 0.965], [0.226, 0.226], lw=1.0, color=grid, transform=fig.transFigure)
        )
        tx(
            0.035,
            0.047,
            f"只取 Adam 一阶预测下降为正的 {len(angles):,} 步。历史窗口另去掉首步。留一项时每项各选一次方向。局部扰动不等于实际遗忘率。",
            10.3,
            sub,
        )
        return fig

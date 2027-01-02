"""Paired change as a function of delivery length, and exact losing-side verdicts."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from itertools import product

import numpy as np
from matplotlib import pyplot as plt, rc_context
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
from experiments.exposure_dynamics.figures import style, INK

from . import answer_budget as ab
from .figures import TXT, TARGET, SIGNED, SURVEYS, frame, index, fmt
from .panels import INTERNAL, OBJECTIVES, read_csv

ORDER = (
    *INTERNAL,
    "mean",
    "math500",
    "gsm8k",
    "aime2024",
    "aime2025",
    "humanevalplus",
    "mbppplus",
    "livecodebench_v6",
    "ifeval",
    "ifbench",
)
NAMES = {**TXT, **SURVEYS, "livecodebench_v6": "LCB v6 子集"}
HEIGHTS = np.arange(len(ORDER)) + np.repeat([0.0, 0.6, 1.2, 1.8], [4, 4, 3, 2])


def reader(rows):
    indexed = index(rows, ("objective", "suite", "left", "right", "measure"))

    def read(o, n, k, field="count"):
        key = (o, n, "MCI", "MIX", k)
        if key not in indexed:
            raise ValueError("Missing contrast")
        r = indexed[key]
        if int(r["n"]) != 3 * (288 if n == "mean" else ab.SUITES[n]):
            raise ValueError("Unexpected denominator")
        return int(r[field]) if field == "count" else float(r[field])

    return read


def components(rows):
    read = reader(rows)
    out = np.empty((2, len(ORDER), len(ab.LIMITS), 3))
    for i, j, step in product(range(2), range(len(ORDER)), range(len(ab.LIMITS))):
        o, n, b = OBJECTIVES[i], ORDER[j], ab.LIMITS[step]
        won, lost, both, net = (
            read(o, n, f"{k}_{b}") for k in ("win", "loss", "both", "net")
        )
        if won - lost + both != net or (
            b == 1024 and (both or net != read(o, n, "final"))
        ):
            raise ValueError("Inconsistent delivery curve")
        out[i, j, step] = won, -lost, both
    return out


def causes(rows):
    read = reader(rows)
    out = np.empty((2, len(ORDER), 5, 2), int)
    for i, j in product(range(2), range(len(ORDER))):
        o, n = OBJECTIVES[i], ORDER[j]
        for k, q in enumerate(ab.CAUSES):
            out[i, j, k] = [read(o, n, f"{q}_{r}") for r in ("win", "loss")]
        total = [read(o, n, r + "_1024") for r in ("win", "loss")]
        out[i, j, 4] = total
        if not np.array_equal(out[i, j, :4].sum(0), total) or total[0] - total[
            1
        ] != read(o, n, "final"):
            raise ValueError("Inconsistent contribution")
    return out


def draw(rows, mode):
    r = reader(rows)
    denom = np.array([3 * (288 if k == "mean" else ab.SUITES[k]) for k in ORDER])
    if mode == "curve":
        data = components(rows).sum(3)
        fig = frame(
            "只计在指定生成量内交出的合格回答，两种训练相差多少？",
            "完整训练 2,304 题  ·  三个种子  ·  颜色和数字为分块 MCI 减批内混合 MIX（百分点）  ·  列标题为回答 token 数上限",
            "分母始终是该任务全部题次。512 档要求原始判分通过且实际生成不超过 512 token。末列为主通过率差。粗框表示逐项 95% 题目区间未覆盖零。",
            "使用同一次 1,024 token 上限下的原始解码结果，未截短重判。浅色为接近零，蓝绿为分块较高，棕色为混合较高。没有对 12 项评测加权求总分。",
            size=(14.3, 9.1),
        )
        labels = list(map(lambda k: f"{k:,}", ab.LIMITS))
    else:
        values = causes(rows)
        data = values[:, :, :, 0] - values[:, :, :, 1]
        fig = frame(
            "两种训练各自答对的题，另一侧是什么判决？",
            "每格为仅分块正确题次 / 仅混合正确题次  ·  颜色按两数之差占该任务总题次的百分比  ·  两侧均正确和均错误均不进格内计数",
            "先看失败侧是否触顶，再按原判题器结果区分无效、执行失败和已正常作答但判错。题次包括三种训练种子。末列是前四列分别求和。",
            "蓝绿表示分块独对较多，棕色表示混合独对较多。触顶与失败同时出现不能证明增加生成量会改判。三领域开发集各 96 题，外部逐项单列。",
            size=(14.3, 9.1),
        )
        labels = ["触顶", "无效", "执行失败", "判错", "合计"]
    pp = data * 100 / denom[None, :, None]
    norm = TwoSlopeNorm(
        vmin=-max(1.0, np.abs(pp).max()), vcenter=0, vmax=max(1.0, np.abs(pp).max())
    )
    for i, obj in enumerate(OBJECTIVES):
        ax = fig.add_axes([0.157 + i * 0.421, 0.143, 0.392, 0.620])
        ax.set(xlim=(0, 5.19), ylim=(HEIGHTS[-1] + 0.52, -0.55))
        ax.set_title(TARGET[obj], pad=32, fontsize=13.1)
        ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.69], labels)
        ax.xaxis.tick_top()
        ax.set_yticks(
            HEIGHTS,
            [
                "三域合计" if k == "mean" and mode == "failures" else NAMES[k]
                for k in ORDER
            ]
            if i == 0
            else [""] * len(ORDER),
        )
        ax.tick_params(length=0, labelsize=10.1, pad=6)
        for j, n in enumerate(ORDER):
            for k in range(5):
                x = k + (0.19 if k == 4 else 0.0)
                y = HEIGHTS[j]
                value = float(pp[i, j, k])
                flag = False
                if mode == "curve":
                    key = "net_" + str(ab.LIMITS[k])
                    if abs(r(obj, n, key, "change") - value) > 1.0e-5:
                        raise ValueError("Curve and labels differ")
                    flag = r(obj, n, key, "low") > 0 or r(obj, n, key, "high") < 0
                    label = fmt(value)
                else:
                    win, loss = values[i, j, k]
                    label = f"{win} / {loss}"
                bg = SIGNED(norm(value))
                dark = np.dot(bg[:3], [0.21, 0.72, 0.07]) < 0.51
                ax.add_patch(
                    Rectangle(
                        (x + 0.013, y - 0.459),
                        0.974,
                        0.918,
                        facecolor=bg,
                        edgecolor=INK if flag else "none",
                        lw=1.3,
                    )
                )
                ax.text(
                    x + 0.5,
                    y,
                    label,
                    color="white" if dark else INK,
                    va="center",
                    ha="center",
                    fontsize=9.5 if mode != "curve" else 10.5,
                    weight="bold" if k == 4 else "normal",
                )
    return fig


def render(d, check):
    ab.rebuild(d, True, False)
    rows = read_csv(d, "contrasts")
    with rc_context(style()):
        for mode in ("curve", "failures"):
            fig = draw(rows, mode)
            stream = BytesIO()
            fig.savefig(stream, dpi=165, facecolor="white")
            plt.close(fig)
            p = d.parent / "figures" / (mode + ".png")
            if check:
                if p.read_bytes() != stream.getvalue():
                    raise ValueError("Stale " + mode)
            else:
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(stream.getvalue())
            print("verified", mode)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=ab.FOLDER)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    render(args.folder, args.check)

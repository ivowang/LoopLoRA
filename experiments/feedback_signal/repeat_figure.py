"""One view of unconditional incidence and conditional cross-seed recurrence."""

from io import BytesIO
from pathlib import Path
import argparse
import math

from .figures import style, LABEL, TEAL, MUTED, INK, RIGHT, RULE, mpl, plt, Rectangle
from .schema import DOM
from .repeated import CONTRASTS
from .repeat_report import ROOT, read_counts, put, publish

OCHRE = "#BB5C28"


def render(tables):
    lookup = {(r["contrast"], r["domain"]): r for r in tables["full"] if r["seed"] == "all"}
    follow = {
        (r["contrast"], r["domain"]): r
        for r in tables["directions"]
        if r["seed"] == "all" and r["scale"] == "eight"
    }
    with mpl.rc_context(style()):
        fig = plt.figure(figsize=(14.4, 8.25), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(100, 0))
        ax.axis("off")

        def label(x, y, v, color=INK, s=11, align="left"):
            ax.text(x, y, v, color=color, fontsize=s, ha=align, va="center")

        def block(x, y, width, color, height=2.32):
            if width > 0:
                ax.add_patch(Rectangle((x, y - height / 2), width, height, color=color, lw=0))

        label(3, 5, "换一个训练种子，同一题仍然只在一侧有区分信号吗？", s=19)
        label(
            3,
            10.3,
            "Ouro    /    GRPO 192 步    /    3 个训练种子    /    每域 768 题    /    每题 8 次采样中既有成功也有失败，记作有区分信号",
            MUTED,
            11.2,
        )
        label(3, 17.4, "训练对照", s=12.7)
        label(19, 17.4, "A    全部题中，仅一侧有信号的比例", s=12.7)
        label(56.5, 17.4, "B    取左图这些题，换种子后各占多少", s=12.7)
        label(19, 22, "深蓝为仅靠一次成功或失败", RIGHT, 10.4)
        label(40, 22, "单侧占比", MUTED, 10.4, "right")
        label(48.6, 22, "其中深蓝", RIGHT, 10.4, "right")
        for x, name, color in [
            (77.6, "同向", TEAL),
            (84.1, "反向", OCHRE),
            (95.7, "两侧相同", MUTED),
        ]:
            label(x, 22, name, color, 10.4, "right")
        for x, name, color in [
            (56.5, "同向", TEAL),
            (61.8, "反向", OCHRE),
            (67.0, "相同", RULE),
        ]:
            block(x, 22, 1.3, color, 1.45)
            label(x + 1.7, 22, name, MUTED, 9.6)
        peak = max(5, 5 * math.ceil(max(r["changed_pct"] for r in lookup.values()) / 5))
        for x in [0, peak / 2, peak]:
            label(19 + 15 * x / peak, 25.7, f"{x:g}%", MUTED, 9.3, "center")

        def pct(v):
            return "—" if v is None else f"{v:.1f}%"

        for j, (key, name) in enumerate(
            zip(CONTRASTS, ("MCI / MIX", "RR / MIX", "MCI / RR", "MCI 重训"))
        ):
            y0 = 29.6 + 17.7 * j
            label(3, y0, name, INK, 11.1)
            for i, d in enumerate(("all", *DOM) if j < 3 else ("all",)):
                y = y0 + i * 3.88
                a = lookup[key, d]
                b = follow.get((key, d))
                label(13, y, LABEL[d], INK if i == 0 else MUTED, 10.9 if i == 0 else 10.2)
                w = a["changed_pct"] * 15 / peak
                block(19, y, 15, "#F2F5F8")
                block(19, y, w, "#B3CADB")
                block(19, y, w * (a["k1_pct"] or 0) / 100, RIGHT)
                label(40, y, pct(a["changed_pct"]), INK, 10.6, "right")
                label(48.6, y, pct(a["k1_pct"]), RIGHT, 10.6, "right")
                if b and b["changed"]:
                    x = 56.5
                    for f, z, color, tone in [
                        ("same", 77.6, TEAL, TEAL),
                        ("reverse", 84.1, OCHRE, OCHRE),
                        ("neutral", 95.7, RULE, MUTED),
                    ]:
                        v = b[f + "_given_change"]
                        block(x, y, 14.5 * v / 100, color)
                        label(z, y, pct(v), tone, 10.6, "right")
                        x += 14.5 * v / 100
                else:
                    label(
                        56.5,
                        y,
                        "仅 211 同配置重训，不做跨种子对照" if j == 3 else "没有单侧变化",
                        MUTED,
                        10,
                    )
            if j < 3:
                ax.plot([3, 96], [y0 + 15, y0 + 15], lw=0.8, color=RULE)
        label(
            3,
            89.5,
            "A    深蓝部分指单侧答对 1 次或 7 次，去掉那一次不同的结果后，两侧都不再有组内差异。",
            MUTED,
            10.5,
        )
        label(
            3,
            94.3,
            "B    只以首个种子出现单侧差异的题为分母，合并 6 种有序种子对。同向表示同一侧有差异，相同包括两侧都有或都没有。",
            MUTED,
            10.5,
        )
        stream = BytesIO()
        fig.savefig(stream, format="png", dpi=165, metadata={"Software": "Matplotlib"})
        plt.close(fig)
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    records = publish(read_counts(args.folder), args.folder, True)
    put(args.folder / "figures" / "repeated-feedback.png", render(records), args.check)

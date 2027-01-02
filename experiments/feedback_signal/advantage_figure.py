"""Exact sequence divergence and group normalization. No sample text or identifiers."""

from argparse import ArgumentParser
from io import BytesIO

from .figures import style, TEAL, RIGHT, MUTED, RULE, INK, mpl, plt
from .advantage import LENGTHS
from .advantage_report import run
from .repeat_report import ROOT, put

ORANGE = "#AC4D15"
VIOLET = "#805681"


def render(contrasts, groups):
    by_stage = {r["stage"]: r for r in groups}
    names = {
        "second": "第 2 步",
        "math_rest": "数学 3–64",
        "code": "代码 65–128",
        "if": "指令 129–192",
    }
    with mpl.rc_context(style()):
        fig = plt.figure(figsize=(14.8, 8.4))
        fig.text(0.042, 0.933, "同配置再训，哪些回答和奖励发生变化？", fontsize=19)
        fig.text(
            0.042,
            0.878,
            "Ouro    /    在线 GRPO    /    两次训练按同一道题和同一采样序号配对    /    左图为种子 211 的 MCI 重训",
            color=MUTED,
            fontsize=11,
        )
        fig.text(0.043, 0.796, "A    生成到各位置时，已经出现不同 token 的比例", fontsize=13)
        ax = fig.add_axes([0.072, 0.357, 0.407, 0.350], xlim=(-0.12, 10.12), ylim=(-1.5, 102))
        ax.set_xticks(range(0, 11, 2), labels=[str(t) for t in LENGTHS[::2]])
        ax.set_yticks(range(0, 101, 25), labels=[f"{t}%" for t in range(0, 101, 25)])
        ax.grid(axis="y", color=RULE)
        ax.tick_params(colors=MUTED, labelsize=9.7, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        for (stage, name), color, mkr in zip(
            names.items(), (ORANGE, RIGHT, VIOLET, TEAL), ("D", "s", "^", "o"), strict=True
        ):
            row = by_stage[stage]
            ax.plot(
                range(len(LENGTHS)),
                [100 * row[f"by_{k}"] / row["pairs"] for k in LENGTHS],
                color=color,
                label=name,
                marker=mkr,
                lw=1.9,
                markersize=4.2,
            )
        ax.legend(
            ncol=4,
            loc="lower left",
            bbox_to_anchor=(-0.05, 1.01),
            borderaxespad=0,
            handlelength=1.24,
            columnspacing=1.25,
            fontsize=9.3,
            frameon=False,
        )
        ax.set_xlabel("生成 token 位置（对数刻度）", labelpad=8)
        fig.text(0.539, 0.796, "B    同批回答的奖励变化和优势变化", fontsize=13)
        ax = fig.add_axes([0.542, 0.358, 0.42, 0.35], xlim=(-26, 100), ylim=(3.65, -0.70))
        selected = [r for r in contrasts if r["seed"] == "all" and r["domain"] == "all"]
        for j, row in enumerate(selected):
            total = row["pairs"]
            values = [
                100 * row[k] / total for k in ("reward_and_adv", "only_adv", "only_reward")
            ]
            name = (
                row["contrast"].replace("-", " / ")
                if row["contrast"] != "repeat"
                else "MCI 重训"
            )
            ax.text(-26, j, name, va="center", ha="left", color=INK, fontsize=10)
            left = 0
            for k, (v, c, t) in enumerate(
                zip(
                    values,
                    (RIGHT, ORANGE, VIOLET),
                    ("两者都变", "仅优势变", "仅奖励变"),
                    strict=True,
                )
            ):
                ax.barh(j, v, height=0.44, left=left, color=c, label=t if not j else None)
                if v > 10:
                    ax.text(
                        left + v / 2,
                        j,
                        f"{v:.1f}%",
                        color="white",
                        va="center",
                        ha="center",
                        fontsize=9.3,
                    )
                left += v
            if left < 90:
                ax.text(left + 1.5, j, f"{left:.1f}%", va="center", color=MUTED, fontsize=9.6)
        for x in (0, 25, 50, 75, 100):
            ax.axvline(x, color=RULE, zorder=0, lw=0.8)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_yticks([])
        ax.set_xticks(range(0, 101, 25), labels=[f"{x}%" for x in range(0, 101, 25)])
        ax.tick_params(colors=MUTED, labelsize=9.7, length=0)
        ax.legend(
            ncol=3,
            loc="lower left",
            bbox_to_anchor=(0.01, 1.01),
            borderaxespad=0,
            fontsize=9.5,
            handlelength=1.15,
            columnspacing=1.15,
            frameon=False,
        )
        ax.set_xlabel("占所有配对回答的比例", labelpad=8)
        fig.text(0.043, 0.209, "C    仅优势变化的贡献", fontsize=12.4)
        fig.text(0.043, 0.146, "占优势变化的条数", color=MUTED, fontsize=10.4)
        fig.text(0.043, 0.102, "占优势差的平方和", color=MUTED, fontsize=10.4)
        for j, row in enumerate(selected):
            x = 0.30 + 0.175 * j
            name = (
                row["contrast"].replace("-", " / ")
                if row["contrast"] != "repeat"
                else "MCI 重训"
            )
            fig.text(x, 0.209, name, ha="center", color=INK, fontsize=10.7)
            for y, k in ((0.146, "count_share_pct"), (0.102, "energy_share_pct")):
                v = row[k]
                fig.text(
                    x,
                    y,
                    "—" if v is None else f"{v:.1f}%",
                    ha="center",
                    color=ORANGE,
                    fontsize=11.4,
                )
        fig.text(
            0.043,
            0.033,
            "A 的分母含已正常结束的相同序列。B、C 前三组各合并三个种子，重训仅种子 211。仅优势变化指该条奖励相同，所在题组的成功次数不同。",
            color=MUTED,
            fontsize=9.9,
        )
        stream = BytesIO()
        fig.savefig(stream, dpi=170, format="png", metadata={"Software": "Matplotlib"})
        plt.close(fig)
    return stream.getvalue()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run(ROOT, False, True, False)
    put(ROOT / "figures" / "same-reward.png", render(*result), args.check)

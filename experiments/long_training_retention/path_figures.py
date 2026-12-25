"""Signed, disjoint endpoint advantages at matched data exposure budgets."""

from .analysis import TRACE, CRG
from .catalog import read_csv, require
from .figures import setup, NAVY, GREEN, BLUE, RED, GRID, TINT, MUTED
from .gap_figures import NAMES, signed
from .task_gaps import OUT, SHORT, LONG


def method(r):
    return r["method"].replace("Multi-depth Fisher 8", "Multi-depth Fisher")


def figure(plt, rows, heading, sub, note, *, items=False, fixed=False):
    from matplotlib.patches import Rectangle

    n = len(rows)
    height = 2.84 + 0.425 * n
    fig = plt.figure(figsize=(15.4, height), facecolor="white")
    lower, upper = 1.08 / height, 1 - 1.54 / height
    dh = (upper - lower) / n
    fig.text(0.023, 1 - 0.37 / height, heading, fontsize=17.5, weight="bold")
    fig.text(0.023, 1 - 0.70 / height, sub, fontsize=11, color=MUTED)
    yhead = upper + 0.18 / height
    if not items:
        fig.text(0.023, yhead, "底座和基准", size=10.4)
        fig.text(0.129, yhead, "顺序方法", size=10.4)
    else:
        fig.text(0.023, yhead, "任务", size=10.4)
        fig.text(0.186, yhead, "题数", ha="right", size=10.4)
    xval = (0.645, 0.734, 0.814, 0.894, 0.974)
    labels = ("顺序领先", "即时未得", "随后丢失", "净差", "丢失占比")
    colors = (GREEN, BLUE, RED, NAVY, MUTED)
    for x, txt, c in zip(xval, labels, colors, strict=True):
        fig.text(x, yhead, txt, ha="right", color=c, size=10.8, weight="bold")
    if fixed:
        bounds = (-10, 45)
        ticks = [-10, 0, 10, 20, 30, 40]
    elif items:
        bounds = (-25, 35)
        ticks = [-20, -10, 0, 10, 20, 30]
    else:
        bounds = (-10, 15)
        ticks = [-10, -5, 0, 5, 10, 15]
    ax = fig.add_axes([0.253, lower, 0.319, upper - lower], facecolor="none")
    ax.set_xlim(*bounds)
    ax.set_xticks(ticks, labels=[str(abs(t)) for t in ticks])
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9.5, length=0, pad=6)
    ax.grid(axis="x", lw=0.7, color=GRID)
    ax.axvline(0, lw=0.95, color=NAVY, zorder=1)
    x0 = 0.253 + 0.319 * (-bounds[0]) / (bounds[1] - bounds[0])
    fig.text(x0 - 0.011, yhead, "顺序", color=GREEN, ha="right", size=10.5)
    fig.text(x0 + 0.011, yhead, "混合", color=MUTED, ha="left", size=10.5)
    for i, r in enumerate(rows):
        y = upper - (i + 0.5) * dh
        if items:
            if i == n - 1:
                fig.add_artist(
                    Rectangle((0.012, y - 0.5 * dh), 0.977, dh, facecolor=TINT, edgecolor="none", zorder=-1)
                )
            fig.text(0.023, y, r.get("task", "任务均值"), size=10.8, va="center")
            fig.text(0.186, y, r.get("n", ""), size=9.8, ha="right", color=MUTED, va="center")
        else:
            if i == 0 or r["tag"] != rows[i - 1]["tag"]:
                fig.text(0.023, y, NAMES[r["tag"]], size=10.1, va="center", weight="bold")
                if i:
                    fig.add_artist(
                        plt.Line2D(
                            [0.012, 0.986], [y + 0.5 * dh] * 2, transform=fig.transFigure, color=GRID, lw=0.8
                        )
                    )
            fig.text(0.129, y, method(r), size=10.2, va="center")
        pre, lost, seq, net = [float(r[k]) for k in ("map_100", "map_110", "sequential_only", "net")]
        require(
            abs(pre + lost - seq - net) < 1e-8 and -seq >= bounds[0] and pre + lost <= bounds[1],
            "Check chart bounds",
        )
        ax.barh(i, -seq, 0.55, color=GREEN)
        ax.barh(i, pre, 0.55, color=BLUE)
        ax.barh(i, lost, 0.55, left=pre, color=RED)
        part = r["share_110_pct"]
        lab = [f"{round(x, 10):.2f}" for x in (seq, pre, lost)] + [
            signed(round(net, 10)),
            f"{float(part):.1f}%" if part else "—",
        ]
        for x, txt, c in zip(xval, lab, colors, strict=True):
            fig.text(x, y, txt, size=10.4, ha="right", va="center", color=c)
    fig.text(
        0.023,
        0.438 / height,
        "每道题分别计算两侧的领先分。净差 = 即时未得 + 随后丢失 − 顺序领先。丢失占比以混合领先的全部分值为分母。",
        size=10.3,
    )
    fig.text(0.023, 0.17 / height, note, size=9.8, color=MUTED)
    return fig


def prefix_plot(plt):
    """Show how restricting the mixed reference to seen tasks changes each acquisition gap."""
    from .figures import save
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    totals = read_csv(OUT / "prefix.csv")
    rows = read_csv(OUT / "prefix-by-task.csv")
    fig = plt.figure(figsize=(14.3, 7.2), facecolor="white")
    fig.text(0.023, 0.94, "换用已见任务的混合参照后，InfLoRA 的即时分差如何变化", size=17.5, weight="bold")
    fig.text(
        0.023,
        0.888,
        "Ouro CRG   ·   种子 101   ·   开发集   ·   横轴为混合 LoRA 减去 InfLoRA 的即时分。正值表示混合训练得分更高。",
        size=11,
        color=MUTED,
    )
    top, bot = 0.752, 0.158
    step = (top - bot) / 11
    fig.add_artist(Rectangle((0.012, bot), 0.976, step, facecolor=TINT, edgecolor="none", zorder=-1))
    fig.text(0.023, 0.784, "任务", size=10.6)
    for i, t in enumerate([*CRG, "任务均值"]):
        fig.text(
            0.023, top - (i + 0.5) * step, t, size=10.6, va="center", weight="bold" if i == 10 else "normal"
        )
    for budget, left in [(128000, 0.177), (256000, 0.593)]:
        data = [r for r in rows if int(r["budget"]) == budget] + [
            r for r in totals if int(r["budget"]) == budget
        ]
        require(
            len(data) == 11 and [r["task"] for r in data[:-1]] == list(CRG),
            "Unexpected source for prefix plot",
        )
        m, c, a = ([float(r[key]) for r in data] for key in ("M", "C", "A"))
        fig.text(left, 0.784, f"{budget // 1000}k 次暴露", size=11.2, weight="bold")
        full = left + 0.306
        seen = left + 0.382
        fig.text(full, 0.784, "全部十项", ha="right", size=10.2, color=BLUE)
        fig.text(seen, 0.784, "已见任务", ha="right", size=10.2, color=RED)
        ax = fig.add_axes([left, bot, 0.232, top - bot], facecolor="none")
        ax.set(xlim=(-14, 30), ylim=(10.5, -0.5), xticks=[-10, 0, 10, 20, 30], yticks=[])
        ax.tick_params(axis="x", length=0, labelsize=9.8, pad=6)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.axvline(0, lw=1.1, color=NAVY)
        for i, (mm, cc, aa) in enumerate(zip(m, c, a, strict=True)):
            x, y = mm - aa, cc - aa
            require(-13 < min(x, y) and max(x, y) < 29, "Clipped score contrast")
            ax.plot([x, y], [i, i], color=MUTED, lw=1.15, zorder=1)
            ax.scatter(x, i, s=50, color=BLUE, zorder=2)
            ax.scatter(y, i, s=23, color=RED, marker="D", edgecolor="white", linewidth=0.45, zorder=3)
            fig.text(full, top - (i + 0.5) * step, signed(x), ha="right", va="center", size=10.3, color=BLUE)
            fig.text(seen, top - (i + 0.5) * step, signed(y), ha="right", va="center", size=10.3, color=RED)
    for x, mark, c, s in [
        (0.023, "o", BLUE, "混合全部十项减即时分"),
        (0.245, "D", RED, "只混合前 i 项减即时分"),
    ]:
        fig.add_artist(
            Line2D([x + 0.004], [0.061], marker=mark, markersize=6, color=c, transform=fig.transFigure)
        )
        fig.text(x + 0.017, 0.061, s, size=10.3, va="center", color=c)
    fig.text(
        0.488,
        0.061,
        "每个前缀的任务和暴露量与顺序训练匹配。各个前缀的混合模型分别训练。",
        va="center",
        size=10.3,
        color=MUTED,
    )
    save(plt, fig, OUT, "prefix")


def history_plot(plt):
    """Disjoint outcomes on the same CRG prompts. Counts, no resampling of unions."""
    from matplotlib.patches import Rectangle
    from .figures import GOLD, save

    data = [r for r in read_csv(OUT / "crg-histories.csv") if int(r["budget"]) == 256000]
    require(len(data) == 40, "Expected two models by two methods")
    fig = plt.figure(figsize=(14.2, 10.3), facecolor="white")
    put = fig.text
    put(0.03, 0.951, "CRG  256k     混合终点答对的题，顺序模型在哪个阶段答对过", weight="bold", size=18.4)
    put(
        0.03,
        0.918,
        "开发集 · 种子 101 · 每组 2,560 题。只从该任务刚学完时起，逐题核对其后每个任务边界。单位为题。",
        color=MUTED,
        size=11.4,
    )

    def panel(bottom, top, n, bounds, ticks):
        ax = fig.add_axes([0.245, bottom, 0.347, top - bottom], facecolor="none")
        ax.set(xlim=bounds, ylim=(n - 0.5, -0.5), yticks=[])
        ax.set_xticks(ticks, labels=[str(abs(v)) for v in ticks])
        ax.grid(axis="x", lw=0.65, color=GRID)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        ax.tick_params(axis="x", length=0, pad=4, labelsize=9)

        def row(i, values, colors, *, header=False):
            y = top + 0.018 if header else top - (i + 0.5) * (top - bottom) / n
            for x, v, c in zip((0.665, 0.741, 0.813, 0.888, 0.969), values, colors, strict=True):
                put(
                    x,
                    y,
                    str(v),
                    ha="right",
                    va="center",
                    size=10.8,
                    color=c,
                    weight="bold" if header else "normal",
                )
            return y

        return ax, row

    put(0.03, 0.858, "01    混合答对、顺序最终答错的题", weight="bold", size=14)
    put(0.392, 0.858, "三段相加为右侧合计。反向列为顺序最终答对、混合答错的题。", size=10.6, color=MUTED)
    ax, row = panel(0.625, 0.795, 4, (0, 180), [0, 30, 60, 90, 120, 150, 180])
    colors = (RED, GOLD, BLUE, NAVY, GREEN)
    row(0, ["即时答对", "仅中间对", "均未答对", "合计", "反向"], colors, header=True)
    for j, (tag, method_id) in enumerate(
        ((t, m) for t in ("ouro-crg", "inkling-crg") for m in ("inflora", "fisher"))
    ):
        part = [r for r in data if r["tag"] == tag and r["method"] == method_id]
        require([r["task"] for r in part] == list(CRG), "Changed task order")
        v = [sum(int(r[k]) for r in part) for k in ("old", "later", "never", "mixed_only", "final_only")]
        require(sum(v[:3]) == v[3] <= 180, "Inconsistent mixed-only answers")
        y = row(j, v, colors)
        if j % 2 == 0:
            put(0.03, y, tag.split("-")[0].capitalize(), va="center", weight="bold")
        put(0.103, y, "InfLoRA" if method_id == "inflora" else "Multi-depth Fisher", va="center", size=10.8)
        for idx in range(3):
            ax.barh(j, v[idx], height=0.53, left=sum(v[:idx]), color=colors[idx])
    put(0.03, 0.548, "02    Inkling · InfLoRA 在每项上答对过哪些题", size=14, weight="bold")
    put(
        0.03,
        0.514,
        "顺序侧取从刚学完到最后至少答对一次的题。两侧重合的题不进入差异条形图。",
        size=10.8,
        color=MUTED,
    )
    ax, row = panel(0.133, 0.452, 10, (-50, 50), [-40, -20, 0, 20, 40])
    colors = (GREEN, BLUE, NAVY, MUTED, MUTED)
    row(0, ["仅顺序", "仅混合", "重合", "顺序总数", "混合总数"], colors, header=True)
    put(0.39, 0.469, "仅顺序", color=GREEN, size=10.5, ha="right", va="center")
    put(0.448, 0.469, "仅混合", color=BLUE, size=10.5, va="center")
    cells = [r for r in data if r["method"] == "inflora" and r["tag"] == "inkling-crg"]
    for j, r in enumerate(cells):
        e, u, k, m = [int(r[f]) for f in ("ever_only", "never", "ever", "mixed")]
        require(k - e == m - u and max(e, u) <= 50, "Disjoint totals differ")
        y = row(j, (e, u, k - e, k, m), colors)
        if r["task"] == "jugs":
            require((k, m, k - e, e, u, int(r["stages"])) == (112, 112, 75, 37, 37, 4), "Changed caption")
            fig.add_artist(
                Rectangle((0.018, y - 0.0157), 0.964, 0.0314, facecolor=TINT, edgecolor="none", zorder=-1)
            )
        put(0.03, y, f"{j + 1:02d}", va="center", size=9.2, color=MUTED)
        put(0.062, y, r["task"], va="center", size=10.9)
        ax.barh(j, -e, height=0.58, color=GREEN)
        ax.barh(j, u, height=0.58, color=BLUE)
    put(
        0.03,
        0.068,
        "jugs 的两侧各 112 题，重合 75 题，分别有 37 题只在一侧答对。顺序侧共查看四个检查点，混合侧只查看终点。",
        size=11.3,
        weight="bold",
    )
    put(
        0.03,
        0.033,
        "逐题取并集需要参考答案，不能当作单一检查点的成绩。混合与静态 InfLoRA 使用原机读出，Multi-depth Fisher 使用 A800 复测。",
        size=10.4,
        color=MUTED,
    )
    save(plt, fig, OUT, "crg-histories")


def main():
    from matplotlib.backends.backend_pdf import PdfPages

    plt = setup()
    rows = read_csv(OUT / "paths.csv")
    tasks = read_csv(OUT / "paths-by-task.csv")
    short = [
        r
        for r in rows
        if r["panel"] == SHORT and r["method"] in ("LoRA", "InfLoRA", "Multi-depth Fisher 8", "Final Fisher")
    ]
    high = [r for r in rows if r["panel"] == LONG and r["budget"] == "256000"]
    require(len(short) == 16 and len(high) == 7 and len(tasks) == 490, "Unexpected coverage")
    with PdfPages(OUT / "paths.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:

        def page(fig, name=None):
            pdf.savefig(fig)
            if name:
                fig.savefig(OUT / f"{name}.png", dpi=140)
            plt.close(fig)

        page(
            figure(
                plt,
                short,
                "混合与顺序训练各自领先的分数   ·   固定预算",
                "TRACE 35.235k，CRG 48k。测试集，种子 11。混合训练统一使用普通 LoRA。每一行的即时读出均取自各任务刚学完时。",
                "各任务等权。正净差表示混合终点更高。连续指标按同一道题的分值区间拆分。区间估计和全部方法见 paths.csv。",
                fixed=True,
            ),
            "paths-fixed",
        )
        page(
            figure(
                plt,
                high,
                "混合与顺序训练各自领先的分数   ·   256k",
                "开发集，种子 101。仅列出有完整即时和终点读出的组。条形左侧为顺序模型领先的分值，右侧为混合模型领先的分值。",
                "各任务等权。净差为 M − P。Multi-depth Fisher 的 M 来自原机，A 和 P 在 A800 复测。静态 InfLoRA 三次读出都来自原机。",
            ),
            "paths-long",
        )
        for r in high:
            sub = [t for t in tasks if all(r[f] == t[f] for f in ("panel", "tag", "method", "budget"))]
            order = TRACE if r["tag"].endswith("trace") else CRG
            require([t["task"] for t in sub] == list(order), "Incomplete tasks")
            note = "三次读出都来自原机。" if r["method"] == "InfLoRA" else "M 来自原机，A 与 P 在 A800 复测。"
            page(
                figure(
                    plt,
                    sub + [r],
                    NAMES[r["tag"]] + "   ·   " + method(r) + "   ·   256k",
                    "按训练顺序排列。每项独立计分。蓝色表示混合领先的部分中顺序模型刚学完时也未取得的分值，红色表示当时取得、后来丢失的分值。",
                    note + "开发集，种子 101。最后一项没有后续训练。横线表示混合侧没有领先的分值。",
                    items=True,
                ),
                "paths-trace" if r["tag"] == "ouro-trace" and r["method"] == "InfLoRA" else None,
            )
        require(pdf.get_pagecount() == 9, "Missing pages")
    prefix_plot(plt)
    history_plot(plt)


if __name__ == "__main__":
    main()

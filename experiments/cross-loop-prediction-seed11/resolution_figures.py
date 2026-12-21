"""Small-amplitude dose, routing and robustness figures for the supplementary report."""

from argparse import ArgumentParser

import numpy as np

from . import figures as p
from . import supplement as s

ARMS = ("paired", "state")
GROUPS = ("inkling-trace", "inkling-crg")


def grid(f):
    lines = f["lines"]
    pts = sorted(set(map(tuple, lines[s.SWITCH].to_numpy())))
    if (
        len(pts) != 4
        or len(lines) != 4 * 6 * 12
        or lines.duplicated([*s.SWITCH, "arm", "alpha"]).any()
        or set(lines.arm) != set(s.RULES)
    ):
        raise ValueError("All four affected switches and their six rules are required.")
    fig = p.sheet(
        "Inkling   /   零附近的旧题响应",
        "在 1/32 之前追加 11 个正幅度。纵轴为全部旧题的末轮 KL，先按题、再按任务等权。图中的点均为实测值。",
        "横轴为幅度的二进制指数。零幅度下 KL 均为 0。虚线标出选幅目标，图中曲线使用全部旧题，选幅只用三折。",
        17,
    )
    gs = fig.add_gridspec(2, 2, left=0.093, right=0.953, top=0.747, bottom=0.145, wspace=0.23, hspace=0.45)
    top = max(23, lines.old_kl.max() * 1100)
    for ix, (g, i) in enumerate(pts):
        ax = fig.add_subplot(gs[ix // 2, ix % 2])
        rows = s.select(lines, group=g, i=i)
        task = p.label(rows.new.iloc[0])
        ax.set_title(f"{s.label(g, i)}   ·   {task}", loc="left", pad=8)
        ax.grid(axis="y", color=p.GRID, lw=0.7)
        ax.axhline(10, ls="--", lw=1, color=p.RED, zorder=1)
        for arm in reversed(p.ARMS):
            part = s.select(rows, arm=arm).sort_values("alpha")
            if tuple(part.alpha) != s.GRID[1:13]:
                raise ValueError("Incomplete logarithmic dose grid.")
            strong = arm in ARMS
            ax.plot(
                np.log2(part.alpha),
                part.old_kl * 1e3,
                linewidth=2.2 if strong else 1.1,
                ms=5 if strong else 3.0,
                marker=p.MARK[arm],
                linestyle=p.LINE[arm],
                color=p.COL[arm],
                alpha=1.0 if strong else 0.64,
                label=p.AGENT[arm],
                markeredgecolor="white",
                markeredgewidth=0.4,
            )
        ax.set_xticks([-32, -28, -24, -20, -16, -12, -8, -5])
        ax.set_xlim(-32.8, -4.2)
        ax.set_ylim(-top * 0.025, top)
        ax.yaxis.set_major_locator(p.MaxNLocator(nbins=5))
        if ix % 2 == 0:
            ax.set_ylabel("旧题 KL  /  10⁻³ nat")
        if ix >= 2:
            ax.set_xlabel("log₂ α", labelpad=3)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        frameon=False,
        ncol=6,
        loc="center",
        bbox_to_anchor=(0.495, 0.816),
        handletextpad=0.48,
        columnspacing=2.2,
        fontsize=10.6,
    )
    return fig


def rate_axis(ax, values, knee):
    """Retain literal zeros and label only whole decades above the linear threshold."""
    values = np.asarray(values)
    if not np.isfinite(values).all() or values.min() < -1e-8 or knee <= 0:
        raise ValueError("A rate requires finite nonnegative values.")
    stop = max(knee * 4, values.max() * 1.6)
    ax.set_xscale("symlog", linthresh=knee, base=10)
    step = max(1, int(np.ceil(np.log10(stop / knee) / 4)))
    ticks = [0, *10.0 ** np.arange(np.log10(knee), np.log10(stop) - 0.04, step)]

    def fmt(x):
        return "0" if x == 0 else f"{x:g}" if x >= 0.001 else r"$10^{" + str(round(np.log10(x))) + "}$"

    ax.set_xticks(ticks, [fmt(x) for x in ticks], fontsize=9)
    ax.set_xlim(-0.12 * knee, stop)
    ax.minorticks_off()
    ax.grid(axis="x", color=p.GRID, lw=0.7)


def routing(f):
    data = f["traffic"]
    keys = sorted(set(map(tuple, data[s.SWITCH].to_numpy())), key=lambda k: (k[1] != 1, k[0], k[1]))
    if (
        len(keys) != 6
        or len(data) != 36
        or set(data.side) != {"old"}
        or data.duplicated([*s.SWITCH, "arm", "alpha"]).any()
    ):
        raise ValueError("Six old-task panels and two routing controls are required.")
    fig = p.sheet(
        "Inkling   /   固定专家集合后的响应",
        "每行使用同一干预幅度。左、中列按旧题有效位置统计。右列固定专家索引并重算权重，观察末轮输出分布的变化。",
        "横轴在零附近为线性，其余为对数。右列的空心点固定专家，实心点自由选专家。每个基准的第一次切换为参照。",
        18,
        8.6,
    )
    gs = fig.add_gridspec(
        3,
        3,
        left=0.15,
        right=0.95,
        top=0.742,
        bottom=0.134,
        hspace=0.38,
        wspace=0.12,
        width_ratios=[1, 1, 1.2],
    )
    titles = ["写入改变的 Q/V 坐标  /  %", "发生变化的专家集合  /  %", "旧题 KL  /  10⁻³ nat"]
    settings = [
        (["fraction_qv"], 100, 1.0e-6),
        (["fraction_expert_sets"], 100, 1.0e-4),
        (["fixed_kl", "kl"], 1000, 1.0e-4),
    ]
    for row, dose in enumerate(s.DOSES):
        for col, (fields, scale, knee) in enumerate(settings):
            ax = fig.add_subplot(gs[row, col])
            if not row:
                ax.set_title(titles[col], pad=9)
            extent = scale * data[fields].values
            if col == 2:
                extent = np.append(extent, 10.0)
            rate_axis(ax, extent, knee)
            ax.set_yticks(np.arange(6), [s.label(*k) if col == 0 else "" for k in keys], fontsize=9.1)
            ax.set_ylim(5.57, -0.58)
            ax.axhline(1.5, color=p.GRID, lw=0.8)
            if col == 0:
                ax.text(
                    -0.31,
                    0.50,
                    r"$2^{" + str(int(np.log2(dose))) + "}$",
                    va="center",
                    ha="right",
                    fontsize=13,
                    color=p.INK,
                    transform=ax.transAxes,
                )
            if col == 2:
                ax.axvline(10, ls="--", color=p.RED, lw=0.96, zorder=1)
            for arm, d in zip(ARMS, (-0.18, 0.18), strict=True):
                tone = p.COL[arm]
                for j, (g, i) in enumerate(keys):
                    r = s.single(data, group=g, i=i, alpha=dose, arm=arm)
                    y = j + d
                    x = r[fields].to_numpy(float) * scale
                    if len(x) == 2:
                        ax.plot(x, [y, y], linewidth=1, color=tone, alpha=0.61)
                    for t, value in enumerate(x):
                        fixed = len(x) == 2 and t == 0
                        ax.plot(
                            value,
                            y,
                            marker=p.MARK[arm],
                            markerfacecolor="white" if fixed else tone,
                            markeredgecolor=tone,
                            markeredgewidth=1.1,
                            ms=4.4 if fixed else 3.3,
                            linestyle="none",
                            clip_on=False,
                        )
    handles = [
        p.Line2D(
            [],
            [],
            marker=p.MARK[arm],
            markerfacecolor=p.COL[arm],
            color=p.COL[arm],
            ls="none",
            ms=6,
            label=p.AGENT[arm],
        )
        for arm in ARMS
    ] + [
        p.Line2D(
            [], [], marker="o", markerfacecolor="white", color=p.MUTED, ls="none", ms=6, label="固定专家"
        ),
        p.Line2D([], [], ls="--", color=p.RED, lw=1, label="KL 目标"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.50, 0.81),
        handletextpad=0.48,
        columnspacing=2.5,
        fontsize=10.6,
    )
    return fig


def effects(f):
    contrasts = f["response_contrasts"]
    metrics = ["old_kl", "new_nll_gain", "new_change_pp", "old_change_pp"]
    titles = [
        "留出旧题 KL   /   10⁻³ nat",
        "新题 NLL 降幅差   /   nat",
        "新题分差   /   百分点",
        "旧题净分差   /   百分点",
    ]
    points = []
    for g in GROUPS:
        for a, b, label in s.SCOPE:
            subset = s.select(contrasts, group=g, regime=a, condition=b, foil="state")
            values = {k: s.single(subset, metric=k) for k in metrics + ["new_half_change_pp"]}
            first = values["new_change_pp"]
            if not first.n or subset.n.nunique() != 1:
                raise ValueError("Missing contrast coverage.")
            points.append((f"{label}    {first.n}/{first.total}", values))
    fig = p.sheet(
        "Inkling   /   选幅规则对新旧任务分差的影响",
        "真实配对减首轮只观察。正幅度口径要求两组四折都选中正幅度。灰色菱形给出把新题拆批后的分差。",
        "第 1 列分别画出两组实际代价。后三列是配对差和 95% 区间，按题重采样 2,000 次。幅度和切换集合在重采样中固定。",
        19,
    )
    grids = fig.add_gridspec(
        1,
        4,
        left=0.209,
        right=0.957,
        top=0.743,
        bottom=0.162,
        wspace=0.20,
        width_ratios=[0.94, 1, 1.16, 1.07],
    )
    for j, (metric, title) in enumerate(zip(metrics, titles, strict=True)):
        ax = fig.add_subplot(grids[0, j])
        ax.set_title(title, pad=13, fontsize=10.9)
        ticks = []
        for k, (label, record) in enumerate(points):
            y = k + (1.52 if k >= 4 else 0)
            ticks.append(y)
            row = record[metric]
            if j == 0:
                ax.plot([1000 * row.treatment, 1000 * row.control], [y - 0.07, y + 0.07], color=p.MUTED, lw=1)
                for tag, value, off in (("paired", row.treatment, -0.07), ("state", row.control, 0.07)):
                    ax.plot(
                        value * 1000,
                        y + off,
                        marker=p.MARK[tag],
                        ms=6.2,
                        markerfacecolor=p.COL[tag],
                        color=p.COL[tag],
                        markeredgecolor="white",
                        markeredgewidth=0.45,
                        ls="none",
                    )
            else:
                mean = row["mean"]
                tone = p.direction(mean)
                ax.plot([row.lo, row.hi], [y, y], lw=1.7, color=tone)
                ax.plot(mean, y, marker="o", color=tone, ms=6)
                if j == 2:
                    ax.plot(record["new_half_change_pp"]["mean"], y + 0.22, marker="D", ms=4.2, color=p.MUTED)
                ax.annotate(
                    p.signed(mean, 3 if j == 1 else 2),
                    (mean, y),
                    xytext=(0, 7),
                    textcoords="offset points",
                    fontsize=9.3,
                    ha="center",
                    va="bottom",
                    color=tone,
                )
        ax.set_yticks(ticks, [x[0] if j == 0 else "" for x in points])
        ax.set_ylim(9.18, -1.24)
        if j == 0:
            ax.axvline(10, color=p.RED, lw=0.96, ls="--")
            ax.set_xlim(
                0, max(11.5, 1.13 * max(1e3 * max(z[metric].treatment, z[metric].control) for _, z in points))
            )
            for y, name in [(-0.94, "TRACE"), (4.58, "CRG")]:
                ax.text(
                    -0.98,
                    y,
                    name,
                    color=p.NAVY,
                    va="center",
                    fontweight=650,
                    transform=ax.get_yaxis_transform(),
                )
        else:
            scales = [z[metric][k] for _, z in points for k in ("lo", "hi")]
            if j == 2:
                scales += [z["new_half_change_pp"]["mean"] for _, z in points]
            ax.set_xlim(p.span(scales, pad=0.22, floor=0.002 if j == 1 else 0.1))
        p.ticks(ax, zero=(j > 0), n=4)
        ax.tick_params(axis="x", labelsize=9)
        ax.axhline(3.91, color=p.GRID, lw=1)
    handles = [
        p.Line2D(
            [],
            [],
            ls="none",
            marker=p.MARK[k],
            markerfacecolor=p.COL[k],
            color=p.COL[k],
            ms=6,
            label=p.AGENT[k],
        )
        for k in ARMS
    ] + [
        p.Line2D([], [], color=p.RED, lw=1, ls="--", label="KL 目标"),
        p.Line2D([], [], color=p.MUTED, ms=5, marker="D", ls="none", label="拆批新题分差"),
    ]
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.505, 0.811), ncol=4, frameon=False, fontsize=10.5
    )
    return fig


def report(dpi=165):
    f = s.read()
    p.style()
    dest = s.REPORT / "resolution"
    meta = {"Title": "LoopLoRA    Inkling 补充诊断", "CreationDate": None, "ModDate": None}
    with p.PdfPages(dest / "supplement.pdf", metadata=meta) as pdf:
        for no, fn in enumerate([grid, routing, effects], 17):
            fig = fn(f)
            fig.savefig(dest / f"{no}-{fn.__name__}.png", dpi=dpi)
            pdf.savefig(fig)
            p.plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--dpi", type=int, default=165)
    report(cli.parse_args().dpi)

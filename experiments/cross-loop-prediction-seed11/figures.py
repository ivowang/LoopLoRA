"""Scientific figures and a multipage PDF, rendered from summary CSVs alone."""

from argparse import ArgumentParser
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parent / "report"
GROUPS = ("ouro-trace", "ouro-crg", "inkling-trace", "inkling-crg")
GROUP = {g: g.split("-")[0].title() + "  ·  " + g.split("-")[1].upper() for g in GROUPS}
ARMS = ("paired", "state", "shuffle", "diff", "current", "all")
FOILS = ARMS[1:]
AGENT = dict(
    paired="真实配对",
    state="首轮只观察",
    shuffle="打乱配对",
    diff="固定差分",
    current="只读当前轮",
    all="全轮写入",
    exact="未压缩配对",
)
SHORT = {
    "base_conversion": "进制转换",
    "binary_alternation": "二进制交替",
    "binary_matrix": "二进制矩阵",
    "caesar_cipher": "凯撒移位",
    "cryptarithm": "字谜算式",
    "isomorphic_strings": "同构字符串",
    "jugs": "水壶量水",
    "rotate_matrix": "旋转矩阵",
    "string_manipulation": "字符串操作",
    "ab": "AB",
}
INK = "#182D40"
MUTED = "#50677A"
GRID = "#DCE4E8"
GREEN = "#007663"
RED = "#B74F34"
NAVY = "#284B78"
BLANK = "#E6E9ED"
COL = dict(
    paired=GREEN,
    state=NAVY,
    shuffle="#84549E",
    diff="#CC7118",
    current="#507E95",
    all="#AD4560",
    exact="#303D47",
)
LINE = dict(paired="-", state="-", shuffle="--", diff="--", current=":", all="-.")
MARK = dict(paired="o", state="s", shuffle="^", diff="D", current="v", all="P")
DIVERGE = LinearSegmentedColormap.from_list(
    "concordance", ["#AA4328", "#EBAA81", "#FBFAF6", "#80C8BC", "#00665F"]
)
MAG = LinearSegmentedColormap.from_list("energy", ["#F5F7FA", "#C2DDE1", "#72ABB5", "#365F89", "#202E55"])


def style():
    path = Path(
        os.environ.get("LOOPLORA_CJK_FONT", "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    )
    if not path.exists():
        raise ValueError("Set LOOPLORA_CJK_FONT to a Chinese .ttf file.")
    font_manager.fontManager.addfont(path)
    name = font_manager.FontProperties(fname=path).get_name()
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", name],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
            "lines.solid_capstyle": "round",
            "mathtext.fontset": "dejavusans",
            "axes.titlepad": 8,
        }
    )


def sheet(title, subtitle, note, number, h=8.0):
    fig = plt.figure(figsize=(13.4, h))
    fig.text(0.048, 0.948, title, ha="left", va="center", fontsize=20, color=INK)
    fig.text(0.048, 0.892, subtitle, ha="left", va="center", fontsize=11.1, color=MUTED)
    fig.text(
        0.953,
        0.947,
        f"LOOPLORA   /   {number:02}",
        ha="right",
        va="center",
        color=GREEN,
        fontweight=650,
        fontsize=9.6,
    )
    for y in (0.853, 0.076):
        fig.add_artist(Line2D([0.048, 0.953], [y, y], transform=fig.transFigure, color=GRID, lw=0.86))
    fig.text(0.048, 0.037, note, fontsize=9.7, color=MUTED, va="center")
    return fig


def read(name, path=REPORT):
    file = path / (name + (".csv.gz" if name == "layer" else ".csv"))
    return pd.read_csv(file, float_precision="round_trip")


def select(df, **options):
    match = np.ones(len(df), dtype=bool)
    for k, v in options.items():
        match &= df[k].to_numpy() == v
    return df.loc[match]


def label(name):
    return SHORT.get(name, name)


def signed(x, digits=1):
    if not np.isfinite(x):
        return "—"
    if abs(x) < 0.5 * 10 ** (-digits):
        return f"{0:.{digits}f}"
    return f"{x:+.{digits}f}".replace("-", "−")


def fmt(x, digits=1):
    return "—" if not np.isfinite(x) else f"{x:.{digits}f}"


def direction(x):
    return GREEN if x > 1e-10 else RED if x < -1e-10 else MUTED


def matrix(df, key, foils=FOILS):
    wide = df.pivot(index="i", columns="arm", values=key).sort_index()
    complete = df.pivot(index="i", columns="arm", values="complete").sort_index()
    wide = wide.where(complete == 1)
    return wide.loc[:, list(foils)].rsub(wide["paired"], axis=0).to_numpy()


def cost_errors(df):
    counted = df[df.alpha.notna()]
    out = dict(available=len(counted), total=len(df))
    for column, tag in (("calibrated", "calibrated"), ("old_kl", "held")):
        x = (counted[column] - 0.01).abs()
        out["median_" + tag + "_abs"] = x.median()
        out["max_" + tag + "_abs"] = x.max()
        out["mean_" + tag] = counted[column].mean()
    return out


def ticks(ax, zero=True, axis="x", n=5):
    ax.grid(axis=axis, linewidth=0.65, color=GRID)
    getattr(ax, axis + "axis").set_major_locator(MaxNLocator(nbins=n, min_n_ticks=3))
    if zero:
        (ax.axvline if axis == "x" else ax.axhline)(0, color="#8EA3B0", lw=1, zorder=1)


def span(x, pad=0.13, floor=0.35):
    x = np.asarray(x, dtype=float)
    keep = x[np.isfinite(x)]
    m = max(floor, np.max(np.abs(keep)) if len(keep) else 0)
    return -m * (1 + pad), m * (1 + pad)


def gridlabels(ax, xlabels, ylabels, yfont=10, xfont=10):
    ax.set_yticks(np.arange(len(ylabels)), ylabels, fontsize=yfont)
    ax.set_xticks(np.arange(len(xlabels)), xlabels, fontsize=xfont)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", pad=5)
    ax.spines["bottom"].set_visible(False)


def tiles(ax, x, scale, cmap, number=None, size=9):
    colors = cmap.copy()
    colors.set_bad(BLANK)
    image = ax.imshow(x, aspect="auto", interpolation="nearest", cmap=colors, norm=scale)
    rows, cols = x.shape
    ax.vlines(np.arange(cols - 1) + 0.5, -0.5, rows - 0.5, lw=1, color="white")
    ax.hlines(np.arange(rows - 1) + 0.5, -0.5, cols - 0.5, lw=1, color="white")
    if number:
        for i, j in np.ndindex(x.shape):
            value = x[i, j]
            r, g, b, _ = colors(scale(value))
            c = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.53 else INK
            ax.text(
                j,
                i,
                number(value),
                ha="center",
                va="center",
                fontsize=size,
                color=c if np.isfinite(value) else "#687785",
            )
    return image


def keylines(fig, arms=ARMS, y=0.812, ncol=6):
    handles = [
        Line2D(
            [0, 1],
            [0, 0],
            lw=2.25 if a == "paired" else 1.55,
            marker=MARK[a],
            ms=5,
            color=COL[a],
            ls=LINE[a],
            label=AGENT[a],
        )
        for a in arms
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        ncol=ncol,
        fontsize=10.3,
        handletextpad=0.55,
        columnspacing=2,
    )


def overview(data):
    energy = (
        select(data["energy"], region="answer", arm="paired").groupby("group")[["eta_old", "eta_new"]].mean()
        * 100
    )
    comp = select(data["contrasts"], scope="pair", target=0.01, foil="state")
    fig = sheet(
        "跨轮预测残差与新任务收益",
        "左图使用全部切换。右侧两图为真实配对减首轮只观察，要求两边四折均可选幅度。原规则包含零幅度，分布见第 7 页。",
        "线段为 2,000 次任务内配对重采样的 95% 区间。得分以百分点计，正值表示真实配对更高。单种子冻结干预。",
        1,
        h=6.65,
    )
    centers = [3, 2, 1, 0]
    panels = [
        fig.add_axes(rect)
        for rect in ([0.201, 0.187, 0.207, 0.551], [0.491, 0.187, 0.207, 0.551], [0.78, 0.187, 0.166, 0.551])
    ]
    for j, ax in enumerate(panels):
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([])
        for y in (0.5, 1.5, 2.5):
            ax.axhline(y, lw=0.65, color=GRID, zorder=0)
        if j == 0:
            ax.set_title("残差能量保留率  (%)", loc="left")
            ax.set_xlim(0, max(100, energy.max().max() + 7))
            ticks(ax, False, n=4)
            ax.set_yticks(centers, [GROUP[g] for g in GROUPS], fontsize=11.5, color=INK)
            ax.tick_params(axis="y", pad=11)
            for y, g in zip(centers, GROUPS, strict=True):
                a, b = energy.loc[g, ["eta_old", "eta_new"]]
                ax.plot([a, b], [y, y], color="#879CA4", lw=2.8, zorder=2)
                for value, offset, style, c in [(a, -0.21, "o", NAVY), (b, 0.21, "D", GREEN)]:
                    ax.plot(
                        value, y, style, ms=6.5, mfc="white" if style == "o" else c, mec=c, mew=1.5, zorder=3
                    )
                    ax.text(value, y + offset, fmt(value), ha="center", va="center", color=c, fontsize=10)
            ax.text(0, -0.145, "○ 旧题", transform=ax.transAxes, color=NAVY, fontsize=10)
            ax.text(0.37, -0.145, "◆ 新题", transform=ax.transAxes, color=GREEN, fontsize=10)
        else:
            m = "new_change_pp" if j == 1 else "old_change_pp"
            frame = select(comp, metric=m).set_index("group")
            ax.set_title("新题得分差  (pp)" if j == 1 else "旧题净得分差  (pp)", loc="left")
            ax.set_xlim(*span(frame[["lo", "hi"]], pad=0.15))
            ticks(ax, n=4)
            for y, g in zip(centers, GROUPS, strict=True):
                r = frame.loc[g]
                if j == 1:
                    ax.text(
                        -0.205,
                        y,
                        f"{r.n}/{r.total}",
                        transform=ax.get_yaxis_transform(),
                        ha="center",
                        va="center",
                        fontsize=10.5,
                    )
                x = r["mean"]
                if not pd.isna(x):
                    c = direction(x)
                    ax.plot([r.lo, r.hi], [y, y], color=c, lw=2, zorder=2)
                    ax.scatter(x, y, s=40, color=c, zorder=4)
                    rel = (x - ax.get_xlim()[0]) / np.ptp(ax.get_xlim())
                    dx = np.clip(rel, 0.115, 0.885)
                    ax.text(
                        dx,
                        y + 0.20,
                        signed(x, 2),
                        ha="center",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        fontsize=10.8,
                        color=c,
                    )
                else:
                    ax.text(0, y, "—", ha="center", va="center")
            if j == 1:
                ax.text(-0.205, 1.047, "覆盖", ha="center", transform=ax.transAxes, color=MUTED, fontsize=10)
            ax.text(
                0.5,
                -0.145,
                "真实配对  −  首轮只观察",
                transform=ax.transAxes,
                ha="center",
                fontsize=9.6,
                color=MUTED,
            )
    return fig


def residuals(data):
    frame = select(data["energy"], region="answer")
    panels = {}
    for g in GROUPS:
        x = select(frame, group=g)
        pair = select(x, arm="paired").sort_values("i")
        shuffle = select(x, arm="shuffle").sort_values("i")
        names = [label(t) for t in pair.new]
        raw = pair[["eta_old", "eta_new"]].to_numpy() * 100
        differences = (
            np.stack(
                [
                    pair.gap.to_numpy(),
                    shuffle.eta_old.to_numpy() - pair.eta_old.to_numpy(),
                    shuffle.eta_new.to_numpy() - pair.eta_new.to_numpy(),
                ],
                1,
            )
            * 100
        )
        panels[g] = names, raw, differences
    maxraw = max(100, max(x[1].max() for x in panels.values()))
    m = max(abs(x[2]).max() for x in panels.values())
    fig = sheet(
        "每次切换保留了多少跨轮信号",
        "前两列是真实配对的残差能量占比。新旧差为新题减旧题。最后两列是配对相对打乱减少的残差。",
        "按投影和相邻轮次等权。蓝色为能量占比 (%)。差值以百分点计，青色为正、橙色为负。每行标明新任务。",
        2,
        h=9.55,
    )
    for j, g in enumerate(GROUPS):
        x0 = 0.158 + (j % 2) * 0.487
        y = 0.502 if j < 2 else 0.122
        names, raw, delta = panels[g]
        for z, (gap, w, items, norm, cmap, labels) in enumerate(
            [
                (0, 0.106, raw, Normalize(0, maxraw), MAG, ["旧题", "新题"]),
                (0.121, 0.184, delta, Normalize(-m, m), DIVERGE, ["新旧差", "旧题减少", "新题减少"]),
            ]
        ):
            ax = fig.add_axes([x0 + gap, y, w, 0.251 if j < 2 else 0.288])
            gridlabels(ax, labels, names if not z else [""] * len(names), 10, 9.8)
            if not z:
                ax.text(
                    0,
                    1.18 if j < 2 else 1.15,
                    GROUP[g],
                    transform=ax.transAxes,
                    fontsize=12.9,
                    fontweight=600,
                    va="bottom",
                )
            tiles(ax, items, norm, cmap, fmt if not z else signed, 9.5)
    return fig


def layers(data):
    df = select(data["layer"], region="answer", arm="paired")
    avg = df.groupby(["group", "projection", "transition", "layer"])[["eta_old", "eta_new", "gap"]].mean()
    scale = Normalize(0, max(100, float(avg[["eta_old", "eta_new"]].max().max()) * 100))
    bound = max(1.0, float(avg.gap.abs().max() * 100))
    diff = Normalize(-bound, bound)
    fig = sheet(
        "残差分布在循环核的哪些位置",
        "横轴是物理层编号。每组先列 Q，再列 V。每行对应一次相邻轮次预测，按任务切换等权平均。",
        "答案预测位置。前两列共用蓝色色标，右侧为新题保留率减旧题保留率。Ouro 有 24 层循环核，Inkling 有 12 层。",
        3,
        h=9.1,
    )
    for r, g in enumerate(GROUPS):
        view = avg.loc[g]
        for j, key in enumerate(("eta_old", "eta_new", "gap")):
            top = [0.775, 0.610, 0.450, 0.305][r]
            h = 0.121 if r < 2 else 0.095
            ax = fig.add_axes([0.171 + j * 0.268, top - h, 0.247, h])
            tab = view[key].unstack()
            headers = [t.upper() + " " + d.replace("-", "→") for t, d in tab.index]
            n = len(tab.columns)
            im = tiles(ax, tab.to_numpy() * 100, diff if j == 2 else scale, DIVERGE if j == 2 else MAG)
            ax.axhline((len(headers) - 1) / 2, color="white", lw=2.5)
            ax.set_yticks(range(len(tab)), headers if j == 0 else [""] * len(headers), fontsize=8)
            ax.set_xticks(
                range(0, n, 2 if n > 12 else 1),
                [str(t) for t in tab.columns[:: 2 if n > 12 else 1]],
                fontsize=8,
            )
            ax.spines["bottom"].set_visible(False)
            if not j:
                a, b = GROUP[g].split("  ·  ")
                fig.text(
                    0.047,
                    top - h / 2,
                    a + "\n" + b,
                    ha="left",
                    va="center",
                    color=INK,
                    fontsize=10.7,
                    linespacing=1.4,
                )
            if r == 0:
                ax.set_title(("旧题残差率  (%)", "新题残差率  (%)", "新旧差  (pp)")[j], fontsize=12)
            if r == 3 and j != 1:
                colorbar = fig.add_axes([0.171 + j * 0.268, 0.128, 0.515 if j == 0 else 0.247, 0.013])
                cb = fig.colorbar(im, cax=colorbar, orientation="horizontal")
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=8.5, pad=3)
                cb.locator = MaxNLocator(nbins=5)
                cb.update_ticks()
    return fig


def curves(data, group=None):
    table = select(data["grid"])
    table = table[table.arm.isin(ARMS)]
    if group:
        rows = select(table, group=group)
        titles = rows[["i", "new"]].drop_duplicates().sort_values("i")
        panels = {
            f"{i} → {i + 1}   {label(t)}": select(rows, i=i)
            for i, t in zip(titles.i, titles.new, strict=True)
        }
        number = 15 + GROUPS.index(group)
        title = GROUP[group] + "  ·  每次切换的干预曲线"
        subtitle = "一条线对应一种写入规则。按幅度从 0 到 2 连线。虚线标出旧题 KL 目标 0.01 nat。"
        cols = 3
    else:
        panels = {
            GROUP[g]: select(table, group=g)
            .groupby(["arm", "alpha"], as_index=False)[["old_kl", "new_nll_gain"]]
            .mean()
            for g in GROUPS
        }
        number = 4
        title = "旧题变化与新题预测的关系"
        subtitle = "每个点在全部切换上使用同一干预幅度。沿增大幅度的顺序连接，虚线为旧题 KL 目标。"
        cols = 2
    rows = (len(panels) + cols - 1) // cols
    fig = sheet(
        title,
        subtitle,
        "横轴为旧题末轮 KL，纵轴为新题 NLL 降幅，单位均为 nat。纵轴正值表示参考答案似然上升。坐标范围按面板标注。",
        number,
        h=9.3,
    )
    keylines(fig)
    grid = fig.add_gridspec(
        rows,
        cols,
        left=0.092,
        right=0.95,
        bottom=0.154,
        top=0.737,
        wspace=0.28,
        hspace=0.57 if group else 0.47,
    )
    for i, (name, frame) in enumerate(panels.items()):
        ax = fig.add_subplot(grid[i // cols, i % cols])
        ax.axvline(0.01, color="#A7A8A7", ls="--", lw=1, zorder=0)
        ax.axhline(0, lw=1, color="#99A7AE", zorder=0)
        ax.grid(axis="y", lw=0.5, color=GRID)
        for a in reversed(ARMS):
            z = select(frame, arm=a).sort_values("alpha")
            ax.plot(
                z.old_kl,
                z.new_nll_gain,
                lw=2.2 if a == "paired" else 1.4,
                marker=MARK[a],
                ms=3.9 if a == "paired" else 2.9,
                ls=LINE[a],
                color=COL[a],
                alpha=1 if a == "paired" else 0.91,
            )
        ax.set_xscale("symlog", linthresh=0.001, linscale=0.6)
        end = max(0.015, float(frame.old_kl.max()) * 1.09)
        vals = [0, 0.001, 0.01, 0.1, 1, 10]
        vals = [v for v in vals if v <= end]
        ax.set_xticks(vals, [str(v) for v in vals], fontsize=8.7)
        ax.minorticks_off()
        ax.set_xlim(-0.00008, end)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="y", labelsize=9, pad=4)
        ax.set_title(name, loc="left", fontsize=11.4)
        if i % cols == 0:
            ax.set_ylabel("新题 NLL 降幅", labelpad=5)
        if i // cols == rows - 1 or (group and i + cols >= len(panels)):
            ax.set_xlabel("旧题 KL  (nat)", labelpad=5)
    return fig


def forest(data):
    base = select(data["contrasts"], scope="pair", target=0.01)
    fig = sheet(
        "真实配对相对五种对照的差值",
        "每行在真实配对与该对照均可达到目标区间的切换上计算。两列得分以百分点计，旧题 KL 以千分之一 nat 计。",
        "点为切换等权均值，细线为 95% 配对重采样区间。正得分差有利于真实配对。正 KL 差表示其对旧题输出的扰动更大。",
        5,
        h=10.0,
    )
    keys = [(g, f) for g in GROUPS for f in FOILS]
    y = 23 - np.arange(len(keys)) - np.repeat(np.arange(4), 5)
    for j, (field, title, x, w) in enumerate(
        [
            ("new_change_pp", "新题得分差  (pp)", 0.336, 0.226),
            ("old_change_pp", "旧题净得分差  (pp)", 0.624, 0.146),
            ("old_kl", "旧题 KL 差  (×10⁻³)", 0.83, 0.12),
        ]
    ):
        block = select(base, metric=field).set_index(["group", "foil"]).reindex(keys)
        factor = 1000 if j == 2 else 1
        norm = span(block[["lo", "hi"]].to_numpy() * factor, 0.09, 0.5)
        ax = fig.add_axes([x, 0.136, w, 0.648])
        ax.set_xlim(*norm)
        ax.set_ylim(-0.85, 24)
        ax.set_yticks([])
        ticks(ax, n=4)
        ax.set_title(title, fontsize=11.4, pad=13)
        ax.tick_params(axis="x", labelsize=8.6, pad=6)
        for t in (18, 12, 6):
            ax.axhline(t, color=GRID, lw=0.85)
        for num, ((g, f), r) in enumerate(block.iterrows()):
            at = y[num]
            if not j:
                if num % 5 == 2:
                    fig.text(
                        0.045,
                        0.136 + 0.648 * (at + 0.85) / 24.85,
                        GROUP[g].replace("  ·  ", "\n"),
                        fontsize=11,
                        ha="left",
                        va="center",
                    )
                ax.text(
                    -0.50,
                    at,
                    AGENT[f],
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10,
                )
                ax.text(
                    -0.25,
                    at,
                    f"{int(r.n)}/{int(r.total)}",
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    va="center",
                    color=MUTED,
                    fontsize=9.4,
                )
            val = r["mean"] * factor
            if not np.isfinite(val):
                ax.text(0, at, "—", ha="center", va="center")
                continue
            c = NAVY if j == 2 else direction(val)
            ax.plot([r.lo * factor, r.hi * factor], [at, at], color=c, lw=1.4)
            ax.plot(val, at, "o", ms=4.4, color=c)
            if j < 2:
                ax.text(
                    1.042,
                    at,
                    signed(val, 2),
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    color=c,
                    fontsize=9.2,
                )
        if not j:
            for offset, t in ((-0.5, "对照"), (-0.253, "覆盖")):
                ax.text(
                    offset,
                    1.034,
                    t,
                    transform=ax.transAxes,
                    ha="right" if offset == -0.5 else "center",
                    color=MUTED,
                )
    return fig


def switches(data):
    df = data["switches"]
    mats = {g: matrix(select(df, group=g), "new_change_pp") for g in GROUPS}
    bound = max(1, np.nanmax(np.abs(np.vstack(list(mats.values())))))
    fig = sheet(
        "哪些任务改变了平均分",
        "每格是真实配对减列中对照的新题生成分数。正值代表真实配对更高。灰格表示至少有一方的四折不完整。",
        "星号表示该切换至少一种规则曾选到零幅度。每格单位为百分点，颜色共用同一线性范围，按任务顺序从上到下。",
        6,
        h=9.6,
    )
    for j, g in enumerate(GROUPS):
        x = 0.150 + 0.488 * (j % 2)
        y = 0.495 if j < 2 else 0.11
        ax = fig.add_axes([x, y, 0.316, 0.25 if j < 2 else 0.28])
        folds = select(data["folds"], group=g)
        has_zero = set(folds.loc[folds.alpha == 0, "i"])
        names = [
            label(r.new) + (" *" if r.i in has_zero else "")
            for r in select(df, group=g, arm="paired").sort_values("i").itertuples()
        ]
        gridlabels(ax, ["首轮只观察", "打乱配对", "固定差分", "只读当前", "全轮写入"], names, 10.3, 9.25)
        tiles(ax, mats[g], Normalize(-bound, bound), DIVERGE, signed, 9.7)
        ax.text(
            0,
            1.17 if j < 2 else 1.147,
            GROUP[g],
            transform=ax.transAxes,
            fontsize=12.6,
            fontweight=600,
            va="bottom",
        )
    return fig


def costs(data):
    df = data["switches"]
    fig = sheet(
        "旧题代价实际匹配到了什么程度",
        "每个实点表示四折均可达的一个切换。线段从旧题标定 KL 连到留出 KL。竖虚线为目标，右侧为完整切换数。",
        "每个任务内按题平均，再对旧任务等权平均。达到目标区间不意味着留出旧题的实际代价相等。",
        7,
        h=8.9,
    )
    maximum = max(0.015, max(df.old_kl.max(), df.calibrated.max())) * 1000
    grid = fig.add_gridspec(2, 2, left=0.135, right=0.917, bottom=0.162, top=0.773, wspace=0.47, hspace=0.5)
    for k, g in enumerate(GROUPS):
        ax = fig.add_subplot(grid[k // 2, k % 2])
        frame = select(df, group=g)
        ax.set_title(GROUP[g], loc="left", fontsize=12.5)
        ax.axvline(10, color=NAVY, lw=1, ls="--")
        ax.set_ylim(-0.7, 5.7)
        ax.set_xlim(-0.65, maximum * 1.03)
        ticks(ax, False, n=5)
        for j, a in enumerate(ARMS):
            allpoints = select(frame, arm=a)
            sub = select(allpoints, complete=1).sort_values("i")
            at = 5 - j
            shifts = np.linspace(-0.28, 0.28, len(sub)) if len(sub) > 1 else [0] * len(sub)
            for offset, (_, r) in zip(shifts, sub.iterrows(), strict=True):
                y = at + offset
                ax.plot([r.calibrated * 1000, r.old_kl * 1000], [y, y], color=COL[a], alpha=0.44, lw=0.9)
                ax.scatter(
                    r.calibrated * 1000, y, s=10, facecolor="white", edgecolor=COL[a], lw=0.65, zorder=2
                )
                ax.scatter(r.old_kl * 1000, y, s=16, facecolor=COL[a], lw=0, zorder=3)
            ax.text(
                1.025,
                at,
                f"{len(sub)}/{len(allpoints)}",
                ha="left",
                va="center",
                fontsize=9.7,
                transform=ax.get_yaxis_transform(),
                color=MUTED,
            )
        ax.set_yticks(range(6), [AGENT[a] for a in reversed(ARMS)], fontsize=10.4)
        ax.tick_params(axis="x", labelsize=9)
        ax.tick_params(axis="y", pad=8)
        ax.set_xlabel("旧题末轮 KL  (×10⁻³ nat)")
    return fig


def anchors(data):
    df = select(data["anchors"], side="old")
    fig = sheet(
        "干预前的旧任务还保留了多少",
        "行表示已学完的阶段，列表示旧任务。对角线是刚学完该任务的分数。固定蓝色色标从 0 到 100。",
        "同一旧检查点的开发题贪心分数。未学任务留白。低锚点限制了旧题可观察到的进一步丢分。",
        8,
        h=10.5,
    )
    for j, g in enumerate(GROUPS):
        side = select(df, group=g)
        order = side.sort_values("i").recent.drop_duplicates().tolist()
        labels = [label(t) for t in order]
        arr = side.pivot(index="i", columns="task", values="score")[order].to_numpy()
        x = 0.158 + 0.483 * (j % 2)
        y = 0.49 if j < 2 else 0.11
        ax = fig.add_axes([x, y, 0.312, 0.245 if j < 2 else 0.27])
        colors = MAG.copy()
        colors.set_bad("white")
        image = ax.imshow(arr, cmap=colors, vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(range(len(labels)), [f"{i + 1}  {t}" for i, t in enumerate(labels)], fontsize=9.6)
        ax.set_xticks(range(len(labels)), np.arange(1, 1 + len(labels)), fontsize=9.5)
        ax.xaxis.tick_top()
        ax.spines.bottom.set_visible(False)
        for i, k in np.ndindex(arr.shape):
            if k > i:
                continue
            ax.text(
                k,
                i,
                fmt(arr[i, k]),
                color="white" if arr[i, k] >= 65 else INK,
                ha="center",
                va="center",
                fontsize=8.9,
            )
        ax.vlines(np.arange(len(labels) - 1) + 0.5, -0.5, len(labels) - 0.5, lw=1, color="white")
        ax.hlines(np.arange(len(labels) - 1) + 0.5, -0.5, len(labels) - 0.5, lw=1, color="white")
        ax.text(0, 1.155, GROUP[g], transform=ax.transAxes, fontsize=12.6, fontweight=600)
        del image
    return fig


def comparison(data):
    frame = select(data["energy"], region="answer")
    arms = ["paired", "exact", "shuffle", "diff", "current"]
    fig = sheet(
        "历史压缩、配对方式与输入方向",
        "空心圆表示旧题，菱形表示新题。左侧使用初始化的低秩方向，右侧使用归档全轮 LoRA 学到的方向。",
        "每点对组内全部切换等权。未压缩版本使用完整历史二阶矩。右侧只替换冻结因子，未按各规则重新训练。",
        9,
        h=9.55,
    )
    limit = max(1.02, frame.groupby(["group", "arm"])[["eta_new", "eta_old"]].mean().max().max() * 1.09) * 100
    for col, prefix in enumerate(("", "arch_")):
        start = 0.261 + col * 0.377
        ax = fig.add_axes([start, 0.153, 0.302, 0.617])
        ax.set_xlim(0, limit)
        ticks(ax, False, n=5)
        ax.set_yticks([])
        ax.set_ylim(-0.85, 23.85)
        ax.set_title("初始化 A" if col == 0 else "归档 A", loc="left")
        for row, g in enumerate(GROUPS):
            y = 23 - row * 6
            if row:
                ax.axhline(y + 1, color=GRID, lw=1)
            if not col:
                fig.text(
                    0.048,
                    0.153 + 0.617 * (y - 2 + 0.85) / 24.7,
                    GROUP[g].replace("  ·  ", "\n"),
                    fontsize=11.3,
                    ha="left",
                    va="center",
                )
            for j, a in enumerate(arms):
                z = select(frame, group=g, arm=prefix + a)
                old, new = z[["eta_old", "eta_new"]].mean() * 100
                at = y - j
                if not col:
                    ax.text(
                        -0.062,
                        at,
                        AGENT[a],
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=10,
                    )
                ax.plot([old, new], [at, at], lw=2, color="#A1B0B8")
                ax.plot(old, at, "o", ms=5.8, mfc="white", mec=NAVY, mew=1.35)
                ax.plot(new, at, "D", ms=4.7, color=GREEN)
                ax.text(
                    1.032,
                    at,
                    signed(new - old),
                    ha="left",
                    va="center",
                    fontsize=9.55,
                    color=INK,
                    transform=ax.get_yaxis_transform(),
                )
        ax.text(1.03, 1.03, "差 (pp)", fontsize=9.5, transform=ax.transAxes, color=MUTED)
        ax.set_xlabel("残差能量保留率  (%)", labelpad=5)
    return fig


def batch_points(data, g):
    q = select(data["paired"], scope="pair", foil="state", group=g)
    order = select(data["switches"], arm="paired", group=g).set_index(["i", "new"]).sort_index().index
    wide = q.pivot(index=["i", "new"], columns="metric", values="diff")
    cols = ["new_change_pp", "new_half_change_pp"]
    if not wide.index.isin(order).all() or not set(cols).issubset(wide.columns):
        raise ValueError("Unexpected switch or missing batch layout.")
    values = wide[cols].reindex(order)
    if any(values.isna().sum(axis=1) == 1):
        raise ValueError("Mismatched batch eligibility.")
    return values


def batch(data):
    arrays = {g: batch_points(data, g) for g in GROUPS}
    fig = sheet(
        "原始分批与拆批时的新题得分差",
        "每一行都是真实配对减首轮只观察。两次使用相同的折和干预幅度，复测将每个新题折拆成两批。分差单位为百分点。",
        "实心圆为原始分批，空心方块为拆批。红线表示分差从正变负或从负变正。每幅图使用独立横轴，未达时保留空行。",
        10,
        h=9.25,
    )
    for j, g in enumerate(GROUPS):
        z = arrays[g]
        ax = fig.add_axes(
            [0.155 + 0.476 * (j % 2), 0.537 if j < 2 else 0.135, 0.238, 0.235 if j < 2 else 0.272]
        )
        lo, hi = span(z.to_numpy(), 0.13, 0.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(z) - 0.48, -0.52)
        ticks(ax, n=4)
        ax.set_yticks(range(len(z)), [label(t[1]) for t in z.index], fontsize=9.55)
        ax.set_title(GROUP[g], fontsize=12.5, pad=13, loc="left")
        a, b = z.new_change_pp, z.new_half_change_pp
        ax.set_title(
            f"平均绝对变化 {(a - b).abs().mean():.2f}", fontsize=9.35, loc="right", pad=13, color=MUTED
        )
        for offset, name in [(1.15, "原始"), (1.35, "拆批")]:
            ax.text(
                offset,
                1.065,
                name,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                color=MUTED,
                fontsize=9.55,
            )
        for k, (a, b) in enumerate(z.to_numpy()):
            flip = (a > 1.0e-10 and b < -1.0e-10) or (a < -1.0e-10 and b > 1.0e-10)
            if np.isfinite(a):
                ax.plot([a, b], [k, k], lw=1.6, color=RED if flip else "#93A9B1", zorder=2)
                ax.plot(b, k, "s", ms=7.0, mec=NAVY, mew=1.2, mfc="white", zorder=3)
                ax.plot(a, k, "o", ms=4.4, mew=0, color=GREEN, zorder=4)
            for x, value in [(1.15, a), (1.35, b)]:
                ax.text(
                    x,
                    k,
                    signed(value, 2),
                    ha="center",
                    va="center",
                    color=RED if flip else INK,
                    fontsize=9.3,
                    transform=ax.get_yaxis_transform(),
                )
    return fig


def gradient(data):
    df = select(data["gradient"], projection="both")
    arms = ("current", "shuffle", "paired", "exact", "diff")
    samples = {}
    for g in GROUPS:
        n = 7 if g.endswith("trace") else 9
        for arm in arms:
            x = select(df, group=g, arm=arm).sort_values("i")
            if (
                list(x.i) != list(range(1, n + 1))
                or not np.isfinite(x[["outside", "slope_ratio"]]).all().all()
            ):
                raise ValueError("Incomplete gradient panel.")
            samples[g, arm] = x
    fig = sheet(
        "跨轮预测改变了多少梯度方向",
        "左图看新分支梯度有多少能量落在当前轮梯度的列空间外。右图按原始 BA 范数对齐，比较训练损失的一阶下降预测。",
        "小点为单次切换，菱形与数字为组内均值。右图首轮只观察为 1。固定初始化、训练题和旧检查点，未更新参数。此项为补充分析。",
        11,
        h=9.5,
    )
    for j, (key, title, x, w) in enumerate(
        (
            ("outside", "当前轮列空间外的梯度能量占比  (%)", 0.259, 0.287),
            ("slope_ratio", "相对首轮只观察的一阶下降预测", 0.661, 0.231),
        )
    ):
        ax = fig.add_axes([x, 0.133, w, 0.648])
        ax.set_ylim(-0.85, 24)
        ax.set_yticks([])
        ticks(ax, zero=False)
        ax.set_xlim((-0.02, 1.025) if j else (-1, max(51, 105 * df.outside.max())))
        ax.set_xticks(np.arange(0, 1.01, 0.2) if j else np.arange(0, 51, 10))
        if j:
            ax.axvline(1, color=MUTED, ls="--", lw=1.0)
        ax.set_title(title, fontsize=11.7, pad=14)
        for boundary in (18, 12, 6):
            ax.axhline(boundary, color=GRID, lw=0.8)
        for k, ((g, a), frame) in enumerate(samples.items()):
            y = 23 - k - k // 5
            if not j:
                if k % 5 == 2:
                    fig.text(
                        0.048,
                        0.133 + 0.648 * (y + 0.85) / 24.85,
                        GROUP[g].replace("  ·  ", "\n"),
                        fontsize=11.6,
                        va="center",
                    )
                ax.text(
                    -0.06,
                    y,
                    AGENT[a],
                    color=COL[a],
                    ha="right",
                    va="center",
                    fontsize=10.5,
                    transform=ax.get_yaxis_transform(),
                )
            x = frame[key].to_numpy() * (1 if j else 100)
            ax.plot([x.min(), x.max()], [y, y], color=COL[a], alpha=0.34, lw=1)
            ax.scatter(
                x, np.linspace(y - 0.16, y + 0.16, len(x)), s=16, c=COL[a], alpha=0.52, linewidths=0, zorder=2
            )
            ax.scatter(x.mean(), y, s=48, c=COL[a], edgecolors="white", linewidths=0.8, marker="D", zorder=3)
            ax.text(
                1.035,
                y,
                fmt(x.mean(), 3 if j else 2),
                ha="left",
                va="center",
                color=COL[a],
                transform=ax.get_yaxis_transform(),
                fontsize=10.3,
            )
    return fig


def selectivity(data):
    base = select(data["energy_summary"], metric="gap")
    rows = []
    for g in GROUPS:
        for pos, label in [("prompt", "提示"), ("answer", "答案")]:
            obs = []
            for key in ("paired", "shuffle", "paired-shuffle"):
                q = select(base, group=g, arm=key, region=pos)
                if len(q) != 1:
                    raise ValueError("Incomplete or duplicated paired comparison.")
                obs.append(q.iloc[0])
            real, random, diff = obs
            if not np.isclose(real["mean"] - random["mean"], diff["mean"], atol=1e-10):
                raise ValueError("Unpaired energy estimates.")
            rows.append((g, label, real, random, diff))
    fig = sheet(
        "提示位置与答案位置的新旧差",
        "残差保留率的新题值减旧题值。右图再扣除打乱配对下的差值。正值表示配对关系让旧题比新题多减少了残差。",
        "单位为百分点。灰线为逐次剔除一个切换后的均值范围，深色线为按开发题配对重采样的 95% 区间。菱形为均值。",
        12,
        h=7.6,
    )
    left = fig.add_axes([0.235, 0.158, 0.313, 0.565])
    right = fig.add_axes([0.665, 0.158, 0.232, 0.565])
    for ax, limits, title in (
        (left, (-3.25, 6.6), "新题减旧题"),
        (right, (-3.8, 1.25), "真实配对减打乱配对"),
    ):
        ax.set_ylim(-0.7, 10.55)
        ax.set_xlim(*limits)
        ax.set_yticks([])
        ticks(ax)
        if ax == left:
            ax.set_xticks([-2, 0, 2, 4, 6])
        else:
            ax.set_xticks([-3, -2, -1, 0, 1])
        ax.set_title(title, pad=11, fontsize=12)
        for bound in (2, 5, 8):
            ax.axhline(bound, color=GRID, lw=0.9)
    for i, (g, label, p, u, d) in enumerate(rows):
        y = 10 - i - i // 2
        if i % 2 == 0:
            fig.text(
                0.048,
                0.158 + 0.565 * (y + 0.2) / 11.25,
                GROUP[g].replace("  ·  ", "\n"),
                va="center",
                fontsize=11.4,
            )
        left.text(
            -0.09, y, label, va="center", ha="right", transform=left.get_yaxis_transform(), fontsize=10.4
        )
        x, z = p["mean"] * 100, u["mean"] * 100
        left.plot([x, z], [y + 0.13, y - 0.13], color="#9BA9B4", lw=1.5)
        left.plot(z, y - 0.13, "s", ms=6, mec=COL["shuffle"], mew=1.6, mfc="white")
        left.plot(x, y + 0.13, "o", ms=6.6, c=GREEN)
        left.text(
            1.043,
            y,
            signed(x, 2),
            transform=left.get_yaxis_transform(),
            color=GREEN,
            va="center",
            fontsize=10.5,
        )
        value = d["mean"] * 100
        color = direction(value)
        right.plot([100 * d.leave_min, 100 * d.leave_max], [y - 0.10, y - 0.10], lw=4.5, c="#C3CFD4")
        right.plot(
            [100 * d.lo, 100 * d.hi], [y + 0.19, y + 0.19], lw=1.4, marker="|", ms=3.7, mew=0.85, c=NAVY
        )
        right.plot(value, y - 0.10, "D", ms=4.6, c=color)
        right.text(
            1.035,
            y,
            signed(value, 2),
            va="center",
            color=color,
            transform=right.get_yaxis_transform(),
            fontsize=10.5,
        )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=GREEN, ls="", label="真实配对，左列给出均值"),
            Line2D([], [], marker="s", mfc="white", mec=COL["shuffle"], mew=1.6, ls="", label="打乱配对"),
            Line2D([], [], lw=5, c="#C3CFD4", label="逐项剔除"),
            Line2D([], [], lw=2, c=NAVY, label="题目重采样"),
        ],
        loc="center",
        bbox_to_anchor=(0.52, 0.811),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    return fig


def cache_rows(df):
    rows = []
    for g in GROUPS:
        for cond in ["original", "positive"]:
            data = select(df, regime="primary", group=g, condition=cond, foil="current")
            fields = ("new_change_pp", "new_nll_gain", "old_change_pp", "new_half_change_pp")
            if (
                any(len(select(data, metric=k)) != 1 for k in fields)
                or data.n.nunique() != 1
                or data.n.iloc[0] < 1
                or ("switches" in data and data.switches.nunique() != 1)
            ):
                raise ValueError("Incomplete current-only comparison.")
            rows.append({k: select(data, metric=k).iloc[0] for k in fields})
    return rows


def cache(data):
    rows = cache_rows(data["response_contrasts"])
    fig = sheet(
        "读取上一轮状态与从当前轮估计的比较",
        "真实配对读上一轮实际状态，只读当前轮用历史线性回归估计上一轮。每组第一行按原规则，第二行要求双方四折幅度都大于 0。",
        "后三列为真实配对减只读当前轮。线段为 95% 配对区间。菱形是拆批复测。两组各自用旧题标定，同一目标下的实际代价见表。",
        13,
        h=8.3,
    )
    keys = ["new_change_pp", "new_change_pp", "new_nll_gain", "old_change_pp"]
    heads = ["新题得分变化  /  pp", "新题分差  /  pp", "新题 NLL 降幅差  /  nat", "旧题净分差  /  pp"]
    ys = [3 * (i // 2) + i % 2 for i in range(8)]
    for i, (metric, title) in enumerate(zip(keys, heads, strict=True)):
        x = [0.265, 0.48, 0.663, 0.842][i]
        w = [0.165, 0.135, 0.127, 0.113][i]
        ax = fig.add_axes([x, 0.149, w, 0.58])
        ax.set_title(title, fontsize=10.8, pad=12)
        ax.set_ylim(10.83, -0.85)
        ax.set_yticks([])
        ticks(ax, n=4)
        ax.tick_params(axis="x", labelsize=9.0)
        vals = [r[metric] for r in rows]
        bounds = [v[name] for v in vals for name in (["treatment", "control"] if not i else ["lo", "hi"])]
        if i == 1:
            bounds += [r["new_half_change_pp"]["mean"] for r in rows]
        if not i:
            lo, hi = min(min(bounds), 0), max(max(bounds), 0.1)
            ax.set_xlim(lo - 0.10 * (hi - lo), hi + 0.10 * (hi - lo))
        else:
            ax.set_xlim(span(bounds, 0.25, 0.01 if i == 2 else 0.1))
        for v in [2, 5, 8]:
            ax.axhline(v, lw=0.85, color=GRID)
        for j, (y, r) in enumerate(zip(ys, vals, strict=True)):
            if i == 0:
                trans = ax.get_yaxis_transform()
                if not j % 2:
                    ax.text(
                        -1.32,
                        y - 0.04,
                        GROUP[r.group].replace("  ·  ", " "),
                        transform=trans,
                        fontsize=10.1,
                        va="center",
                        fontweight=600,
                    )
                ax.text(
                    -0.1,
                    y,
                    ("原规则" if not j % 2 else "仅正幅度") + f"  {r.n}/{r.total}",
                    transform=trans,
                    fontsize=9.6,
                    va="center",
                    ha="right",
                    color=MUTED,
                )
                ax.plot([r.treatment, r.control], [y - 0.14, y + 0.14], lw=0.8, color=MUTED)
                for arm, k, dy in (("paired", "treatment", -0.14), ("current", "control", 0.14)):
                    ax.plot(r[k], y + dy, marker=MARK[arm], color=COL[arm], mec="white", mew=0.6, ms=6.5)
                continue
            v = r["mean"]
            c = direction(v)
            ax.plot([r.lo, r.hi], [y, y], lw=1.5, color=c)
            ax.plot(v, y, "o", ms=5.5, c=c)
            ax.annotate(
                signed(v, 3 if i == 2 else 2),
                (v, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9.0,
                color=c,
            )
            if i == 1:
                ax.plot(rows[j]["new_half_change_pp"]["mean"], y + 0.23, marker="D", color=MUTED, ms=4.5)
    handles = [
        Line2D([], [], ls="none", marker=MARK[k], ms=6.2, color=COL[k], label=AGENT[k])
        for k in ("paired", "current")
    ]
    handles.append(Line2D([], [], ls="none", marker="D", ms=5, color=MUTED, label="拆批后的新题分差"))
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.54, 0.813), ncol=3, frameon=False, fontsize=10.6
    )
    return fig


def format_change(data, arm):
    a, b = [
        select(data, arm=k).set_index(["group", "i", "new", "questions"]).sort_index() for k in [arm, "zero"]
    ]
    if not len(a) or not a.index.is_unique or not a.index.equals(b.index):
        raise ValueError("Require an identical panel for the two scoring rules.")
    raw = a.score - b.score
    if not np.allclose(raw, a.same_stripped_gain_pp + a.other_gain_pp, atol=1.0e-11, rtol=0):
        raise ValueError("The score components do not sum to the actual gain.")
    return np.column_stack(
        [raw, a.stripped_score - b.stripped_score, a.same_stripped_gain_pp, a.other_gain_pp]
    )


def formatting(data):
    frame = data["format"]
    fig = sheet(
        "TRACE   /   得分变化与首尾空白",
        "按新任务比较真实配对和只读当前轮。每个值都是相对未干预检查点的得分变化，单位为百分点。原分为主评分，去空白为复评。",
        "最后两列按去掉首尾空白后答案是否仍相同拆分原分变化，分母均为全任务题数，两列之和等于原分变化。颜色共用同一刻度。",
        14,
        8.2,
    )
    arms = ["paired", "current"]
    groups = ["ouro-trace", "inkling-trace"]
    panels = {(g, a): format_change(select(frame, group=g), a) for a in arms for g in groups}
    bound = max(1, np.abs(np.stack(list(panels.values()))).max())
    for j, (g, a) in enumerate((g, a) for g in groups for a in arms):
        ax = fig.add_axes(
            [0.148 + 0.48 * (j % 2), 0.505 if j < 2 else 0.115, 0.327, 0.232 if j < 2 else 0.265]
        )
        names = select(frame, arm=a, group=g).sort_values("i").new.tolist()
        if len(names) != 7:
            raise ValueError("All seven TRACE transitions must be present.")
        gridlabels(ax, ["原分", "去空白", "相同贡献", "不同贡献"], names, 10.5, 10.0)
        tiles(ax, panels[g, a], Normalize(-bound, bound), DIVERGE, lambda v: signed(v, 2), 10.0)
        ax.text(
            0,
            1.19 if j < 2 else 1.165,
            f"{GROUP[g]}    /    {AGENT[a]}",
            transform=ax.transAxes,
            fontsize=12.3,
            va="bottom",
            fontweight=600,
            color=COL[a],
        )
    return fig


def report(path=REPORT, dpi=165):
    style()
    dest = path / "figures"
    dest.mkdir(exist_ok=True)
    frames = {
        k: read(k, path)
        for k in (
            "energy",
            "layer",
            "contrasts",
            "paired",
            "switches",
            "grid",
            "anchors",
            "folds",
            "gradient",
            "energy_summary",
            "response_contrasts",
        )
    }
    if (
        len(frames["switches"]) != 192
        or len(frames["folds"]) != 768
        or len(frames["energy"]) != 960
        or any(set(x.group) != set(GROUPS) for x in frames.values())
    ):
        raise ValueError("Expected the complete two-backbone, two-benchmark study.")
    frames["format"] = read("format", path)
    quality = []
    for (group, arm), data in frames["folds"].groupby(["group", "arm"]):
        quality.append(
            dict(group=group, arm=arm, nonmonotone=int(data.nonmonotone.sum()), **cost_errors(data))
        )
    pd.DataFrame(quality).to_csv(path / "cost_errors.csv", index=False)
    with PdfPages(
        dest / "mechanism.pdf",
        metadata={"Title": "LoopLoRA · Frozen cross-loop diagnostics", "CreationDate": None, "ModDate": None},
    ) as pdf:
        for i, fn in enumerate(
            (
                overview,
                residuals,
                layers,
                curves,
                forest,
                switches,
                costs,
                anchors,
                comparison,
                batch,
                gradient,
                selectivity,
                cache,
                formatting,
            ),
            1,
        ):
            fig = fn(frames)
            fig.savefig(dest / f"{i:02}-{fn.__name__}.png", dpi=dpi, facecolor="white")
            pdf.savefig(fig)
            plt.close(fig)
        for g in GROUPS:
            fig = curves(frames, g)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dpi", type=int, default=165)
    report(dpi=p.parse_args().dpi)

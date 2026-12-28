"""Paper plots. Input is the checked set of tables, never copied point estimates."""
import argparse
from pathlib import Path

import numpy as np

from experiments.long_training_retention.catalog import read_csv, require
from experiments.long_training_retention.figures import setup, save, NAVY, MUTED, GRID, BLUE, GREEN, RED, GOLD
from . import policy as p
from .report import ORDER, OUT

PRIMARY = ("NNNO", "ONNN", "U75")
NAMES = ["进制转换", "二进制交替", "二进制矩阵", "凯撒移位", "字母算式",
         "同构字符串", "水壶", "矩阵旋转", "字符串操作", "ab"]
PURPLE = "#6550A3"
LIGHT = "#F0F5F7"


def transition_panels(data):
    step = {(s["label"], int(s["k"])): s for s in data["stages"]}
    last = {(s["label"], int(s["i"])): float(s["score"]) for s in data["cells"] if int(s["k"]) == 10}
    blocks = [np.array([[float(step[s, k][key]) for s in PRIMARY] for k in range(2, 11)])
              for key in ("dA", "dR")]
    return blocks + [np.array([[last[s, i]-last[p.CURRENT, i] for s in PRIMARY] for i in range(1, 11)])]


def contributions(row):
    plus = float(row["rescue"]), float(row["extra"])
    minus = float(row["displaced"]), float(row["damaged"])
    require(abs(sum(plus)-sum(minus)-float(row["dR"])) < 1e-7, "Bad contribution labels")
    return plus, minus


def ordered_comparisons(rows):
    chosen = [r for r in rows if r["kind"] == "uniform"]
    require(len(chosen) == 14 and {r["label"] for r in chosen} == set(p.BINARY[1:-1]), "Wrong hard mixes")
    return sorted(chosen, key=lambda r: ORDER.index(r["label"]))


def canvas(plt, title, caption, size=(12.4, 7.4)):
    fig = plt.figure(figsize=size)
    fig.text(.046, .94, title, fontsize=18, fontweight="bold")
    fig.text(.046, .888, caption, fontsize=11, color=MUTED)
    return fig


def label_colors(s):
    if s in (p.OLD, p.CURRENT):
        return NAVY
    if s in p.CONTROLS:
        return GREEN
    return {"NNNO": RED, "ONNN": PURPLE}.get(s, BLUE)


def finish(fig, note):
    fig.text(.046, .035, note, fontsize=10, color=MUTED)
    fig.text(.955, .035, "Ouro-1.4B   /   CRG 256k   /   seed 101", ha="right", fontsize=9.7, color=MUTED)


def place_labels(fig, ax, points):
    """Use data-independent candidate positions and avoid both other words and all points."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pix = fig.dpi / 72
    occupied = []
    for xy in points.values():
        x, y = ax.transData.transform(xy)
        occupied.append(Bbox.from_bounds(x-7*pix, y-7*pix, 14*pix, 14*pix))
    area = ax.get_window_extent()
    for s in (p.CURRENT, p.OLD, *PRIMARY, *(s for s in ORDER if s not in (p.CURRENT,p.OLD,*PRIMARY))):
        x, y = ax.transData.transform(points[s])
        text = ax.text(*points[s], s, fontsize=10.5, fontweight="bold", color=label_colors(s), ha="center",
                       va="center", family="DejaVu Sans Mono", zorder=6)
        w, h = text.get_window_extent(renderer).size + [6*pix, 4*pix]
        choices = []
        for dx in range(-12, 13):
            for dy in range(-6, 7):
                px, py = x + dx*9*pix, y + dy*17*pix
                box = Bbox.from_bounds(px-w/2, py-h/2, w, h)
                if not (area.contains(*box.p0) and area.contains(*box.p1)) or box.count_overlaps(occupied):
                    continue
                cost = np.hypot(max(abs(dx)*9-w/pix/2, 0), max(abs(dy)*17-h/pix/2, 0))
                choices.append((cost+.01*abs(dx), dx, dy, box))
        require(choices, "No free position for a plot label")
        _, dx, dy, box = min(choices, key=lambda t:t[0])
        occupied.append(box)
        target = ax.transData.inverted().transform(box.get_points().mean(axis=0))
        text.set_position(target)
        if np.hypot(dx*9, dy*17) > 21:
            ax.annotate("", xy=points[s], xytext=target, arrowprops=dict(arrowstyle="-", lw=.7, color=MUTED,
                        shrinkA=7 if dy else 18, shrinkB=5), zorder=2)


def tradeoff(plt, out, data):
    fig = canvas(plt, "不同轮次安排下的新任务得分与旧任务保留",
                 "每点为九次任务切换的等权均值。N 取当前权重，O 取上一阶段权重，字母从左到右对应第 1 至 4 轮。")
    ax = fig.add_axes([.103, .173, .85, .595])
    points = {r["label"]: (float(r["A"]), float(r["R"])) for r in data["summary"]}
    line = np.array([points[s] for s in (p.OLD, p.CURRENT)])
    ax.plot(*line.T, "--", color=MUTED, lw=1.25, label="整题随机选两端点的期望")
    ax.axvline(line[1, 0], color=NAVY, lw=.9, ls=":")
    ax.axhline(line[1, 1], color=NAVY, lw=.9, ls=":")
    ax.grid(color=GRID, lw=.65)
    kinds = dict(s="全旧或全新", D="每轮均匀插值", o="逐轮切换")
    shown = set()
    for s in ORDER:
        symbol = "D" if s in p.CONTROLS else ("s" if s in (p.OLD,p.CURRENT) else "o")
        title = None if symbol in shown else kinds[symbol]
        if symbol == "o" and label_colors(s) != BLUE:
            title = None
        x, y = points[s]
        ax.scatter(x, y, color=label_colors(s), s=73 if s in PRIMARY else 54, marker=symbol, label=title, zorder=5)
        if title:
            shown.add(symbol)
    ax.set_xlabel("新任务  A  ·  pass@1 (%)", labelpad=9)
    ax.set_ylabel("旧任务  R  ·  pass@1 (%)", labelpad=10)
    ax.margins(x=.09, y=.14)
    ax.tick_params(length=0, pad=7)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.02), frameon=False, fontsize=10)
    place_labels(fig, ax, points)
    finish(fig, "两条点线标记全新模型 NNNN 的得分，越靠右上表示新旧任务得分越高。")
    save(plt, fig, out, "tradeoff")


def transitions(plt, out, data):
    from matplotlib.colors import LinearSegmentedColormap
    fig = canvas(plt, "切换发生在哪个阶段，又影响了哪些任务",
                 "与四轮都用当前模型的 NNNN 比较。NNNO 只在末轮用旧权重，ONNN 只在首轮用，U75 每轮混入 25% 旧权重。",
                 (14.2, 7.3))
    cmap = LinearSegmentedColormap.from_list("signed", ["#A53318", "#FAFBFC", "#006753"])
    for j, (values, title) in enumerate(zip(transition_panels(data), ("刚学完的任务", "此前各项均分", "终点十项逐项得分"))):
        ax = fig.add_axes([(.132, .44, .758)[j], .156, .204, .565])
        n, _ = values.shape
        ax.imshow(values, cmap=cmap, aspect="auto", vmin=-15, vmax=15)
        ax.set_xticks(range(3), PRIMARY)
        ax.xaxis.tick_top()
        ax.set_yticks(range(n), [f"{k+1}   {NAMES[k]}" for k in range(10-n, 10)])
        ax.tick_params(length=0, pad=6, labelsize=10)
        for r, row in enumerate(values):
            for c, v in enumerate(row):
                color = "white" if abs(v) > 9 else NAVY
                ax.text(c, r, f"{v:+.2f}" if abs(v)>.005 else "0", color=color, va="center", ha="center", fontsize=10)
        for r in range(n-1):
            ax.axhline(r+.5, color="white", lw=1.4)
        for c in (.5, 1.5):
            ax.axvline(c, color="white", lw=1.4)
        ax.set_title(title, pad=38, fontsize=13)
    finish(fig, "单位为百分点。绿为上升，红为下降，颜色在 ±15 点饱和，格内数字保留实际分差。")
    save(plt, fig, out, "transitions")


def depth_deltas(data, metric):
    from .analysis import factors
    values = {r["label"]: float(r[metric]) for r in data["summary"]}
    changes = np.array([[values[n]-values[o] for n,o in factors(d)] for d in range(1,5)])
    require(np.allclose(changes.mean(1), [float(r[metric]) for r in data["depths"]], rtol=0, atol=1e-8),
            "Mismatch with eight-context mean")
    return changes


def marginal(plt, out, data):
    fig = canvas(plt, "每轮从旧权重切换到新权重的影响",
                 "每个点只改一轮。固定另外三轮的权重，逐一比较全部 8 种安排。深色菱形和竖线给出均值及 95% 配对区间。",
                 (12.7, 6.7))
    for j, (key, title) in enumerate((("A","新任务 A"), ("R","旧任务 R"))):
        ax = fig.add_axes([.10 + .474*j,.18,.376,.54])
        values = depth_deltas(data, key)
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.axhline(0, color=MUTED, lw=.9, ls="--")
        span = max(float(np.ptp(values)),.2)
        for i, v in enumerate(values):
            r = data["depths"][i]
            center, lo, hi = [float(r[key+t]) for t in ("","_lo","_hi")]
            ax.scatter(i+np.linspace(-.19,.045,7), v[1:], marker="o", color="#7897AB", s=31,
                       label="其余七种安排" if not i else None)
            ax.scatter(i-.26,v[0], marker="^", color=GOLD, s=65, zorder=4,
                       label="另外三轮全新" if not i else None)
            x = i+.29
            ax.plot([x,x], [lo,hi], color=NAVY, lw=2.2, zorder=4)
            ax.scatter(x, center, marker="D", color=NAVY, s=48, zorder=5,
                       label="八种安排的均值" if not i else None)
            offset = hi+.035*span if center > 0 else lo-.035*span
            ax.text(x, offset, f"{center:+.2f}", fontsize=10, ha="center",
                    va="bottom" if center > 0 else "top")
        ax.set(xlim=(-.5,3.61), xticks=range(4), xticklabels=["第 1 轮","第 2 轮","第 3 轮","第 4 轮"])
        ax.set_title(title, pad=12, fontsize=13)
        ax.set_ylabel("使用新权重后的分差（百分点）", labelpad=10)
        ax.margins(y=.19)
        ax.tick_params(length=0,pad=8)
    handles, titles = ax.get_legend_handles_labels()
    fig.legend(handles, titles, loc="center", bbox_to_anchor=(.5,.825), frameon=False, ncol=3, fontsize=10)
    finish(fig, "每种安排均在同一条训练轨迹上评测九次切换，按任务分层重采样题目。两列使用不同刻度。")
    save(plt, fig, out, "marginal")


def positions(plt, out, data):
    fig = canvas(plt, "相同新权重占比下，硬切换与均匀插值的差距",
                 "每行用指定的四轮安排减去相同占比的均匀插值。横线给出 95% 配对重采样区间，正值表示硬切换得分更高。",
                 (12.4, 7.9))
    rows = ordered_comparisons(data["paired"])
    for j, (key, title) in enumerate((("A", "新任务 A 的分差"), ("R", "旧任务 R 的分差"))):
        ax = fig.add_axes([.21+.416*j, .148, .307, .612])
        lim = max(abs(float(r[key+ending])) for r in rows for ending in ("_lo", "_hi"))
        lim = max(.5, lim) * 1.10
        ax.set(xlim=(-lim,lim), ylim=(len(rows)-.45, -.55))
        ax.set_yticks(range(len(rows)), [f"{r['label']}   −   {r['against']}" if j == 0 else "" for r in rows])
        ax.axhspan(3.5, 9.5, color=LIGHT, zorder=-2)
        ax.axvline(0, color=NAVY, lw=1.1)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.set_title(title, fontsize=13, pad=13)
        ax.tick_params(length=0, pad=8, labelsize=10.5)
        for i, r in enumerate(rows):
            v, lo, hi = [float(r[key+t]) for t in ("", "_lo", "_hi")]
            c = GREEN if v > 0 else RED if v < 0 else MUTED
            ax.plot([lo, hi], [i, i], lw=1.6, color=c)
            ax.scatter(v, i, s=36, color=c, zorder=5)
            ax.text(1.04, i, f"{v:+.2f}", fontsize=10, transform=ax.get_yaxis_transform(), va="center", color=c)
    finish(fig, "分差单位为百分点。两列使用各自刻度。每任务抽取 256 个题号，跨策略与阶段配对，共 10,000 次。")
    save(plt, fig, out, "positions")


def answers(plt, out, data):
    fig = canvas(plt, "救回旧题的同时，还会改错哪些题",
                 "左图把旧任务均分变化拆成四部分，黑色菱形是净值。右图只看上一阶段错、当前阶段对的 1,237 道新题。",
                 (13.1, 8.2))
    ax, new = [fig.add_axes(bounds) for bounds in ([.133,.168,.485,.59], [.72,.168,.2,.59])]
    rows = {r["label"]: r for r in data["summary"]}
    counts = {r["label"]: r for r in data["strata"] if r["scope"] == "new"}
    for side in (ax, new):
        side.set_ylim(len(ORDER)-.5, -.5)
        side.set_yticks(range(len(ORDER)), ORDER if side is ax else [""]*len(ORDER))
        side.tick_params(length=0, pad=6, labelsize=10)
        side.grid(axis="x", color=GRID, lw=.6)
    for i, s in enumerate(ORDER):
        r = rows[s]
        plus, minus = contributions(r)
        for sign, comp, colors, names in (
                (1, plus, (GREEN, "#62C5AB"), ("救回旧题", "两端错，混合对")),
                (-1, minus, (RED, "#F3A383"), ("损失当前新增正确", "破坏两端正确"))):
            for j, v in enumerate(comp):
                ax.barh(i, sign*v, left=sign*sum(comp[:j]), height=.59, color=colors[j],
                        label=names[j] if i == 0 else None)
        ax.scatter(float(r["dR"]), i, marker="D", color=NAVY, s=22, zorder=4)
        ax.text(1.014, i, f'{float(r["dR"]):+.2f}', transform=ax.get_yaxis_transform(), va="center", fontsize=9.3)
        top, lost = (int(counts[s][key]) for key in ("n011", "n010"))
        require(top + lost == 1237, "Different set of new-task gains")
        kept = top/(top+lost)*100
        new.barh(i, kept, height=.59, color=BLUE)
        new.text(104, i, f"{kept:.1f}%", va="center", fontsize=9.3)
    ax.axvline(0, color=NAVY, lw=.9)
    ax.set_xlabel("旧任务均分 R 相对全新的变化（百分点）", labelpad=9)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.50,1.022), frameon=False, fontsize=10)
    new.set(xticks=[0,25,50,75,100], xlim=(0,100))
    new.set_title("新题保留率", pad=17)
    new.set_xlabel("仍答对的比例（%）", labelpad=9)
    finish(fig, "按新权重占比从高到低排列。左图每次切换等权，右图每道题等权。")
    save(plt, fig, out, "answers")


def prefix(plt, out, data):
    fig = canvas(plt, "从原来的错误位置到整题答对",
                 "只看上一任务刚学完时答对、学完下一项后失答的 465 道可比题。三种计数对应同一批题，集合可能交叉。",
                 (12.4, 7.8))
    labels = [s for s in ORDER if s in p.BINARY]
    rows = {r["label"]: r for r in data["prefixes"]}
    ax = fig.add_axes([.14,.16,.535,.617])
    right = fig.add_axes([.765,.16,.16,.617])
    for a in (ax,right):
        a.set_ylim(len(labels)-.5, -.5)
        a.set_yticks(range(len(labels)), labels if a is ax else [""]*len(labels))
        a.grid(axis="x", color=GRID, lw=.55)
        a.tick_params(length=0, pad=6, labelsize=10)
    for i, s in enumerate(labels):
        item = rows[s]
        for j, (key, c, title, symbol) in enumerate((("native", PURPLE, "固定前缀下参考词排第一", "^"),
              ("through", GOLD, "实际生成通过该位置", "s"), ("correct", GREEN, "整题答对", "o"))):
            v = int(item[key])
            ax.scatter(v, i+.29*(j-1), s=29, color=c, marker=symbol, label=title if i==0 else None)
        lost = int(item["through"]) - int(item["through_correct"])
        right.barh(i, lost, height=.55, color=RED)
        right.text(1.04, i, str(lost), va="center", transform=right.get_yaxis_transform(), fontsize=10)
    ax.set(xlim=(-7,472), xticks=[0,100,200,300,400,465])
    right.set_xlim(left=0)
    ax.set_xlabel("满足条件的题数", labelpad=8)
    right.set_xlabel("题数", labelpad=8)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5,1.025), frameon=False, fontsize=10)
    right.set_title("通过原位置后仍答错", fontsize=12, pad=15)
    finish(fig, "本子集已知全新模型答错，不包含原本答对却被改错的题。")
    save(plt, fig, out, "prefix")


def coverage_arrays(rows):
    lookup = {(int(r["previous"]), int(r["i"])):r for r in rows}
    require(len(lookup) == len(rows) == 20 and set(lookup) == {(p,i) for p in (1,0) for i in range(10)},
            "Incomplete set of historical losses")
    data = np.array([[[int(lookup[prev,i][k]) for k in ("losses","either","neither")]
                      for i in range(10)] for prev in (1,0)])
    require((data >= 0).all() and np.array_equal(data[:,:,0], data[:,:,1:].sum(2)) and
            np.array_equal(data[:,0], data[:,1:].sum(1)), "Inconsistent historical losses")
    return data


def coverage(plt, out, data):
    groups = coverage_arrays(data["support"])
    fig = canvas(plt, "终点失答的旧题中，哪些仍能由相邻权重混合答对",
        "只看各任务刚学完时答对、第 10 阶段全新模型答错的题。按第 9 阶段是否仍答对分组，计数对题目去重。",
        (13.4, 7.3))
    for j, heading in enumerate(("第 9 阶段仍答对", "第 9 阶段已答错")):
        ax = fig.add_axes([.133+.445*j,.167,.304,.525])
        total, covered, missing = groups[j,0]
        title = f"{heading}      {covered} / {total}  ({covered/total:.1%})"
        ax.set_title(title, fontsize=13, pad=18)
        ax.set_yticks(range(9), [f"{i+1}   {name}" for i,name in enumerate(NAMES[:9])] if j==0 else [""]*9)
        ax.set(xlim=(0,255), xticks=[0,50,100,150,200,250], ylim=(8.6,-.6))
        ax.grid(axis="x", color=GRID, lw=.75)
        ax.tick_params(length=0, pad=7, labelsize=10.5)
        for i, (count, hit, miss) in enumerate(groups[j,1:]):
            ax.barh(i, hit, color=GREEN, height=.55, label="至少一种混合能答对" if not i else None)
            ax.barh(i, miss, left=hit, color="#B6C6D4", height=.55, label="17 种混合都答错" if not i else None)
            ax.text(1.04, i, f"{hit} / {count}" if count else "—",
                    transform=ax.get_yaxis_transform(), fontsize=10.5, va="center")
        ax.set_xlabel("题数", labelpad=8)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5,.813), ncol=2,
               frameon=False, fontsize=11)
    finish(fig, "数字为至少一种混合能答对的题数 / 该组失答数。仅统计 14 种硬切换与 3 种均匀插值的并集。")
    save(plt, fig, out, "coverage")


def run(report=OUT):
    plt = setup()
    keys = ("summary", "stages", "cells", "paired", "strata", "prefixes", "depths", "support")
    data = {name: read_csv(report / (name+".csv")) for name in keys}
    for plot in (tradeoff, transitions, marginal, positions, answers, prefix, coverage):
        plot(plt, report/"figures", data)
        print(plot.__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=OUT)
    run(**vars(parser.parse_args()))

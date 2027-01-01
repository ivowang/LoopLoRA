"""Tables and figures for the option-order audit using only the published counts."""

import numpy as np

from .formatting import ROOT, one, pick, pct, signed, table, write_csv
from .publish import bounds
from .publish_checks import append
from .figures import TEAL, ORANGE, GRAY, BLUE, canvas, legend, finish
from .mmlu_origins import ORIGINS, VERSIONS, summarize, verify, check_primary

NAMES = {
    "start": "共同起点",
    "seq-sft-192": "串行 SFT",
    "mixed-sft-192": "混合 SFT",
    "seq-rl-192": "串行 GRPO",
    "mixed-rl-192": "混合 GRPO",
}
VIEWS = {
    "all": "全部题",
    "ten": "十选一",
    "screened": "筛选后",
    "grouped": "同内容分组",
}
OBJ = {"sft": "SFT", "rl": "GRPO"}


def position_curves(rows):
    if len(rows) != 10 or len({r["n"] for r in rows}) != 1:
        raise ValueError("Ten equally frequent correct letters expected")
    ordered = [one(rows, letter=x) for x in "ABCDEFGHIJ"]
    n = int(ordered[0]["n"])
    a, b, c = (
        np.asarray([int(x[k]) for x in ordered]) for k in ("hit", "select", "wrong")
    )
    if (
        n <= 0
        or not np.all(b == a + c)
        or b.sum() != 10 * n
        or (a < 0).any()
        or (a > n).any()
        or (c < 0).any()
        or (c > 9 * n).any()
    ):
        raise ValueError("Unbalanced answer counts")
    return 100 * a / n, 100 * c / (9 * n)


def contrasts_line(label, rows):
    a, b, c = [one(rows, metric=k) for k in ("original", "accuracy", "gap_change")]
    if (
        len({x["n"] for x in (a, b, c)}) != 1
        or any(
            abs(float(x["first"]) - float(x["second"]) - float(x["diff"])) > 1e-7
            for x in (a, b, c)
        )
        or any(
            abs(float(b[k]) - float(a[k]) - float(c[k])) > 1e-7
            for k in ("first", "second", "diff")
        )
    ):
        raise ValueError("Invalid contrast")
    return (
        f"| {label} | {int(a['n']):,} | {signed(a['diff'])} {bounds(a)} | "
        f"{pct(b['first'])} | {pct(b['second'])} | {signed(b['diff'])} {bounds(b)} | "
        f"{signed(c['diff'])} {bounds(c)} |"
    )


def validate():
    rows, effects, pos, raw, split, timing = [
        table("mmlu-" + s)
        for s in ("summary", "effects", "positions", "original", "split", "timing")
    ]
    if list(map(len, (rows, effects, pos, raw, split, timing))) != [
        20,
        56,
        50,
        15,
        36,
        20,
    ]:
        raise ValueError("Missing observations")
    for p in NAMES:
        a, b = position_curves(pick(pos, point=p))
        x = one(rows, point=p, subset="ten")
        u = one(raw, point=p, version="unshifted")
        if (
            abs(a.mean() - float(x["accuracy"])) > 1e-7
            or abs(b[0] - float(x["wrong_A"])) > 1e-7
            or abs(
                float(one(rows, point=p, subset="all")["original"])
                - 100 * int(u["correct"]) / int(u["n"])
            )
            > 1e-7
        ):
            raise ValueError("Raw, positional and summarized accuracy disagree")
        t = pick(timing, point=p)
        if (
            {int(r["shard"]) for r in t} != set(range(4))
            or sum(int(r["answers"]) for r in t) != 113990
            or sum(int(r["n"]) for r in t) != 12032
            or len({r["qkv"] for r in t}) != 1
        ):
            raise ValueError("Device or weight mismatch")
        for version, src in (("primary", "evaluations"), ("fixed", "fixed-decode")):
            expected = one(table(src), mode="external", point=p, suite="mmlu_pro")
            obs = one(raw, point=p, version=version)
            if any(
                int(expected[k]) != int(obs[j])
                for k, j in (("n", "n"), ("success", "correct"))
            ):
                raise ValueError("Different reference")
    for k in VIEWS:
        for obj in OBJ:
            pair = pick(effects, subset=k, objective=obj)
            contrasts_line(k, pair)
            for x in pair:
                if x["metric"] == "gap_change":
                    continue
                for q, y in (("seq", "first"), ("mixed", "second")):
                    ref = one(rows, subset=k, point=f"{q}-{obj}-192")
                    if abs(float(x[y]) - float(ref[x["metric"]])) > 1e-7:
                        raise ValueError("Different group estimate")
    for obj in OBJ:
        for version in ("primary", "fixed", "unshifted"):
            for partition in (
                ("only_seq", "only_mixed", "both", "neither"),
                ("gold_A", "gold_nonA"),
            ):
                records = [
                    one(split, stratum=g, objective=obj, version=version)
                    for g in partition
                ]
                for group in ("seq", "mixed"):
                    y = one(raw, version=version, point=f"{group}-{obj}-192")
                    for k, j in ((group, "correct"), ("n", "n")):
                        if sum(int(v[k]) for v in records) != int(y[j]):
                            raise ValueError("Different counts")
                if any(
                    int(x["net"]) != int(x["seq"]) - int(x["mixed"])
                    or int(x["net"]) != int(x["win"]) - int(x["loss"])
                    for x in records
                ):
                    raise ValueError("Incorrect count decomposition")
    return rows, effects, pos, raw, split, timing


def collect_origins(patterns, rows, raw, sources, n=12032):
    out = []
    seen = set()
    for row in patterns:
        key = tuple(sorted((k, v) for k, v in row.items() if k != "questions"))
        if key in seen or row["version"] not in VERSIONS or row["objective"] not in OBJ:
            raise ValueError("Extra warm-start pattern")
        seen.add(key)
    for version in VERSIONS:
        cyclic = version == "cyclic"
        refs = {}
        for p in NAMES:
            if cyclic:
                ref = one(rows, subset="all", point=p)
                refs[p] = float(ref["accuracy"])
            else:
                ref = one(raw, version=version, point=p)
                refs[p] = 100 * int(ref["correct"]) / n
            if int(ref["n"]) != n:
                raise ValueError("Mismatched question count")
        start_share = None
        for obj in OBJ:
            selected = pick(patterns, version=version, objective=obj)
            data = summarize(selected, n, cyclic)
            verify(
                data, refs["start"], refs[f"seq-{obj}-192"], refs[f"mixed-{obj}-192"]
            )
            share = [x["share"] for x in data.values()]
            if start_share is not None and share != start_share:
                raise ValueError("Expected one common start")
            start_share = share
            if version == "primary":
                check_primary(data, one(sources, objective=obj, suite="mmlu_pro"))
            for h, summary in data.items():
                out.append(dict(version=version, objective=obj, start=h, **summary))
    return out


def origin_table(origins):
    out = [
        "",
        "### 从共同起点到两个终点",
        "",
        "![首评、固定设置、轮换进程原序和循环均值的总分差与起点拆分](figures/mmlu-origins.png)",
        "",
        "上图每列第一行是总差，后三行按起点作答拆分。线段为各自的配对 95% 区间。首评计数如下。最后一列只加总一个终点答对、另一个终点错选 A 的题，符号为串行减混合。两端均答对或均答错时对净差贡献为零。",
        "",
        "| 目标 | 类别 | 题数 | 串行答对 | 混合答对 | 仅串行答对 | 仅混合答对 | 净差 | 其中一方错选 A 的净差 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pick(origins, version="primary"):
        n, left, right, s, m, a = [
            round(r[k] * r["n"] / 100)
            for k in ("share", "first", "second", "seq_only", "mix_only", "wrong_a")
        ]
        out.append(
            f"| {OBJ[r['objective']]} | {ORIGINS[r['start']]} | {n:,} | {left:,} | {right:,} | {s:,} | {m:,} | {s - m:+d} | {a:+d} |"
        )
    out.extend(
        [
            "",
            "下表在同一进程内比较原序和循环均值。每道题先在本题所有循环移位中取平均，包含原序。占比是该起点类别在全体题中的平均权重。其余各列是该类对全体分差的贡献，单位为百分点。区间按题配对，包含该类贡献为零的题。各目标内三行相加可还原总分差，四舍五入可能影响末位。",
            "",
            "| 目标 | 类别 | 原序贡献 | 轮换占比 (%) | 轮换仅串行对 | 轮换仅混合对 | 轮换贡献和 95% 区间 | 其中一方错选 A 的贡献 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for r in pick(origins, version="cyclic"):
        obj, h = r["objective"], r["start"]
        ref = one(origins, version="unshifted", objective=obj, start=h)
        out.append(
            f"| {OBJ[obj]} | {ORIGINS[h]} | {signed(ref['diff'])} | {pct(r['share'])} | "
            f"{pct(r['seq_only'])} | {pct(r['mix_only'])} | {signed(r['diff'])} {bounds(r)} | {signed(r['wrong_a'])} |"
        )
    out.extend(
        [
            "",
            "起点错选 A 且只有混合答对时，若串行仍选 A，最后一列扣除相应权重。反方向同理。其他起点类别也可在终点出现错选 A。该列的子集按回答分组，正负贡献可以互相抵消。",
            "",
            "[四个版本的分差来源](tables/mmlu-origins.csv) · [各类的匿名频数](tables/mmlu-start-patterns.csv)",
        ]
    )
    return out


def origin_intervals(parts, total):
    rows = [total, *[one(parts, start=h) for h in ORIGINS]]
    low, x, high = np.asarray(
        [[float(r[k]) for r in rows] for k in ("low", "diff", "high")]
    )
    if not (abs(x[0] - x[1:].sum()) < 1e-7 and (low <= x).all() and (x <= high).all()):
        raise ValueError("Inconsistent warm-start decomposition")
    return low, x, high


def origin_plot(origins, effects):
    from matplotlib.lines import Line2D

    styles = {
        "primary": ("Primary decode", BLUE, "o"),
        "fixed": ("Fixed reductions", GRAY, "s"),
        "unshifted": ("Rotation run, original order", ORANGE, "^"),
        "cyclic": ("All cyclic shifts", TEAL, "D"),
    }
    totals = {
        "primary": pick(table("paired-effects"), suite="mmlu_pro"),
        "fixed": pick(table("fixed-effects"), suite="mmlu_pro"),
        "unshifted": pick(effects, subset="all", metric="original"),
        "cyclic": pick(effects, subset="all", metric="accuracy"),
    }
    fig, axes = canvas(
        1,
        2,
        12.8,
        7.1,
        "Where does the MMLU-Pro gap come from?",
        "Sequential minus mixed accuracy (pp)   /   Contributions to the total over 12,032 questions   /   Paired 95% intervals",
    )
    fig.subplots_adjust(left=0.209, right=0.962, top=0.763, bottom=0.114, wspace=0.108)
    y = np.arange(4)
    labels = [
        "Total gap",
        "Initially correct",
        "Initially wrong, chose A",
        "Initially wrong, other",
    ]
    limits = [0]
    for j, (obj, title) in enumerate(OBJ.items()):
        ax = axes[0, j]
        ax.grid(False, axis="y")
        ax.grid(axis="x", color="#e9eef4")
        ax.axhspan(-0.46, 0.49, color="#eff5fb", zorder=-2)
        ax.axvline(0, color=GRAY, lw=1.1)
        for k in (0.5, 1.5, 2.5):
            ax.axhline(k, color="#d6e0ea", lw=0.85)
        for i, (version, (_, color, marker)) in enumerate(styles.items()):
            low, d, high = origin_intervals(
                pick(origins, version=version, objective=obj),
                one(totals[version], objective=obj),
            )
            limits.extend([low.min(), high.max()])
            ax.errorbar(
                d,
                y + (i - 1.5) * 0.174,
                xerr=[d - low, high - d],
                color=color,
                marker=marker,
                markeredgecolor="white",
                markeredgewidth=0.65,
                ms=7,
                ls="",
                elinewidth=1.9,
                zorder=4,
            )
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.set_ylim(3.5, -0.46)
        ax.set_yticks(y, labels if j == 0 else [""] * 4)
        ax.set_xlabel("Contribution (pp)")
    for ax in axes.flat:
        ax.set_xlim(np.floor(min(limits) - 0.15), np.ceil(max(limits) + 0.15))
    legend(
        fig, [Line2D([], [], marker=m, color=c, label=t) for t, c, m in styles.values()]
    )
    finish(fig, "mmlu-origins")


def plot(position):
    from matplotlib.lines import Line2D

    fig, axes = canvas(
        2,
        2,
        12.6,
        8.4,
        "Where does the model place its answer?",
        "9,981 ten-option questions   /   Each option appears under each letter once   /   Native depth 4",
    )
    fig.subplots_adjust(
        left=0.085, right=0.966, bottom=0.075, top=0.772, hspace=0.38, wspace=0.18
    )
    labels = list("ABCDEFGHIJ")
    for j, (obj, title) in enumerate(OBJ.items()):
        for k, point in enumerate(
            ("start", "seq-" + obj + "-192", "mixed-" + obj + "-192")
        ):
            a, b = position_curves(pick(position, point=point))
            for i, series in enumerate((a, b)):
                ax = axes[i, j]
                ax.set_title(
                    title
                    + (
                        "   /   Correct when the key is this letter"
                        if i == 0
                        else "   /   Chosen when the key is elsewhere"
                    ),
                    loc="left",
                    fontsize=10.6,
                    pad=9,
                )
                ax.set_ylim(0, 100 if i == 0 else 55)
                ax.set_xlim(-0.28, 9.28)
                ax.set_ylabel("Rate (%)" if j == 0 else "")
                if series.max() > ax.get_ylim()[1]:
                    ax.set_ylim(0, 100)
                ax.plot(
                    labels,
                    series,
                    color=(GRAY, TEAL, ORANGE)[k],
                    marker=("D", "o", "s")[k],
                    ms=5,
                    lw=1.8,
                    ls=("--", "-", "-")[k],
                )
    legend(
        fig,
        [
            Line2D([], [], color=c, label=t, marker=m, lw=1.8, ls=style)
            for c, t, m, style in [
                (GRAY, "Warm start", "D", "--"),
                (TEAL, "Sequential", "o", "-"),
                (ORANGE, "Mixed", "s", "-"),
            ]
        ],
    )
    finish(fig, "mmlu-positions")


def run():
    rows, effects, pos, raw, split, timing = validate()
    origins = collect_origins(
        table("mmlu-start-patterns"), rows, raw, table("gap-sources")
    )
    write_csv(ROOT / "tables/mmlu-origins.csv", origins)
    origin_plot(origins, effects)
    plot(pos)
    out = [
        "### 字母及位置",
        "",
        "![十选一题按金标位置的正确率和误选率](figures/mmlu-positions.png)",
        "",
        "只看 9,981 道十选一题。每题的正确选项在每个位置各出现一次。上排分母为该字母正确的 9,981 个版本。下排分母为该字母错误的 89,829 个版本，分子为仍然选择该字母的次数。",
        "",
        "### 同一批题的顺序分差",
        "",
        "分差按串行减混合计算，单位为百分点。原序指轮换进程中不移动选项的那一次。全顺序指包含原序的全部循环移位。变化量为全顺序均分差减同进程原序差，区间为保留同一题全部结果的配对 95% 区间。末组以去重组为抽样和平均单位。",
        "",
        "| 目标与题集 | 计数 | 原序差与区间 | 全顺序串行 | 全顺序混合 | 全顺序差与区间 | 变化量与区间 |",
        "| --- | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for obj, title in OBJ.items():
        for v, name in VIEWS.items():
            out.append(
                contrasts_line(
                    title + " · " + name, pick(effects, subset=v, objective=obj)
                )
            )
    out.extend(
        [
            "",
            "### 全部题的平均值",
            "",
            "表内数值为百分数，分母为 12,032 题。误选 A 先在每道题内取金标非 A 的各版本中选 A 的比例。始终同项表示把字母映回原始选项后，每种顺序都选择同一索引，所选项可能有误。",
            "",
            "| 权重 | 原序 | 全顺序 | 选 A | 误选 A | 始终同项 | 始终答对 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p, name in NAMES.items():
        x = one(rows, subset="all", point=p)
        out.append(
            f"| {name} | "
            + " | ".join(
                pct(x[k])
                for k in (
                    "original",
                    "accuracy",
                    "choose_A",
                    "wrong_A",
                    "invariant",
                    "always_correct",
                )
            )
            + " |"
        )
    out.extend(
        [
            "",
            "### 比较同一原序的三次解码",
            "",
            "各列均为题数。改选和判分改变均以轮换引擎的未移动版本为参照。若两个版本选择了不同的错误选项，计一次改选，判分不变。",
            "",
            "| 权重 | 首评答对 | 固定设置答对 | 本次原序答对 | 首评改选 | 首评判分改变 | 固定设置改选 | 固定设置判分改变 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p, name in NAMES.items():
        a, b, c = [
            one(raw, point=p, version=v) for v in ("primary", "fixed", "unshifted")
        ]
        out.append(
            f"| {name} | {a['correct']} | {b['correct']} | {c['correct']} | {a['changed']} | {a['binary_changed']} | {b['changed']} | {b['binary_changed']} |"
        )
    out.extend(
        [
            "",
            "### 原序中哪一组选了 A",
            "",
            "以下按首评预测分组，给出互不重叠的四类。只比较两个终点各自答对的题数。",
            "",
            "| 目标 | 哪组选择 A | 题数 | 仅串行答对 | 仅混合答对 | 净差 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for obj, title in OBJ.items():
        for k, name in (
            ("only_seq", "仅串行"),
            ("only_mixed", "仅混合"),
            ("both", "两组均选"),
            ("neither", "两组均未选"),
        ):
            r = one(split, version="primary", objective=obj, stratum=k)
            out.append(
                f"| {title} | {name} | {int(r['n']):,} | {r['win']} | {r['loss']} | {int(r['net']):+d} |"
            )
    out.extend(origin_table(origins))
    total = sum(float(r["seconds"]) for r in timing)
    tokens = sum(int(r["input_tokens"]) for r in timing)
    out.extend(
        [
            "",
            f"五个状态的总提示长度为 {tokens:,} token，生成 569,950 个选项 token。各卡逐批生成时间之和为 {total:,.1f} 秒，不含引擎初始化、适配器切换、输入构建及汇总。",
            "",
            "[分组均分](tables/mmlu-summary.csv) · [逐题配对差](tables/mmlu-effects.csv) · [十选一按字母](tables/mmlu-positions.csv) · [原序对照](tables/mmlu-original.csv) · [按金标和选择拆分](tables/mmlu-split.csv) · [计时与摘要](tables/mmlu-timing.csv)",
        ]
    )
    append("mmlu-check", out)


if __name__ == "__main__":
    run()

"""Reconstruct post hoc instruction checks from anonymous counts and paired contrasts."""

import numpy as np

from .formatting import table, one, pick, signed
from .publish import bounds, save
from .figures import canvas, legend, finish, TEAL, GRAY, BLUE

ARMS = ("start", "seq-sft-192", "mixed-sft-192", "seq-rl-192", "mixed-rl-192")
SUITES = {"if": "指令开发题", "ifeval": "IFEval", "ifbench": "IFBench"}
VERSIONS = {"primary": "首评", "fixed": "固定"}
OBJECTIVES = {"sft": "SFT", "rl": "GRPO"}
FEATURES = {
    "all": "全部",
    "one": "单约束",
    "multi": "多约束",
    "multi_same": "多项 · 组合已见",
    "multi_recombined": "多项 · 组合未见，单项已见",
    "multi_some": "多项 · 部分单项已见",
    "multi_none": "多项 · 各项未见",
    "pair_seen": "复算 · 双项不同 ID，组合已见",
    "pair_new": "复算 · 双项不同 ID，仅单项已见",
    "pair_embedded": "其中，仅在更长组合中共现",
    "pair_separate": "其中，未在训练中共现",
}


def partition(whole, parts):
    for k in (
        "n",
        "success",
        "partial",
        "none_pass",
        "nontruncated_pass",
        "truncated",
        "constraints",
        "constraints_passed",
        "loose",
        "two",
        "at_least_three",
        "repeated_id",
    ):
        if whole.get(k) not in ("", None) and sum(int(x[k]) for x in parts) != int(whole[k]):
            raise ValueError("Rule count partition failed")


def effect_cell(a, b, metric, delta):
    n = int(delta["n"])
    u, v = int(a[metric]), int(b[metric])
    w, lost, t = [int(delta[k]) for k in ("win", "loss", "tie")]
    if (
        n <= 0
        or n != int(a["n"])
        or n != int(b["n"])
        or w - lost != u - v
        or w + lost + t != n
        or not 0 <= u <= n
        or not 0 <= v <= n
        or any(
            abs(float(delta[k]) - 100 * x / n) > 1e-7
            for k, x in (("first", u), ("second", v), ("diff", u - v))
        )
    ):
        raise ValueError("Question counts and paired contrast disagree")
    return f"{signed(delta['diff'])} {bounds(delta)}"


def validate(counts, effects, coverage):
    n_e = 0
    for name in SUITES:
        cov = one(coverage, suite=name, reference="union")
        for version, source in (("primary", "evaluations"), ("fixed", "fixed-decode")):
            catalog = table(source)
            panel = pick(counts, suite=name, version=version)
            groups = {r["group"] for r in panel}
            for point in ARMS:
                cells = pick(panel, point=point)
                if len(groups) != len(cells):
                    raise ValueError("Incomplete partition by checkpoint")
                full = one(cells, group="all")
                ref = one(
                    catalog,
                    point=point,
                    depth=4,
                    suite=name,
                    mode="dev" if name == "if" else "external",
                )
                if (
                    int(full["n"]) != int(cov["n"])
                    or full["success"] != ref["success"]
                    or int(full["success"]) - int(full["nontruncated_pass"])
                    != int(ref["truncated_passes"])
                ):
                    raise ValueError("Wrong reference panel")
                partition(full, [one(cells, group=g) for g in ("one", "multi")])
                for g in ("one", "multi"):
                    partition(
                        one(cells, group=g), [r for r in cells if r["group"].startswith(g + "_")]
                    )
                for parent, children in (("multi_recombined",("proper_subset","never_together")),
                                          ("pair_new",("pair_embedded","pair_separate"))):
                    if parent in groups:
                        partition(one(cells,group=parent), [x for x in cells if x["group"] in children])
                if sum(int(x["n"]) for x in cells if x["group"].endswith("_same")) != int(
                    cov["same"]
                ):
                    raise ValueError("Rule set overlap inconsistent")
                for x in cells:
                    if int(x["n"]) != sum(int(x[g]) for g in ("partial", "none_pass", "success")):
                        raise ValueError("Invalid outcome counts")
                    if x["group"].startswith("pair_") and (x["n"] != x["two"] or int(x["repeated_id"])):
                        raise ValueError("Pair subset should have exactly two distinct IDs")
                if name == "ifeval":
                    for group, counts_expected in (
                        ("multi_same", (50, 50, 0, 0)),
                        ("multi_recombined", (163, 111, 52, 17)),
                        ("pair_seen", (50, 50, 0, 0)),
                        ("pair_new", (104, 104, 0, 0)),
                        ("pair_embedded", (79, 79, 0, 0)),
                        ("pair_separate", (25, 25, 0, 0)),
                    ):
                        x = one(cells, group=group)
                        if tuple(int(x[k]) for k in ("n","two","at_least_three","repeated_id"))!=counts_expected:
                            raise ValueError("Different IFEval subset")
            for g in groups:
                for obj in OBJECTIVES:
                    a, b = [one(panel, group=g, point=f"{q}-{obj}-192") for q in ("seq", "mixed")]
                    for m in ("success", "nontruncated_pass", "loose"):
                        if m == "loose" and name == "if":
                            continue
                        r = one(
                            effects, suite=name, group=g, version=version, objective=obj, metric=m
                        )
                        effect_cell(a, b, m, r)
                        n_e += 1
    if n_e != len(effects):
        raise ValueError("Unexpected contrasts")


def rule_plot(effects):
    from matplotlib.lines import Line2D

    labels = [
        ("if", "one", "Dev   /   1"),
        ("if", "multi", "Dev   /   2+"),
        ("ifeval", "one", "IFEval   /   1"),
        ("ifeval", "multi", "IFEval   /   2+"),
        ("ifeval", "multi_same", "  Same combination"),
        ("ifeval", "multi_recombined", "  New combination"),
        ("ifeval", "multi_some", "  Some new rules"),
        ("ifbench", "one", "IFBench   /   1"),
        ("ifbench", "multi", "IFBench   /   2"),
    ]
    fig, axes = canvas(
        1,
        2,
        12.7,
        7.1,
        "Where do instruction scores diverge?",
        "Sequential minus mixed accuracy (pp)   /   Questions grouped by number of constraints and prior exposure to rule IDs",
    )
    fig.subplots_adjust(left=0.244, right=0.954, top=0.769, bottom=0.101, wspace=0.13)
    Y = np.arange(len(labels))
    shown = {(suite, group) for suite, group, _ in labels}
    vmax = max(
        abs(float(x["diff"]))
        for x in effects
        if x["metric"] in ("success", "nontruncated_pass") and (x["suite"], x["group"]) in shown
    )
    lim = max(10, 5 * np.ceil((vmax + 1) / 5))
    for j, (obj, title) in enumerate(OBJECTIVES.items()):
        ax = axes[0, j]
        ax.grid(False, axis="y")
        ax.grid(axis="x", color="#e9eef4")
        ax.axvline(0, color=GRAY, lw=1)
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.axhspan(3.6, 6.4, color="#f0f5fa", zorder=-2)
        ax.axhline(1.5, color="#cbd5df", lw=1)
        ax.axhline(6.5, color="#cbd5df", lw=1)
        ticks = []
        for i, (name, g, label) in enumerate(labels):
            subset = pick(effects, suite=name, group=g, objective=obj)
            ticks.append(
                label + "   (" + one(subset, version="primary", metric="success")["n"] + ")"
            )
            for shift, v, color in ((-0.16, "primary", BLUE), (0.16, "fixed", TEAL)):
                first = one(subset, version=v, metric="success")
                capped = one(subset, version=v, metric="nontruncated_pass")
                raw, adjusted = float(first["diff"]), float(capped["diff"])
                ax.plot([raw, adjusted], [i + shift] * 2, color=color, alpha=0.68, lw=1.6)
                ax.scatter([raw], [i + shift], s=45, color=color, zorder=4)
                ax.scatter(
                    [adjusted],
                    [i + shift],
                    s=68,
                    marker="s",
                    facecolor="none",
                    edgecolor=color,
                    lw=1.4,
                    zorder=5,
                )
        ax.set_yticks(Y, ticks if not j else [""] * len(ticks))
        ax.set_ylim(len(labels) - 0.43, -0.58)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("Order gap (pp)")
    legend(
        fig,
        [
            Line2D([], [], color=BLUE, label="Primary decode"),
            Line2D([], [], color=TEAL, label="Fixed reductions"),
            Line2D([], [], color=GRAY, marker="o", ls="", label="Strict pass"),
            Line2D(
                [],
                [],
                color=GRAY,
                marker="s",
                markerfacecolor="none",
                ls="",
                label="Truncated counted as failure",
            ),
        ],
    )
    finish(fig, "rule-combinations")


def run():
    counts, effects, coverage = [table("rules-" + k) for k in ("counts", "effects", "coverage")]
    validate(counts, effects, coverage)
    rule_plot(effects)
    lines = [
        "# 指令遵循的约束数量与组合",
        "",
        "[结果总览](results.md) · [整套外部评测](external.md) · [评分规则](../if-verification.md) · [同权重数值复核](fixed-decode.md)",
        "",
        "## 分组方式",
        "",
        "这是读取终点结果后的分组统计。模型、问题与回答保持不变。固定四轮生成，使用共同起点、四个正式终点。首评与固定归约复核分别计算。开发集采用 Dolci 的题目规则，IFEval、IFBench 各自采用相应核验器的严格题目通过率。",
        "",
        "参考集合包括 384 道热身指令题和 768 道正式指令题。按发布方的约束标识符比较，保留同一标识符的重复次数，忽略书写顺序、参数值和提示文本。若完整的标识符多重集与某道训练题的全部约束相同，记为组合已见。若各标识符均出现过，完整组合却未出现，记为组合未见。它仍可能是某道训练题约束的真子集，比较时保留重复次数。不同核验器可能用不同名称表示相似规则，同名也不保证参数或实现一致。",
        "",
        "| 评测 | 题数 | 约束种类 | 训练中已见种类 | 所有单项已见的题数 | 组合已见的题数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, label in SUITES.items():
        x = one(coverage, reference="union", suite=k)
        lines.append(
            f"| {label} | {x['n']} | {x['rules']} | {x['common_rules']} | {x['all_known']} | {x['same']} |"
        )
    lines.extend(
        [
            "",
            "![单项与多项的顺序分差、截断复算及解码敏感性](figures/rule-combinations.png)",
            "",
            "蓝色和绿色分别为首评和固定归约复核。实心点按生成文本判分，空心方块将因长度上限停止的回答统一记为失败。两者重合表示分差不变。阴影中的三行为 IFEval 多约束题的互斥子组。图中 1、2、2+ 分别表示一项、两项、至少两项约束。",
            "",
            "## 各组通过数和配对区间",
            "",
            "每行给出题数、答对题数和串行减混合的百分点差。95% 区间按题配对重采样 10,000 次，未按规则组合聚类，未校正多重比较。零宽区间表示当前样本的重采样分差不变。套件、约束数和组合熟悉程度之间存在相关性，子组差异不能单独识别某个因素的因果作用。",
            "",
            "IFEval 的 50 道已见组合题全部是双约束。163 道单项已见、组合未见的题中，111 道有两项，52 道有三项，17 道含重复标识符。补充复算仅保留恰有两个不同标识符且各自已见的题目，分别为 50 和 104 道。104 道题中 79 道的两项在约束更多的训练题中一起出现过，25 道未曾共现。复算行与上面的分组重叠。即使限制规则数，具体规则和题目难度也可能不同。",
        ]
    )
    for suite, name in SUITES.items():
        lines.extend(
            [
                "",
                "### " + name,
                "",
                "| 评测 | 题型 | 题数 | 起点 | 串行 SFT | 混合 SFT | SFT 差与区间 | 串行 GRPO | 混合 GRPO | GRPO 差与区间 |",
                "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
            ]
        )
        for group, label in FEATURES.items():
            for v, version in VERSIONS.items():
                scope = dict(suite=suite, group=group, version=v)
                part = pick(counts, **scope)
                if not part:
                    continue
                items = [one(part, point=p) for p in ARMS]
                start, *others = items
                cells = [version, label, start["n"], start["success"]]
                for j, obj in enumerate(OBJECTIVES):
                    a, b = others[j * 2 : j * 2 + 2]
                    delta = one(effects, **scope, objective=obj, metric="success")
                    cells.extend([a["success"], b["success"], effect_cell(a, b, "success", delta)])
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## IFBench 的两项约束",
            "",
            "本节只看恰有两项约束的 44 道题，另 256 道为单项。前三个计数按严格模式拆分，宽松题目列按原判分器的宽松模式计算。分项是所有 88 个约束中通过的个数。",
            "",
            "| 评测 | 权重 | 均不通过 | 仅通过一项 | 两项都通过 | 通过分项数 | 宽松题目通过数 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for v, version in VERSIONS.items():
        for p, name in zip(
            ARMS, ("起点", "SFT 串行", "SFT 混合", "GRPO 串行", "GRPO 混合"), strict=True
        ):
            x = one(counts, version=v, group="multi", suite="ifbench", point=p)
            if int(x["n"]) != 44 or int(x["constraints"]) != 88:
                raise ValueError("IFBench changed")
            lines.append(
                f"| {version} | {name} | {x['none_pass']} | {x['partial']} | {x['success']} | {x['constraints_passed']} | {x['loose']} |"
            )
    lines.extend(
        [
            "",
            "[标识符重合度](tables/rules-coverage.csv) · [分组通过、部分通过及截断数](tables/rules-counts.csv) · [严格、截断记零和宽松分差](tables/rules-effects.csv)",
        ]
    )
    save("rules", "\n".join(lines) + "\n")


if __name__ == "__main__":
    run()

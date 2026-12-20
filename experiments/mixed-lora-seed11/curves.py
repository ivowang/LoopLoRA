"""Compare the full test grid by optimizer update and the final scores by task."""

from io import StringIO
from itertools import accumulate
from math import ceil, isclose
from statistics import mean

from .protocol import HERE, MODELS, BENCHMARKS, archive, read
from .report import REPORT, percent, published

STYLES = {
    "lora": ("Sequential LoRA", "#465564", "x", (0, (5, 3))),
    "final-fisher": ("Final Fisher r8", "#78499D", "s", (0, (4, 2, 1, 2))),
    "ours-rank8": ("Multi-depth Fisher r8", "#1565A7", "o", (0, (2, 2))),
    "ours-rank32": ("Multi-depth Fisher r32", "#007A62", "^", "-"),
    "mixed": ("Mixed LoRA", "#C1480B", "D", "-"),
}


def comparison(model, bench, mixed):
    source, lora = archive(model, bench)
    n = len(source["order"])
    frozen = source.get("frozen_scores") or source["frozen_reference"]["scores"]
    anchor = mean(x["score"] for x in frozen.values())
    cuts = mixed["meta"]["budget_cuts"]
    if mixed["meta"]["order"] != source["order"]:
        raise ValueError("Different tasks or ordering for the budget comparison.")
    runs = {"lora": lora, "mixed": mixed}
    for arm in ("final-fisher", "ours-rank8", "ours-rank32"):
        if "methods" in source:
            runs[arm] = (source["methods"] | source["ablations"])[arm]
        elif model == "inkling" and arm == "final-fisher":
            runs[arm] = read(HERE.parent / "inkling-fisher-ablation-seed11/report" / bench / f"{arm}.json")["run"]
        else:
            page = HERE.parent / "trace-native-ce-seed11/report" / f"{model}-{bench}" / f"{arm}.json"
            runs[arm] = read(page)["run"]
    curves = {}
    for arm, run in runs.items():
        if arm != "mixed" and list(accumulate(run["training"][str(i)]["updates"] for i in range(1, n+1))) != cuts:
            raise ValueError("The sequential and mixed budgets are not aligned.")
        values = [anchor]
        for i in range(1, n + 1):
            row = run["matrix"][str(i)]
            if row.keys() != frozen.keys() or any(row[t][k] != frozen[t][k]
                                                   for t in row for k in ("ids_sha256", "count")):
                raise ValueError("Every checkpoint must cover the same complete test split.")
            values.append(mean(x["score"] for x in row.values()))
        if not isclose(values[-1], run["metrics"]["average"], abs_tol=1e-12, rel_tol=0.):
            raise ValueError("Inconsistent last checkpoint.")
        curves[arm] = [100 * score for score in values]
    final = {}
    for task in source["order"]:
        final[task] = {arm: run["matrix"][str(n)][task]["score"] for arm, run in runs.items()}
        final[task]["count"] = frozen[task]["count"]
    return [0, *cuts], curves, final


def macro_scores(final):
    macro = {key: mean(row[key] for row in final.values()) for key in STYLES}
    macro["count"] = sum(row["count"] for row in final.values())
    return macro


def differences(row, bench):
    return [percent(row["mixed"] - row[key], bench, True) for key in ("lora", "final-fisher", "ours-rank8", "ours-rank32")]


def delta_table(panels):
    lines = ["| 底座与基准 | 混合 − 顺序 LoRA | 混合 − Final Fisher 秩 8 | 混合 − Multi-depth Fisher 秩 8 | 混合 − Multi-depth Fisher 秩 32 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        for bench in BENCHMARKS:
            row = macro_scores(panels[model, bench][2])
            lines.append(f"| {model.title()} {bench.upper()} | " + " | ".join(differences(row, bench)) + " |")
    return "\n".join(lines)


def task_table(final, bench):
    lines = ["| 测试任务 | 条数 | 混合 | 顺序 | Final Fisher | MDF 8 | MDF 32 | 混合 − 顺序 | 混合 − Final Fisher | 混合 − MDF 8 | 混合 − MDF 32 |",
             "| --- | " + " | ".join(["---:"] * 10) + " |"]
    for name, row in [*final.items(), ("宏平均", macro_scores(final))]:
        scores = [percent(row[key], bench) for key in ("mixed", "lora", "final-fisher", "ours-rank8", "ours-rank32")]
        deltas = differences(row, bench)
        lines.append("| " + " | ".join([name, f"{row['count']:,}", *scores, *deltas]) + " |")
    return "\n".join(lines)


def task_report(panels):
    lines = ["# 最后一步的逐任务对照", "",
             "混合和顺序分别指离线混合训练与逐任务训练的普通 LoRA。两者全程各使用一组秩 8 因子。"
             "Final Fisher 每任务秩为 8，MDF 8 和 MDF 32 分别表示每任务秩 8 和 32 的 Multi-depth Fisher。五种配置的主监督样本、累计优化步数和测试样本对齐。", "",
             "各列采用百分制，最后四列为混合训练减对应方法的分差，单位为百分点。宏平均对所有任务等权，"
             "分差在舍入前计算。点击标题查看各个混合训练检查点的完整矩阵。", "",
             delta_table(panels), "",
             "[训练配方](../README.md) · [按优化步数对齐的曲线](performance-by-step.svg) · "
             "[持续学习矩阵](../../../docs/README.md#主结果与阶段矩阵)", ""]
    for model in MODELS:
        for bench in BENCHMARKS:
            steps, _, final = panels[model, bench]
            lines.extend([f"## [{model.title()} {bench.upper()}]({model}-{bench}.md) · 第 {steps[-1]:,} 步",
                          "", task_table(final, bench), ""])
    return "\n".join(lines)


def label_positions(values, top):
    """Separate close endpoint labels while preserving their vertical ordering."""
    gap = .085 * top
    order = sorted(values, key=values.get)
    current = {k: values[k] for k in order}
    for k, prev in zip(order[1:], order):
        current[k] = max(current[k], current[prev] + gap)
    current[order[-1]] = min(top * .97, current[order[-1]])
    for k, nxt in zip(order[-2::-1], order[:0:-1]):
        current[k] = min(current[k], current[nxt] - gap)
    return current


def draw(panels, path, *, preview=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans", "svg.hashsalt": "mixed-loRA-11",
                         "svg.fonttype": "none", "axes.spines.right": False, "axes.spines.top": False,
                         "axes.spines.left": False, "axes.edgecolor": "#9DA8B4", "xtick.color": "#425368",
                         "ytick.color": "#425368", "text.color": "#1C3047", "axes.labelcolor": "#1C3047"})
    fig, grid = plt.subplots(2, 2, figsize=(13.6, 8.2))
    fig.subplots_adjust(left=.067, right=.91, top=.862, bottom=.103, wspace=.34, hspace=.25)
    for r, bench in enumerate(BENCHMARKS):
        peak = max(max(v) for model in MODELS for v in panels[model, bench][1].values())
        top = min(100, 10 * ceil((peak + 4) / 10))
        for c, model in enumerate(MODELS):
            ax = grid[r, c]
            steps, curves, _ = panels[model, bench]
            if r == 0:
                title = "Ouro-1.4B  ·  D = 4" if c == 0 else "Inkling 2 Mini Base  ·  D = 3"
                ax.set_title(title, pad=12, weight="bold", fontsize=12)
            if not c:
                ax.set_ylabel("TRACE OP (%)" if not r else "CRG pass@1 (%)", labelpad=9, weight="medium")
            ax.set_ylim(0, top)
            ax.set_xlim(-steps[-1] * .013, steps[-1] * 1.012)
            ax.set_yticks(range(0, top + 1, 10))
            ax.set_xticks([0, 500, 1000, 1500, 2220] if not r else range(0, 3001, 600))
            ax.grid(axis="y", color="#DFE5EC", linewidth=.75)
            ax.tick_params(length=0, pad=6, labelsize=9.5)
            ax.set_axisbelow(True)
            ends = {k: v[-1] for k, v in curves.items()}
            positions = label_positions(ends, top)
            for key, (name, color, marker, style) in STYLES.items():
                if key not in curves:
                    continue
                ax.plot(steps, curves[key], label=name, color=color, linestyle=style,
                        linewidth=2.2 if key == "mixed" else 1.65, marker=marker, markersize=5,
                        markerfacecolor="white" if key == "ours-rank8" else color, markeredgewidth=1.1)
                ax.plot([steps[-1]*1.016, steps[-1]*1.065], [ends[key], positions[key]],
                        clip_on=False, color=color, linewidth=.85)
                ax.text(steps[-1]*1.079, positions[key], percent(ends[key] / 100, bench), color=color,
                        fontsize=9.5, va="center", weight="bold" if key == "mixed" else "normal")
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), frameon=False, loc="upper center", bbox_to_anchor=(.5, .99),
               handlelength=2.5, columnspacing=1.5)
    fig.supxlabel("Cumulative optimizer updates", y=.022, fontsize=11)
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Title": "Full-test performance by optimizer update"})
    path.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n", encoding="utf-8")
    if preview:
        fig.savefig(preview, dpi=110)
    plt.close(fig)


def collect():
    panels = {}
    for model in MODELS:
        for bench in BENCHMARKS:
            published(model, bench)
            panels[model, bench] = comparison(model, bench, read(REPORT / f"{model}-{bench}.json"))
    return panels


if __name__ == "__main__":
    panels = collect()
    draw(panels, REPORT / "performance-by-step.svg")
    (REPORT / "comparison.md").write_text(task_report(panels))

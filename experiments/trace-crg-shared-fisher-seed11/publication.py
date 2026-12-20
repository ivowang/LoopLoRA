"""Render the archived Ouro scores with current baseline names.

The training manifests pin report.py byte for byte. Reuse its numerical
formatting and checks, keeping writing conventions out of the signed inputs.
"""

from argparse import ArgumentParser
from pathlib import Path

from looplora.deferred import _read_json
from looplora.run import write_json
from . import report


OUTPUT = Path(__file__).resolve().parent / "report"
MAIN = report.LABELS | {"ours-rank8": "Multi-depth Fisher (rank 8)",
                        "ours-rank32": "Multi-depth Fisher (rank 32)"}
READOUTS = report.ABLATIONS | {"ours-rank8": "Multi-depth Fisher (rank 8, Fisher 2/3/4)",
                               "final-fisher": "Final Fisher"}
INDEX = "[末轮监督基线总表](../../trace-native-ce-seed11/report/comparison.md)"


def render(summary):
    pages = {}
    for ablation, labels in ((False, MAIN), (True, READOUTS)):
        old = report.ABLATIONS if ablation else report.LABELS
        title = "共享 LoRA 的 Fisher 标定对照" if ablation else "Ouro 共享 LoRA 实验归档"
        intro = ("最终 Δ 为各配置减秩 8 的 Multi-depth Fisher。标定秒数为整条轨迹之和。"
                 if ablation else "原归档合列六种顺序基线与两档 Multi-depth Fisher。"
                 "[Final Fisher](crg-ablations.md#final-fisher) 也列入当前 CRG 主表。")
        body = report.render_summary(summary, ablation=ablation).split("\n\n", 2)[2]
        for arm, legacy in old.items():
            body = body.replace(f"| {legacy} |", f"| {labels[arm]} |")
        key = "ablation-summary.md" if ablation else "main-summary.md"
        pages[key] = f"# {title}\n\n{intro} 本批 TRACE 使用早期辅助监督。CRG 使用末轮监督。{INDEX}\n\n{body}"

        for name, benchmark in summary["benchmarks"].items():
            experiment = benchmark | {"methods": benchmark["ablations"]} if ablation else benchmark
            title, body = report.MAIN.render_matrices(name, experiment, labels=labels).split("\n\n", 1)
            note = ("本批 TRACE 含第 2 轮辅助监督，仅用于历史对照。" if name == "trace" else
                    "CRG 使用原生末轮监督。")
            suffix = "ablations" if ablation else "matrices"
            pages[f"{name}-{suffix}.md"] = f"{title}\n\n{note}{INDEX}\n\n{body}"
    return pages


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, help="Re-audit the original experimental artifacts.")
    source.add_argument("--check", action="store_true", help="Check the published pages without writing.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    path = args.output / "summary.json"
    summary = report.summarize(args.root.resolve(strict=True)) if args.root else _read_json(path)
    pages = render(summary)
    if args.root:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(path, summary)
    for name, text in pages.items():
        page = args.output / name
        if args.check:
            if page.read_text(encoding="utf-8") != text:
                raise ValueError(f"Stale published page: {page}")
        else:
            page.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

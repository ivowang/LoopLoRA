"""Build a self-contained matrix explorer with the audited Markdown tables."""

import argparse
import base64
import csv
import html
import json
from pathlib import Path
import re
from urllib.parse import urljoin

from markdown_it import MarkdownIt

from ..audit import require
from ..common import atomic, read, sha
from .results import REPORT, figure_manifest
from .trace_data import DEPTHS, EXT


def image(path):
    return "data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode("ascii")


def records(name, url):
    folder = REPORT/name
    for file, expected in read(folder/"tables-sha256.json").items():
        require(sha(folder/file) == expected, f"Changed {file}")
    raw = read(folder/"summary.json")
    primary = raw["primary"]
    fields = ["score_pct", "nll"]
    if name == "trace":
        fields.extend(("trimmed_pct", "whitespace5_pct"))
    cells = {}
    with (folder/"matrix.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = "/".join(row[k] for k in ("seed", "depth", "stage", "task_index"))
            require(key not in cells, "Duplicate matrix entry")
            cells[key] = [float(row[f]) for f in fields]
    require(len(cells) == raw["counts"]["cells"], "Missing matrix entry")
    page = (folder/"summary.md").read_text(encoding="utf-8")
    rendered = MarkdownIt("commonmark", {"html": False}).enable("table").render(page)
    rendered = re.sub(r'href="([^"]+)"', lambda m: 'href="'+html.escape(
        urljoin(url+f"report/{name}/", m[1]))+'"', rendered)
    rendered = rendered.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    details = f'<details><summary>{name.upper()} 的完整统计与敏感性分析</summary>{rendered}</details>'
    estimates = [primary["depths"][str(d)]["metrics"]["forgetting"] for d in DEPTHS]
    endpoint = primary["contrasts"]["4-1"]
    delta = endpoint["metrics"]["forgetting"]
    columns = "".join(f'<td>{v["mean"]:.2f}<small>± {v["sd"]:.2f}</small></td>' for v in estimates)
    summary = (f'<tr><th>{name.upper()}</th>{columns}<td><strong>{delta["mean"]:+.2f}</strong>'
               f'<small>± {delta["sd"]:.2f}</small></td><td>{endpoint["direction"]["positive"]}/3</td>'
               f'<td>{primary["increasing"]}/3</td></tr>')
    immediate = endpoint["metrics"]["old_immediate"]["mean"]
    final = endpoint["metrics"]["old_final"]["mean"]
    direction = endpoint["direction"]
    if direction["positive"] and direction["negative"]:
        finding = "四轮与单轮的遗忘差随种子改变方向。"
    elif direction["positive"] == len(primary["seeds"]):
        finding = "三个种子上，四轮均比单轮遗忘更多。"
    else:
        finding = f'四轮比单轮遗忘更多的种子有 {direction["positive"]} 个。'
    reduced = [item["mean"] for item in endpoint["leave_one_out"].values()]
    note = (f'<p><strong>{name.upper()}</strong>　{finding}前 {len(primary["order"])-1} 项任务的四轮减单轮得分差，'
            f'刚学完时为 {immediate:+.2f} 点，最终为 {final:+.2f} 点。'
            f'仅在汇总时逐一去掉一项旧任务，平均遗忘差在 {min(reduced):+.2f} 与 {max(reduced):+.2f} 点之间。</p>')
    return dict(order=primary["order"], seeds=primary["seeds"], cells=cells), summary, note, details


def build(suites, figures, ref):
    require(bool(re.fullmatch("[0-9a-f]{40}", ref)), "Use a complete commit ID")
    renderer = (EXT/"explorer.html").read_text(encoding="utf-8")
    url = f"https://github.com/ivowang/LoopLoRA/blob/{ref}/experiments/ouro_crg_full_sft/extension/"
    require(read(figures/"figures-sha256.json") == figure_manifest(suites, figures),
            "Figures do not match the selected benchmarks, order or summary files. Regenerate them first.")
    data, rows, notes, details = {}, [], [], []
    for suite in suites:
        values, summary, note, body = records(suite, url)
        data[suite] = values
        rows.append(summary)
        notes.append(note)
        details.append(body)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    scales = {"crg": "CRG 采用十项严格判题的平均 pass@1",
              "trace": "TRACE 的 OP 为八项异质任务指标在 0–100 标度上的宏平均"}
    substitutions = dict(SUMMARY="".join(rows), NOTES="".join(notes), SIZE=str(len(suites)),
                         SCALES="。".join(scales[s] for s in suites)+"。",
                         DETAILS="".join(details), DATA=payload,
                         REFERENCE=url+"README.md", REF=ref[:9], DEPTH=image(figures/"depth.png"),
                         DECOMPOSITION=image(figures/"decomposition.png"), HISTORY=image(figures/"history.png"),
                         CHANGES=image(figures/"changes.png"))
    for key, value in substitutions.items():
        token = f"@@{key}@@"
        require(token in renderer, f"Template needs {token}")
        renderer = renderer.replace(token, value)
    return renderer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--ref", required=True)
    cli.add_argument("--suite", choices=("crg", "trace"), nargs="+", default=["crg", "trace"])
    cli.add_argument("--figures", type=Path, default=REPORT)
    args = cli.parse_args()
    with atomic(args.output) as path:
        path.write_text(build(args.suite, args.figures, args.ref), encoding="utf-8")

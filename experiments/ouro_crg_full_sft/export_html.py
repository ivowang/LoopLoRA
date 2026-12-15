"""One local HTML document containing the two figures and all published result tables."""

import argparse
from base64 import b64encode
from html import escape
from pathlib import Path
from posixpath import normpath
import re

from markdown_it import MarkdownIt

from .analysis import SEEDS
from .common import HERE


STYLE = """
* {box-sizing:border-box}
body {margin:0; color:#203343; background:#fafbf9; font:16px/1.78 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main {max-width:1120px; margin:auto; padding:36px clamp(14px,4vw,48px) 75px}
header {display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; padding-bottom:12px;
        border-bottom:2px solid #176d61; font-weight:700; font-size:.86rem; color:#176d61}
nav {display:flex; flex-wrap:wrap; gap:5px 24px; font-size:.92rem; margin:14px 0 32px}
h1,h2,h3 {line-height:1.38; color:#172e40; text-wrap:balance}
h1 {font-size:clamp(1.6rem,3.4vw,2.3rem); margin:.7em 0}
h1+p {font-size:1.13rem}
h2 {font-size:1.38rem; margin:2.1em 0 .5em; padding-top:.7em; border-top:1px solid #bfcfcd}
h3 {font-size:1.05rem; margin:1.7em 0 .4em}
p {margin:.75em 0; overflow-wrap:anywhere}
a {color:#09695d; text-underline-offset:4px}
a:hover {color:#8b461c}
:focus-visible {outline:3px solid #bd5e20; outline-offset:3px}
strong {color:#075c53}
img {display:block; width:100%; height:auto; background:white; margin-top:1.6em; border:1px solid #d8e3e1}
.scroll {overflow-x:auto; margin:1.15rem 0 1.65rem; border:1px solid #d8e3e1; background:white}
table {border-collapse:separate; border-spacing:0; width:100%; font-size:.88rem;
       white-space:nowrap; line-height:1.45; font-variant-numeric:tabular-nums}
td,th {padding:.64em .92em; text-align:right; border-bottom:1px solid #e6efed}
th {color:#214e4c; background:#e4f0ed; font-weight:650}
tr:last-child td {border-bottom:0}
td:first-child,th:first-child {position:sticky; left:0; text-align:left; border-right:1px solid #d8e3e1}
td:first-child {background:#f6f9f8}
tr:hover td {box-shadow:inset 0 -2px 0 #b66229}
td strong {display:block; color:inherit; outline:2px solid currentColor; outline-offset:4px}
details {margin:12px 0; border:1px solid #cbdbd7; padding:0 18px; background:white}
summary {cursor:pointer; font-size:1.06rem; font-weight:680; color:#125d53; padding:14px 0}
details[open] {padding-bottom:18px}
details[open]>summary {border-bottom:1px solid #d4e2df}
details:target {border-color:#13766a}
small,footer {color:#405c6c; font-size:.87rem}
footer {padding-top:22px; margin-top:32px; border-top:1px solid #d5e1de}
@media(max-width:640px) {body{font-size:15px} main{padding-top:18px} details{padding:0 10px}
  td,th{padding:.6em .7em} h1+p{font-size:1rem} .scroll{margin:.8rem 0 1.2rem}}
@media print {body{font-size:10pt;background:white} nav{display:none} main{padding:0} table{font-size:7pt}
  td,th{padding:.4em} tr,img,h1,h2,h3,summary{break-inside:avoid} h1,h2,h3{break-after:avoid}
  .scroll{overflow:visible} td:first-child,th:first-child{position:static}}
"""


def heatmap(value):
    # Light-to-dark teal, with a high-contrast text colour at either end.
    x = float(value.strip("*")) / 100
    if not 0 <= x <= 1:
        raise ValueError("Bad pass@1 value")
    rgb = tuple(round(a+(b-a)*x) for a, b in zip((250, 252, 251), (6, 98, 89), strict=True))
    return f"text-align:right;background:rgb{rgb};color:" + ("#fff" if x >= .8 else "#000")


def render(report, ref):
    if not re.fullmatch(r"[a-f0-9]{40}|looplora/ouro-crg-full-sft-depth", ref):
        raise ValueError("Expected a commit or the study branch")
    remote = f"https://github.com/ivowang/LoopLoRA/blob/{ref}/experiments/ouro_crg_full_sft/"
    internal = {"summary.md": "start", "matrix/summary.md": "diagnoses",
                **{f"seed{s}/summary.md": f"seed{s}" for s in SEEDS}}
    md = MarkdownIt("commonmark", {"html": False}).enable("table")

    def fragment(name, title):
        source = report/name
        body = source.read_text(encoding="utf-8").split("\n\n", 1)[1]
        tokens = md.parse(body)
        matrix = False
        painted = 0
        for i, t in enumerate(tokens):
            if t.type == "table_open":
                matrix = tokens[i+4].content == "阶段" and tokens[i+7].content == "1"
            elif t.type == "td_open" and matrix and tokens[i-1].type != "tr_open":
                t.attrSet("style", heatmap(tokens[i+1].content))
                painted += 1
            for child in t.children or ():
                if child.type == "image":
                    file = child.attrGet("src")
                    if file not in ("depth.png", "diagnostics.png"):
                        raise ValueError("Unknown figure")
                    data = b64encode((report/file).read_bytes()).decode("ascii")
                    child.attrSet("src", f"data:image/png;base64,{data}")
                elif child.type == "link_open":
                    href = normpath(str(Path(name).parent/child.attrGet("href")))
                    url = "#"+internal[href] if href in internal else remote+normpath("report/"+href)
                    child.attrSet("href", url)
        if painted != (330 if name.startswith("seed") else 0):
            raise ValueError(f"Unexpected matrix layout in {name}")
        html = md.renderer.render(tokens, md.options, {})
        region = f'<div class="scroll" role="region" tabindex="0" aria-label="{escape(title)}"><table>'
        return html.replace("<table>", region).replace("</table>", "</table></div>")

    def section(name, title):
        return (f'<details id="{internal[name]}"><summary>{escape(title)}</summary>'
                f'{fragment(name, title)}<a href="#start">回到顶部</a></details>')

    seeds = "".join(section(f"seed{s}/summary.md", f"训练种子 {s} · 逐题变化与三个深度的完整矩阵")
                    for s in SEEDS)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Ouro-1.4B · 循环深度与旧任务遗忘</title><style>{STYLE}</style></head>
<body><main id="start">
<header><span>LoopLoRA　/　Ouro-1.4B</span><span>CRG　·　10 项任务　·　全参数 SFT</span></header>
<nav><a href="#main">主结果</a><a href="#details">按种子查看</a><a href="#diagnoses">输出诊断</a>
<a href="{remote}README.md">实验与复现 ↗</a></nav>
<h1 id="main">增加循环深度后，旧任务遗忘如何变化？</h1>
{fragment("summary.md", "三次重复的结果")}
<h2 id="details">按种子查看</h2>
<p>展开查看逐任务分数和阶段矩阵。颜色越深，正确率越高。方框标出任务刚学完时的得分。</p>
{seeds}
<h2>补充诊断</h2>
{section("matrix/summary.md", "输出格式、矩阵复制与首行提前停止")}
<footer>全部图表均可离线查看。代码、复现说明和原始记录的链接需要 GitHub 访问权限。　
<a href="#start">回到顶部</a></footer></main></body></html>
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--ref", default="looplora/ouro-crg-full-sft-depth")
    cli.add_argument("--report", type=Path, default=HERE/"report")
    args = cli.parse_args()
    args.destination.write_text(render(args.report, args.ref), encoding="utf-8")

"""Build or reproduce the E1 tables from the two fully audited trajectories."""

from argparse import ArgumentParser
from decimal import Decimal, ROUND_HALF_UP
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import TASKS, read, sha, write
from .audit import check_weight_metadata, verify
from .protocol import ARMS, HERE, inputs, jobs, load_plan, require
from .replay import compare
from .tables import build


def fmt(x, sign=False):
    digits = Decimal(str(abs(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ("−" if x < 0 else "+" if sign and x > 0 else "") + str(digits)


def markdown(data):
    end = data.final[-1]
    lines = [
        "# E1 · 两种全参训练顺序的 CRG 开发集结果",
        "",
        f"在第 3,000 步，串行训练的十任务宏平均为 **{fmt(end['seq_pct'])}%**"
        f"（{end['seq_correct']:,} / 2,560），混合训练为 **{fmt(end['mix_pct'])}%**"
        f"（{end['mix_correct']:,} / 2,560）。串行减混合为 **{fmt(end['gap_pp'], True)} 个百分点**。",
        "",
        "Ouro-1.4B Base 固定 d = 4，训练种子 101。每任务 256 道固定开发题，"
        "两组使用相同的提示与贪心判分流程。百分比由答对题数直接计算，差值用原始计数计算后再舍入。",
        "",
        "## 逐任务即时与最终 pass@1",
        "",
        "每格按即时 / 最终排列。即时分在该项第 300 批更新后测量，最终分在全局第 3,000 步测量。"
        "本次混合训练在整批之间切换任务，可定位每项最后一次更新。差值只比较最终分。", "",
        "| 任务 | 串行答对 | 混合答对 | 串行 % | 混合 % | 终点差（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in data.final:
        name = "宏平均及总题数" if r["task"] == "macro" else r["task"]
        lines.append(f"| {name} | {r['seq_a_correct']} / {r['seq_correct']} | "
                     f"{r['mix_a_correct']} / {r['mix_correct']} | {fmt(r['seq_a_pct'])} / {fmt(r['seq_pct'])} "
                     f"| {fmt(r['mix_a_pct'])} / {fmt(r['mix_pct'])} | {fmt(r['gap_pp'], True)} |")
    lines.extend([
        "", "## 相同的累计样本暴露", "",
        "按全局步数和样本暴露对齐。中途见过的任务、独立样本与监督 token 数会随顺序变化。"
        "第 0 步为同一份底座预测。每个节点都评十项任务，含尚未见过的任务。",
        "",
        "| 步数 | 样本暴露 | 串行监督 token | 混合监督 token | 串行 % | 混合 % | 差值（百分点） |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in data.grid:
        lines.append(f"| {r['global_step']:,} | {r['total_examples']:,} | {r['seq_target_tokens']:,} "
                     f"| {r['mix_target_tokens']:,} | {fmt(r['seq_pct'])} | {fmt(r['mix_pct'])} "
                     f"| {fmt(r['gap_pp'], True)} |")
    lines.extend([
        "", "## 每项任务刚完成同一遍训练时", "",
        "每项任务取自身第 100、200、300 批更新后的分数，下表按十项等权平均。"
        "每列汇总多个全局步的模型，其他任务的训练历史不同。"
        "逐任务分数和实际全局步号见 [local.csv](local.csv)。", "",
        "| 已完成遍数 | 每项样本暴露 | 串行 % | 混合 % | 差值（百分点） |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in data.local:
        if r["task"] == "macro":
            lines.append(f"| {r['epoch']} | {r['task_examples']:,} | {fmt(r['seq_pct'])} "
                         f"| {fmt(r['mix_pct'])} | {fmt(r['gap_pp'], True)} |")
    lines.extend([
        "", "## 从任务完成到全程终点", "",
        "A 是该任务最后一次更新后的 pass@1，F 是全局第 3,000 步的 pass@1。"
        "终点差等于 A 的组间差加上后续变化 F − A 的组间差，均以百分点计。"
        "后续更新的数量和内容不同，这个分解描述实际轨迹。", "",
        "| 任务 | 串行 A 步 | 混合 A 步 | A 差 | 串行 F − A | 混合 F − A | 后续变化差 | 终点差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in data.final:
        name = "宏平均" if r["task"] == "macro" else r["task"]
        values = [fmt(r[k], True) for k in
                  ("a_gap_pp", "seq_after_pp", "mix_after_pp", "after_gap_pp", "gap_pp")]
        lines.append(f"| {name} | {r['seq_last_step']} | {r['mix_last_step']} | " +
                     " | ".join(values) + " |")
    lines.extend([
        "", "## 证据与范围", "",
        "两组各自使用相同的 3,000 个整批、48,000 次样本暴露和 865,647 个答案及 EOS token。"
        "连续 AdamW，无 LoRA、Fisher 或回放。单种子、单个串行顺序和单一深度只描述这里的配对，"
        "测试集留出。不能从本次比较估计跨种子波动或循环深度对训练顺序差异的影响。",
        "",
        "[终点及分解](final.csv) · [全局曲线](grid.csv) · [任务内曲线](local.csv) · "
        "[全部观测](observations.csv) · [逐题与训练记录](records.zip) · [审计](audit.json) · "
        "[复核步骤](../REPRODUCE.md)", "",
    ])
    return "\n".join(lines)


def browser_data(root, data, audit):
    """Keep raw text available offline. Row order and scores were verified above."""
    questions = {t: [[r["id"], r["prompt"], r["target"]] for r in rows]
                 for t, rows in inputs("dev").items()}
    predictions = {}
    for arm, g, names in jobs(load_plan()[1]):
        for t in names:
            with gzip.open(root/"dev"/arm/f"{g:04}"/f"{t}.jsonl.gz", "rt", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            predictions[f"{arm}/{g}/{t}"] = [
                [p["prediction"], p["correct"], p["format_valid"], p["finish_reason"],
                 p["generated_tokens"]] for p in rows]
    return dict(tasks=TASKS, tables=vars(data), questions=questions,
                predictions=predictions, audit=audit)


def html(root, data, audit, path):
    payload = json.dumps(browser_data(root, data, audit), ensure_ascii=False, separators=(",", ":"))
    # Do not allow any model output, prompt or label to end the script tag.
    template = (HERE/"viewer.html").read_text(encoding="utf-8")
    require(template.count("{{DATA}}") == 1, "Expected one data block")
    path.write_text(template.replace("{{DATA}}", payload.replace("<", r"\u003c")), encoding="utf-8")


def write_tables(data, out):
    data.save(out)
    (out/"summary.md").write_text(markdown(data), encoding="utf-8")


def publish(root, out, weights, viewer, replay_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    scores, audit = verify(root, weights=weights, pack=out/"records.zip")
    if replay_dir:
        audit["native_replay"] = {}
        for arm in ARMS:
            src = replay_dir/f"{arm}.json"
            require(compare(root, audit, src) == arm, "Wrong replay arm")
            dest = out/f"replay-{arm}.json"
            write(dest, read(src))
            audit["native_replay"][arm] = dict(answers=2560, sha256=sha(dest))
    data = build(scores)
    write_tables(data, out)
    write(out/"audit.json", audit)
    if viewer:
        html(root, data, read(out/"audit.json"), viewer)
    return data


def review(folder, weights, viewer):
    audit, pack = read(folder/"audit.json"), folder/"records.zip"
    check_weight_metadata(audit)
    require(sha(pack) == audit["archive"]["sha256"] and
            pack.stat().st_size == audit["archive"]["bytes"], "Archive integrity")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with ZipFile(pack) as z:
            names = z.namelist()
            require(len(names) == len(set(names)) == audit["archive"]["files"], "ZIP file count")
            for f in names:
                p = Path(f)
                require(p.parts and p.parts[0] in ("train", "dev") and ".." not in p.parts
                        and p.as_posix() == f and p.suffix in (".json", ".gz"), "ZIP path")
            z.extractall(root)
        scores, new = verify(root, weights=weights)
        omit = {"archive", "weights", "weights_checked", "native_replay"}
        require({k: v for k, v in audit.items() if k not in omit} ==
                {k: v for k, v in new.items() if k not in omit}, "Audit result differs")
        if weights and audit["weights_checked"]:
            require(audit["weights"] == new["weights"], "Weight verification differs")
        if "native_replay" in audit or list(folder.glob("replay-*.json")):
            require(set(audit["native_replay"]) == set(ARMS), "Incomplete reference replay")
            for arm in ARMS:
                proof = folder/f"replay-{arm}.json"
                require(audit["native_replay"][arm] == dict(answers=2560, sha256=sha(proof))
                        and compare(root, audit, proof) == arm, "Reference replay differs")
        data = build(scores)
        write_tables(data, root)
        for name in ["summary.md", *(f"{k}.csv" for k in vars(data))]:
            require(sha(root/name) == sha(folder/name), f"Published values differ in {name}")
        if viewer:
            html(root, data, audit, viewer)
    return data


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "verify"))
    cli.add_argument("--folder", type=Path, default=HERE/"report")
    cli.add_argument("--html", type=Path, help="Optional standalone browser report")
    cli.add_argument("--weights", action="store_true", help="Also check local BF16 models")
    cli.add_argument("--replay-dir", type=Path, help="Include two reference receipts when building")
    args = cli.parse_args()
    if args.action == "build":
        tables = publish(Path(os.environ["E1_RUN"]), args.folder, args.weights, args.html,
                         args.replay_dir)
    else:
        require(args.replay_dir is None, "verify uses the published reference receipts")
        tables = review(args.folder, args.weights, args.html)
    print(json.dumps(tables.final[-1], ensure_ascii=False, indent=2))

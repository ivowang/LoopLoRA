"""Post hoc output diagnostics. Never change the primary scorer or denominator."""

import argparse
import gzip
import json
import math
from pathlib import Path
import shutil
from statistics import mean

from .analysis import OLD, SEEDS, percent
from .audit import audit_source, require, split
from .common import (DEPTHS, HERE, MANIFEST_SHA, digest, log, read, rows, run_dir, sha,
                     stage_file, verify_data, write)
from .records import unpack
from .tables import fmt, grid

# Independently tokenized BOS + original prompt + first reference row for the 400 IDs.
PREFIX_SHA = "dadad9a749f788eeb70addec7696067c75688441754ff2a5fe45dc4b6c7156a3"
ROTATE, BINARY = "rotate_matrix", "binary_matrix"


def anchors(root):
    """Hash exact strings so later readers can repeat the comparisons without test prompts."""
    verify_data(root)
    first, copied, identities = [], [], []
    for rec in rows(root, ROTATE, "test"):
        line, sep, rest = rec["target"].partition("\n")
        require(line and sep and rest, "Expected a matrix with multiple rows")
        first.append(digest(line))
    for rec in rows(root, BINARY, "test"):
        text = "\n".join(" ".join(map(str, row)) for row in rec["metadata"]["matrix"])
        copied.append(digest(text))
        identities.append(text == rec["target"])
    return dict(archive=MANIFEST_SHA, first=first, copied=copied, identities=identities,
                true_targets=sum(x["target"] == "True" for x in rows(root, "isomorphic_strings", "test")))


def load_rows(folder, stage, task):
    dest = folder/"eval"/f"{stage:02d}"
    path = dest/f"{task}.jsonl.gz"
    require(sha(path) == read(dest/f"{task}.json")["metrics"]["predictions_sha256"],
            "Prediction hash mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        data = [json.loads(line) for line in fp]
    require(digest([x["id"] for x in data]) == split(task, "test")["ids_sha256"], "Wrong test IDs")
    return data


def net_changes(before, end):
    def transitions(a, b, valid):
        return sum(x["correct"] and not y["correct"] and y["format_valid"] == valid
                   for x, y in zip(a, b, strict=True))

    invalid = transitions(before, end, False)-transitions(end, before, False)
    other = transitions(before, end, True)-transitions(end, before, True)
    return dict(invalid=invalid, valid_wrong=other, net=invalid+other)


def row_stops(data, reference, selected):
    return sum(data[i]["finish_reason"] == "stop" and digest(data[i]["prediction"]) == reference[i]
               for i in selected)


def probabilities(data, selected):
    require(all(0 <= x["p_eos"] <= 1 and 0 <= x["p_newline"] <= 1 and
                x["p_eos"]+x["p_newline"] < 1.00001 and math.isfinite(x["eos_minus_newline"])
                and 0 <= x["argmax"] < 49152 for x in data), "Invalid conditional probabilities")
    if not selected:
        return dict(n=0, eos=None, newline=None, greedy_eos=None, greedy_newline=None)
    return dict(n=len(selected), eos=100*mean(data[i]["p_eos"] for i in selected),
                newline=100*mean(data[i]["p_newline"] for i in selected),
                greedy_eos=percent(sum(data[i]["argmax"] == 0 for i in selected), len(selected)),
                greedy_newline=percent(sum(data[i]["argmax"] == 198 for i in selected), len(selected)))


def rotation(folder, entry, first, acquired, common):
    outcomes = {}
    for stage in (8, 9, 10):
        points = load_rows(folder, stage, ROTATE)
        measured = entry[str(stage)]
        data = measured["rows"]
        require(measured["sha256"] == read(stage_file(folder, stage))["sha256"] and
                [p["id"] for p in data] == [p["id"] for p in points], "Misaligned probe")
        missed = [i for i in acquired if not points[i]["correct"]]
        stops = row_stops(points, first, common)
        outcomes[stage] = dict(correct=sum(x["correct"] for x in points),
                               lost=len(missed), invalid_lost=sum(not points[i]["format_valid"] for i in missed),
                               capped_lost=sum(points[i]["finish_reason"] == "length" for i in missed),
                               first_only=row_stops(points, first, acquired),
                               first_only_common=stops, first_only_common_pct=percent(stops, len(common)),
                               forced=probabilities(data, range(400)),
                               forced_common=probabilities(data, sorted(common)))
    return outcomes


def binary(folder, refs):
    result = {}
    for stage in (3, 7, 8, 9, 10):
        data = load_rows(folder, stage, BINARY)
        copied = [i for i, p in enumerate(data) if digest(p["prediction"]) == refs["copied"][i]]
        require(all(data[i]["correct"] == refs["identities"][i] for i in copied),
                "Disagreement on identity examples")
        result[stage] = dict(correct=sum(p["correct"] for p in data), copied=len(copied),
                             wrong_copies=sum(not data[i]["correct"] for i in copied))
    return result


def analyze(archive, probe_path, refs, seed):
    summary = read(archive.parent/"summary.json")
    hashes = read(archive.parent/"sha256.json")
    require(sha(archive) == hashes[archive.name] and sha(archive.parent/"summary.json") == hashes["summary.json"],
            "Primary release changed")
    with gzip.open(probe_path, "rt") as fp:
        probe = json.load(fp)
    require((probe["seed"], probe["task"], probe["eos"], probe["newline"]) == (seed, ROTATE, 0, 198),
            "Wrong probe identity")
    audit_source(probe["environment"], ("matrix_probe.py", "model.py", "common.py"))
    require(probe["prefixes_sha256"] == PREFIX_SHA, "Wrong first-row token sequences")
    with unpack(archive, seed) as root:
        acq = {d: {i for i, x in enumerate(load_rows(run_dir(root, seed, d), 8, ROTATE))
                   if x["correct"]} for d in DEPTHS}
        common = set.intersection(*acq.values())
        require(len(common) == summary["common"]["by_task"][ROTATE]["count"], "Common item count differs")
        by_depth = {}
        for d in DEPTHS:
            folder = run_dir(root, seed, d)
            changes = {task: net_changes(load_rows(folder, i, task), load_rows(folder, 10, task))
                       for i, task in enumerate(OLD, 1)}
            total = {k: sum(v[k] for v in changes.values()) for k in ("invalid", "valid_wrong", "net")}
            primary = summary["depths"][str(d)]
            require(all(v["net"] == primary["per_task"][t]["net_lost"] for t, v in changes.items())
                    and total["net"] == primary["old"]["net_lost"], "Transition counts differ from primary")
            selected = summary["common"]["by_task"]
            n = sum(selected[t]["count"] for t in OLD if t != ROTATE)
            losses = sum(selected[t]["scores"][str(d)]["lost"] for t in OLD if t != ROTATE)
            by_depth[d] = dict(total=total, per_task=changes,
                               without_rotate=percent(total["net"]-changes[ROTATE]["net"], 8*400),
                               common_without_rotate=percent(losses, n),
                               rotate=rotation(folder, probe["by_depth"][str(d)], refs["first"], acq[d], common),
                               binary=binary(folder, refs),
                               true_predictions={k: sum(x["prediction"].strip(" \t\r\n") == "True" for x in
                                                        load_rows(folder, k, "isomorphic_strings"))
                                                 for k in (6, 9, 10)})
    return dict(seed=seed, common=len(common), by_depth=by_depth, probe_sha256=sha(probe_path),
                prefixes_sha256=probe["prefixes_sha256"], primary_sha256=sha(archive))


def narrative(all_runs, refs):
    rows_by_depth = [(r["seed"], d, item) for r in all_runs for d, item in r["by_depth"].items()]
    # Keep signed counts until the final division. These are paired observations on repeated tests.
    def net_difference(task, key):
        return sum(r["by_depth"][4]["per_task"][task][key] - r["by_depth"][2]["per_task"][task][key]
                   for r in all_runs)

    fields = ("invalid", "valid_wrong", "net")
    totals = [sum(net_difference(task, key) for task in OLD) for key in fields]
    n = len(all_runs)*len(OLD)*400
    content = [
        "# 输出诊断与任务敏感性",
        "这是查看种子 11 后追加的[探索性分析](../../matrix.md)。种子 22 和 33 在诊断方案记录后才学到矩阵任务。"
        "所有数字来自原始严格评分与单独保存的下一 token 概率。主指标保持不变。",
        "## 输出无效与答错的区别",
        "把每道题刚学完和最终的状态分为正确、格式无效、格式有效但答错。下表先计从正确转为相应错误的题数，"
        "再扣掉反向恢复的题数，两列相加等于旧题净损失。末两列为统计时去掉 rotate_matrix 的结果。"
        "训练仍包含全部任务，不能将其解释为删去训练阶段后的表现。",
        grid(["种子", "d", "净转格式无效", "净转有效但错", "净损失", "去旋转 F", "去旋转共同题转错率 %"], [
            [s, d, x["total"]["invalid"], x["total"]["valid_wrong"], x["total"]["net"],
             fmt(x["without_rotate"], 3), fmt(x["common_without_rotate"])] for s, d, x in rows_by_depth]),
        "### d=4 比 d=2 多损失的题目来自哪里",
        "下表按 d=4 减去 d=2，汇总三个种子的有符号题次差。正数表示该类净损失更多。"
        "同一批题在三次训练中重复使用。这是对正式成绩的事后分解，保留全部原判分。",
        grid(["任务", "净转格式无效差", "净转有效但错差", "净损失差"], [
            [task, *(f"{net_difference(task, key):+d}" for key in fields)] for task in OLD
        ] + [["合计", *(f"{v:+d}" for v in totals)]]),
        f"除以 {n:,} 题次后，净转格式无效相差 {percent(totals[0], n):+.3f} 个百分点，"
        f"净转有效但错相差 {percent(totals[1], n):+.3f} 个百分点，"
        f"合计 {percent(totals[2], n):+.3f} 个百分点。"
        "格式无效的答案也可能存在内容错误，不能由此判断只修复格式会恢复多少分。",
        "## 矩阵旋转题为何转错",
        "第 8 项为 rotate_matrix。表中转错统计仅限本深度在第 8 项学完时答对的题。"
        "首行停止指生成文本逐字等于正确答案的第一行，随后以 EOS 结束。所有题都要求至少两行。",
        grid(["种子", "d", "即时正确", "最终正确", "对转错", "其中格式无效", "其中触顶", "其中首行停止"], [
            [s, d, x["rotate"][8]["correct"], e["correct"], e["lost"], e["invalid_lost"], e["capped_lost"],
             e["first_only"]] for s, d, x in rows_by_depth for e in [x["rotate"][10]]]),
        "每个种子内，再限于该任务三组都答对的同一批题。统计学完第 9 项 string_manipulation "
        "和第 10 项 ab 后，只生成正确首行便结束的比例。",
        grid(["种子", "共同题数", "d", "阶段 9 题数", "阶段 9 %", "阶段 10 题数", "阶段 10 %"], [
            [r["seed"], r["common"], d, x["rotate"][9]["first_only_common"],
             fmt(x["rotate"][9]["first_only_common_pct"]), x["rotate"][10]["first_only_common"],
             fmt(x["rotate"][10]["first_only_common_pct"])] for r in all_runs for d, x in r["by_depth"].items()]),
        "## 给出正确第一行后，模型更倾向于停止还是换行",
        "保留原始提示，接上正确第一行，输入中不包含行末换行符。测量模型对下一个 token 的分布。"
        "概率是各题概率的平均，首选 EOS 是贪心选择 EOS 的题目占比。表内三元组依次对应阶段 8、9、10。",
    ]
    for population, label in (("forced", "全部 400 题"), ("forced_common", "三个深度共同答对的题")):
        content.extend([f"### {label}", grid(["种子", "d", "EOS 概率 %", "换行概率 %", "首选 EOS %"], [
            [s, d, *[" / ".join(fmt(x["rotate"][k][population][metric], 2) for k in (8, 9, 10))
                     for metric in ("eos", "newline", "greedy_eos")]] for s, d, x in rows_by_depth])])
    content.extend([
        "## 另一种错误表现",
        f"binary_matrix 要求输出到最近零元素的距离。400 题中有 {sum(refs['identities'])} 题的输入矩阵恰好等于标准答案。"
        "只统计预测文本与规范化为每行空格分隔、行间换行的输入矩阵逐字符相同的情况。格式正确不保证任务正确。",
        grid(["种子", "d", "阶段 3 复制", "阶段 7", "阶段 8", "阶段 9", "阶段 10", "最终复制且错", "最终正确"], [
            [s, d, *(x["binary"][k]["copied"] for k in (3, 7, 8, 9, 10)),
             x["binary"][10]["wrong_copies"], x["binary"][10]["correct"]] for s, d, x in rows_by_depth]),
        f"另列 isomorphic_strings 的描述性类别计数。400 题中有 {refs['true_targets']} 题应回答 True。"
        "该计数为事后检查，未据此调整判分。",
        grid(["种子", "d", "即时 True", "阶段 9 True", "最终 True"], [
            [s, d, *(x["true_predictions"][k] for k in (6, 9, 10))] for s, d, x in rows_by_depth]),
        "这些输出模式不能单独判定知识是否仍在权重中，也无法区分训练深度与推理深度的独立作用。"
        "参考 [诊断数字](summary.json)、[主表](../summary.md) 和 [复现说明](../../README.md)。"])
    return "\n\n".join(content)+"\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("combine", "verify"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    publish = args.action == "combine"
    if publish and not args.root:
        cli.error("The original inputs and real checkpoint probe records are needed for combine")
    output = args.out or (args.root/"report" if publish else HERE/"report")
    dest = output/"matrix"
    if publish:
        dest.mkdir(exist_ok=True, parents=True)
        write(dest/"anchors.json", anchors(args.root))
    refs = read(dest/"anchors.json")
    require(refs["archive"] == MANIFEST_SHA, "Input manifest changed")
    if not publish and args.root:
        require(refs == anchors(args.root), "Input reference comparison changed")
    studies = []
    for seed in SEEDS:
        probe = dest/f"first-row-{seed}.json.gz"
        if publish:
            shutil.copyfile(args.root/f"seed{seed}"/"first-row.json.gz", probe)
        studies.append(analyze(output/f"seed{seed}"/"records.zip", probe, refs, seed))
    require(len({x["prefixes_sha256"] for x in studies}) == 1, "Input tokenization drift")
    text = narrative(studies, refs)
    if publish:
        write(dest/"summary.json", studies)
        (dest/"summary.md").write_text(text, encoding="utf-8")
        write(dest/"sha256.json", {f.name: sha(f) for f in sorted(dest.iterdir()) if f.name != "sha256.json"})
    else:
        hashes = read(dest/"sha256.json")
        require(all(sha(dest/name) == h for name, h in hashes.items()), "Diagnostic archive changed")
        require(json.loads(json.dumps(studies)) == read(dest/"summary.json") and
                text == (dest/"summary.md").read_text(encoding="utf-8"), "Diagnostic mismatch")
    log("matrix_analysis", action=args.action, seeds=SEEDS)


if __name__ == "__main__":
    main()

"""Validate and summarize the full 256k depth-reuse forecasts from text-free records."""
import argparse
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
from random import Random
import re
from statistics import fmean, median

from experiments.long_training_retention.catalog import digest, require, sha

REPO = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parent / "report" / "forecast"
TASKS = {
    "ouro-crg": ("base_conversion", "binary_alternation", "binary_matrix", "caesar_cipher",
                 "cryptarithm", "isomorphic_strings", "jugs", "rotate_matrix", "string_manipulation", "ab"),
    "ouro-trace": ("C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm",
                   "NumGLUE-ds", "20Minuten"),
}
# Frozen seed-101 batch digests from 56da088, docs/studies/inflora-scaling/budgets.csv.
SCHEDULE = {
    "ouro-crg": "959aa7c8a5c7da7ffb8fc3b8c7d5f519c4778748d0f60ad6f92f44a57c7cc7ee",
    "ouro-trace": "6701dde927a4f65c29a97f9ee23d654879a1919c9228f3d9c68eeefea05a72b1",
}
SOURCES = ("experiments/depth_reuse/forecast.py", "experiments/depth_reuse/calibration.py",
           "experiments/depth_reuse/evaluate.py", "looplora/depth_reuse.py")
PROJECTIONS = {f"core.{i}.{kind}_proj" for i in range(24) for kind in "qv"}
FRACTIONS = (1e-5, 1e-4)
MODES = ("ours", "tied", "pooled")
GAINS = ("predicted", "new", "old_token", "old_task")
EXIT_FIELDS = ("stage", "weights", "signature", "calibration", "closed")


def close(value, expected, name):
    require(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12),
            f"Inconsistent {name}: {value} vs {expected}")


def scores(item, panel):
    """Reconstruct both old-task estimands before differencing at a boundary."""
    cells = item["per_task"]
    require([(c["task"], c["rows"], c["tokens"]) for c in cells] == panel, "Mismatched panel")
    require(all(set(c) == {"task", "rows", "tokens", "ce"} and math.isfinite(c["ce"])
                and c["ce"] >= 0 and c["tokens"] >= c["rows"] > 0 for c in cells), "Invalid task CE")
    old, current = cells[:-1], cells[-1]
    count = sum(c["tokens"] for c in old)
    require((item["old_tokens"], item["new_tokens"]) == (count, current["tokens"]), "Wrong token count")
    weighted = sum(c["tokens"] * c["ce"] for c in old) / count
    close(item["old_ce"], weighted, "old_ce")
    close(item["new_ce"], current["ce"], "new_ce")
    return dict(old_token=weighted, old_task=fmean(c["ce"] for c in old), new=current["ce"])


def summarize(rows):
    """Macro-average the unrounded gains. Zero is neither a win nor a sign match."""
    means = {field: fmean(r[field] for r in rows) for field in GAINS}
    if "budget" in rows[0]:
        means.update({key: fmean(r[key] for r in rows) for key in ("budget", "spent", "response")})
        means["share"] = fmean(r["response"] / r["budget"] for r in rows)
    return dict(means, count=len(rows), median_new=median(r["new"] for r in rows),
                positive={field: sum(r[field] > 0 for r in rows) for field in GAINS},
                negative={field: sum(r[field] < 0 for r in rows) for field in GAINS},
                agree=sum(r["predicted"] * r["new"] > 0 for r in rows),
                both=sum(r["new"] > 0 and r["old_token"] > 0 for r in rows))


def contrast(ours, control):
    by_stage = {r["stage"]: r for r in control}
    require(len(ours) == len(control) == len(by_stage) and by_stage.keys() == {r["stage"] for r in ours},
            "Unpaired or duplicate stage")
    return summarize([{k: r[k] - by_stage[r["stage"]][k] for k in GAINS} for r in ours])


def design(tag):
    """Recover the first shuffle and panel from the versioned Ouro token lengths."""
    root = REPO / "experiments/mixed-lora-seed11"
    lengths = json.loads((root / "logs/lengths" / f"{tag}.json").read_bytes())
    ref = json.loads((root / "report" / f"{tag}.json").read_bytes())
    require(digest(lengths) == ref["replay"]["lengths_sha256"], "Changed token lengths")
    tasks = []
    for k, (name, lens) in enumerate(zip(TASKS[tag], lengths, strict=True), 1):
        ids = list(range(len(lens)))
        Random(101 * 1009 + k).shuffle(ids)
        cal = ids[:128]
        pool = sorted(set(ids) - set(cal))
        panel = Random(101000 + k).sample(pool, min(64, len(pool)))
        tasks.append(dict(task=name, cal=cal, calibration_tokens=sum(lens[j][1] for j in cal),
                          inputs=4 * sum(lens[j][0] for j in cal), panel=panel,
                          tokens=[lens[j][1] for j in panel]))
    return tasks


def check_proposals(proposals, projections):
    require(set(proposals) == set(MODES) and all(set(m) == PROJECTIONS for m in proposals.values()),
            "Missing mode or Q/V projection")
    shared = {"protected_dim", "energy", "blocked_fraction", "depth_dispersion", "coherence",
              "cancellation", "ridge"}
    fields = shared | {"cost", "effective_rank", "gain", "response", "norm2"}
    for name in PROJECTIONS:
        ours = proposals["ours"][name]
        for mode in MODES:
            p = proposals[mode][name]
            require(set(p) == fields and all(math.isfinite(v) and v >= 0 for v in p.values())
                    and all(p[k] == ours[k] for k in shared)
                    and all(p[k] <= 1 + 1e-9 for k in ("blocked_fraction", "depth_dispersion", "coherence"))
                    and p["protected_dim"] == 2048 - projections[name]["available"], f"Bad geometry at {name}")
            close(p["cancellation"], 1 - p["coherence"] if p["blocked_fraction"] else 0, "cancellation")
            rank = p["effective_rank"]
            require(rank in (0, 1, 2) and bool(rank) == bool(p["gain"]), f"Invalid rank at {name}")
            # Unit response comes from the FP64 solve. The cost uses its FP32 factors.
            require(abs(p["cost"] - int(bool(rank))) <= 1e-5
                    and abs(p["response"] + p["ridge"] * p["norm2"] - p["cost"]) <= 1e-5,
                    f"Wrong proposal cost at {name}")
            require(p["gain"] <= ours["gain"] + 1e-8 * max(1., ours["gain"]),
                    f"{mode} exceeds the depth-specific optimum at {name}")


def measure(row, panel):
    fields = {"old_ce", "new_ce", "old_tokens", "new_tokens", "per_task"}
    require(set(row["baseline"]) == fields, "Unknown baseline field")
    before = scores(row["baseline"], panel)
    results = row["results"]
    pairs = {(mode, fraction) for mode in MODES for fraction in FRACTIONS}
    require(len(results) == len(pairs) and {(r["mode"], r["fraction"]) for r in results} == pairs,
            "Missing or duplicate mode and fraction")
    measurements = []
    for r in results:
        require(set(r) == fields | {"mode", "fraction", "budget", "spent", "response", "predicted_gain",
                                    "old_delta", "new_delta"}, "Unknown result field")
        after = scores(r, panel)
        gains = {k: before[k] - after[k] for k in before}
        close(r["old_delta"], -gains["old_token"], "old_delta")
        close(r["new_delta"], -gains["new"], "new_delta")
        mode, f = r["mode"], r["fraction"]
        stats = row["proposals"][mode].values()
        budget = sum(p["energy"] * f for p in stats)
        spent = sum(p["cost"] * p["energy"] * f for p in stats)
        response = sum(p["response"] * p["energy"] * f for p in stats)
        predicted = sum(p["gain"] * math.sqrt(p["energy"] * f) for p in stats)
        require(budget > 0, "Missing projection budget")
        for key, value in (("budget", budget), ("spent", spent), ("response", response),
                           ("predicted_gain", predicted)):
            close(r[key], value, key)
        measurements.append(dict(stage=row["stage"], mode=mode, fraction=f, before=before, after=after,
                                 **gains, predicted=predicted, budget=budget, spent=spent, response=response))
    return measurements


def training_kind(cfg):
    if cfg["tag"] == "ouro-crg":
        require("compute" not in cfg and "packed_source" not in cfg
                and "experiments/depth_reuse/packed.py" not in cfg["sources"], "Unexpected packed CRG training")
        return "原生"
    # experiments/peft_replication/ouro.py in the frozen 56da088 training tree.
    require(cfg["tag"] == "ouro-trace" and cfg.get("compute") == "packed"
            and "experiments/depth_reuse/packed.py" in cfg["sources"]
            and cfg.get("packed_source") == "2d1757c8a9ad35ba480b3119109c9bae8bb3b64284c82f515e54c4b8103afceb",
            "Changed packed TRACE source")
    return "去补齐（packed）"


def check_metadata(cfg, checkpoints):
    # Only known text-free fields may enter a public archive.
    fields = {"arm", "budget", "clip", "deps", "depth", "lr", "objective", "rank", "schedule", "seed",
              "source", "sources", "tag", "torch", "total_steps"}
    fields |= ({"history_rows", "host", "mode", "optimizer", "retain", "scope"}
               if cfg["tag"] == "ouro-crg" else {"clock", "extra_rank"})
    training_kind(cfg)
    if cfg["tag"] == "ouro-trace":
        fields |= {"compute", "packed_source"}
    require(set(cfg) == fields and all(not isinstance(v, str) or re.fullmatch("[a-zA-Z0-9_.+-]+", v)
                                       for v in cfg.values()), "Unexpected training field")
    for info in checkpoints:
        closed = info["closed"]
        require(set(info) == set(EXIT_FIELDS)
                and set(closed) == {"inputs", "projections", "rows", "seconds", "threshold"}
                and all(set(p) == {"available", "memory", "mode", "residual_energy", "width"}
                        for p in closed["projections"].values()), "Unknown checkpoint field")


def audit(tag, data):
    """Require complete trajectories and independently matched training exits."""
    tasks = design(tag)
    require(set(data) == {"manifest", "checkpoints", "rows"}, "Unknown archive field")
    cfg, checkpoints, rows = data["manifest"], data["checkpoints"], data["rows"]
    check_metadata(cfg, checkpoints)
    require(len(rows) == len(checkpoints) == len(tasks) - 1, "incomplete forecast trajectory")
    arm = "inflora-adam" if tag == "ouro-crg" else "inflora"
    protocol = dict(tag=tag, arm=arm, budget=256000, schedule=SCHEDULE[tag], rank=8, lr=.0005,
                    seed=101, depth=4, objective="CE4", source="56da0881bb3b1119746452cff5ddea658d1acd22")
    require(all(cfg.get(k) == v for k, v in protocol.items()), "Unexpected schedule or static arm")
    require(cfg["sources"] and all(re.fullmatch(r"(experiments|looplora)/[a-z0-9_/]+\.py", path)
                                   and sha(REPO / path) == key for path, key in cfg["sources"].items()),
            "Training source has changed")
    if tag == "ouro-crg":
        ref = REPO / "experiments/loop_adam/records/inflora-adam.json.gz"
        training = json.loads(gzip.decompress(ref.read_bytes()))["training"]
    else:
        from . import ledger
        training = ledger.load(ledger.ROOT / "trace/inflora-training.json.gz")
    require(cfg == training["manifest"] and all(checkpoint == {k: original[k] for k in checkpoint}
            for checkpoint, original in zip(checkpoints, training["stages"][:-1], strict=True)),
            f"Changed archived {tag.split('-')[-1].upper()} checkpoint")
    sources = {path: sha(REPO / path) for path in SOURCES}
    prefix, measurements = [], []
    for k, (row, exit_info) in enumerate(zip(rows, checkpoints, strict=True), 2):
        old, new = tasks[k-2:k]
        require(set(row) == {"stage", "task", "checkpoint", "signature", "weights", "calibration",
                             "calibration_rows", "calibration_tokens", "panel", "replay", "baseline",
                             "proposals", "results", "tag", "budget", "schedule", "arm", "sources"},
                "Unknown forecast field")
        require(all(row[field] == protocol[field] for field in ("tag", "arm", "budget", "schedule")),
                f"Wrong schedule at stage {k}")
        require(row["sources"] == sources, f"Forecast source changed at stage {k}")
        require(row["stage"] == k and row["task"] == new["task"], f"Wrong stage {k}")
        require(row["checkpoint"] == exit_info["stage"] == k-1
                and row["signature"] == exit_info["signature"] == digest(cfg)
                and row["weights"] == exit_info["weights"] and re.fullmatch("[0-9a-f]{64}", row["weights"]),
                f"Wrong checkpoint at stage {k}")
        require(row["calibration_rows"] == 128 and row["calibration_tokens"] == new["calibration_tokens"]
                and row["calibration"] == digest(new["cal"]) and exit_info["calibration"] == digest(old["cal"]),
                f"Wrong calibration at stage {k}")
        ids = [t["panel"][:16] for t in tasks[:k-1]] + [new["panel"]]
        require(row["panel"] == ids, f"Changed or overlapping panel at stage {k}")
        panel = [(t["task"], len(group), sum(t["tokens"][:len(group)]))
                 for t, group in zip(tasks[:k], ids, strict=True)]
        closed = exit_info["closed"]
        proj = closed["projections"]
        require(closed["inputs"] == old["inputs"] and closed["rows"] == 128 and set(proj) == PROJECTIONS
                and all(p["width"] == 2048 and 0 <= p["available"] <= 2048
                        and p["mode"] in ("retain", "remove") and re.fullmatch("[0-9a-f]{64}", p["memory"])
                        for p in proj.values()), f"Invalid DualGPM checkpoint at stage {k}")
        prefix.append(dict(stage=k-1, weights=row["weights"], calibration=exit_info["calibration"],
                           inputs=old["inputs"], memory_matches=48, projections=48, max_residual_error=0.))
        require(row["replay"] == prefix, f"Non-exact DualGPM replay at stage {k}")
        check_proposals(row["proposals"], proj)
        measurements.extend(measure(row, panel))
    return measurements


def load(path):
    data = json.loads(gzip.decompress(path.read_bytes()))
    require(data.pop("receipt") == digest(data), f"Changed archive receipt in {path.name}")
    return data


def archive(tag, out):
    """Hash the actual training snapshots on import. Keep only numerical evidence and provenance."""
    root = Path(os.environ["DEPTH_REUSE_ROOT"]) / tag / "256000"
    source = Path(os.environ["LOOP_ADAM_ROOT"]) / "inflora-adam" if tag == "ouro-crg" else root / "inflora"
    rows, checkpoints = [], []
    for k in range(2, len(TASKS[tag]) + 1):
        rows.append(json.loads((root / "forecast" / f"stage-{k}.json").read_bytes()))
        info = json.loads((source / f"stage-{k-1}.json").read_bytes())
        require(info["weights"] == sha(source / f"stage-{k-1}.pt"), "Wrong checkpoint hash")
        checkpoints.append({key: info[key] for key in EXIT_FIELDS})
    data = dict(manifest=json.loads((source / "manifest.json").read_bytes()), checkpoints=checkpoints, rows=rows)
    audit(tag, data)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tag}.json.gz"
    if path.exists():
        require(load(path) == data, "Conflicting archived forecast")
        return
    packed = json.dumps(dict(data, receipt=digest(data)), sort_keys=True, allow_nan=False, separators=(",", ":"))
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(packed.encode(), mtime=0))
    tmp.replace(path)


def geometry(records, names):
    """One observation per transition and physical projection, before any step."""
    groups = [(r["proposals"], name) for r in records for name in names]
    means = {field: fmean(m["ours"][name][field] for m, name in groups)
             for field in ("protected_dim", "blocked_fraction", "depth_dispersion", "coherence")}
    ranks, predicted = [], []
    for mode in MODES:
        stats = [m[mode][name] for m, name in groups]
        ranks.append(fmean(s["effective_rank"] for s in stats))
        predicted.append(fmean(s["gain"] * math.sqrt(FRACTIONS[0] * s["energy"]) for s in stats))
    wins = [sum(m["ours"][name]["gain"] > m[mode][name]["gain"] for m, name in groups)
            for mode in MODES[1:]]
    return dict(means, count=len(groups), ranks=ranks, predicted=predicted, wins=wins)


def tasks_csv(records):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("stage", "current", "mode", "fraction", "scope", "task", "rows", "tokens",
                     "before_ce", "after_ce", "gain"))
    for row in records:
        for r in row["results"]:
            for a, b in zip(row["baseline"]["per_task"], r["per_task"], strict=True):
                scope = "new" if a["task"] == row["task"] else "old"
                writer.writerow((row["stage"], row["task"], r["mode"], r["fraction"], scope, a["task"],
                                 a["rows"], a["tokens"], a["ce"], b["ce"], a["ce"] - b["ce"]))
    return stream.getvalue()


def table(header, rows):
    lines = [header.split(), ["---"] * len(header.split()), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def signs(stats, key):
    pos, neg = stats["positive"][key], stats["negative"][key]
    return f"{pos}/{stats['count'] - pos - neg}/{neg}"


def scale(f):
    return "10⁻⁵" if f == 1e-5 else "10⁻⁴"


def summary_section(tag, data, rows):
    records = data["rows"]
    title = tag.split("-")[-1].upper()
    n = len(records)
    macro, paired, budgets, findings = [], [], [], []
    for f in FRACTIONS:
        groups = {m: [r for r in rows if r["fraction"] == f and r["mode"] == m] for m in MODES}
        for mode, group in groups.items():
            s = summarize(group)
            if mode == "ours":
                findings.append(f"{scale(f)} 档有 {s['positive']['new']}/{n} 次新题 CE 下降，"
                                f"{s['positive']['old_token']}/{n} 次旧题 CE 下降")
            macro.append([scale(f), mode, *(f"{s[k]:+.4f}" for k in GAINS), f"{s['median_new']:+.4f}",
                          *(signs(s, k) for k in GAINS), f"{s['agree']}/{n}", f"{s['both']}/{n}"])
            budgets.append([scale(f), mode, *(f"{s[k]:.6f}" for k in ("budget", "spent", "response")),
                            f"{s['share']:.2%}"])
            if mode != "ours":
                diff = contrast(groups["ours"], group)
                paired.append([scale(f), mode, *(f"{diff[k]:+.4f}" for k in GAINS),
                               *(signs(diff, k) for k in GAINS), f"{diff['agree']}/{n}", f"{diff['both']}/{n}"])
    g = geometry(records, PROJECTIONS)
    rank = "、".join(f"{m} {v:.3f}" for m, v in zip(MODES, g["ranks"], strict=True))
    return [
        f"## {title} · {n} 次切换",
        f"[逐次切换与逐层结果]({tag}.md) · [逐任务 CE]({tag}-tasks.csv) · [原始数值记录]({tag}.json.gz)",
        f"**ours 实测**　{findings[0]}。{findings[1]}。旧题按 token 加权。",
        f"以 `{records[0]['arm']}` 的阶段末权重为起点，采用{training_kind(data['manifest'])}训练。"
        f"{n} 个检查点各有 48/48 个 DualGPM "
        "子空间哈希与训练时相同，最大残差能量误差为 0。",
        table("比例 方案 预测新 实测新 旧T 旧M 新中位数 预测± 新± 旧T± 旧M± 同号 双降", macro),
        "### ours 减去各对照",
        "先在相同检查点和预算下相减，再按切换等权平均。正差表示 ours 的下降量更大。"
        "同序要求预测差和实测新题差严格同号。双优要求新题差和旧 T 差都严格为正。",
        table("比例 对照 预测差 新差 旧T差 旧M差 预测± 新± 旧T± 旧M± 同序 双优", paired),
        "### 预算与投影",
        table("比例 方案 预算 含岭代价 纯响应 纯响应占预算", budgets),
        f"{g['count']} 个投影与切换组合中，ours 的单位代价预测收益严格高于 tied、pooled 的次数"
        f"分别为 {g['wins'][0]}、{g['wins'][1]}。各方案有效秩均值为 {rank}。"
        f"受保护梯度能量占比均值为 {g['blocked_fraction']:.2%}，分轮离散度为 {g['depth_dispersion']:.4f}，"
        f"相干度为 {g['coherence']:.4f}。"
    ]


def geometry_table(groups):
    rows = []
    for label, data in groups:
        rows.append([label, f"{data['protected_dim']:.1f}", f"{data['blocked_fraction']:.2%}",
                     f"{data['depth_dispersion']:.4f}", f"{data['coherence']:.4f}",
                     "/".join(f"{v:.2f}" for v in data["ranks"]), *(f"{v:.4f}" for v in data["predicted"])])
    return table("范围 保护维数 梯度占比 离散度 相干度 秩 ours tied pooled", rows)


def destructive(records):
    return [sum(p["blocked_fraction"]>0. and p["coherence"]<.25
                for p in r["proposals"]["ours"].values()) for r in records]


def details(tag, records, rows):
    counts = destructive(records)
    title = tag.split("-")[-1].upper()
    panels = []
    for record in records:
        b = record["baseline"]
        old = b["per_task"][:-1]
        panels.append([record["stage"], record["task"], record["calibration_tokens"],
                       f"{len(record['panel'][-1])}/{b['new_tokens']}",
                       f"{sum(c['rows'] for c in old)}/{b['old_tokens']}", f"{b['new_ce']:.4f}",
                       f"{b['old_ce']:.4f}", f"{fmean(c['ce'] for c in old):.4f}"])
    parts = [
        f"# {title} · 256k 静态 InfLoRA 上的逐次预测",
        f"[汇总与计算口径](README.md) · [逐任务更新前后 CE]({tag}-tasks.csv) · [完整数值记录]({tag}.json.gz)",
        "## 更新前的同题基线",
        "第 k 项任务使用学完第 k−1 项时的模型。标定列为当前 128 条训练记录的监督 token 数。"
        "新题与旧题列给出离线打分的题数和监督 token 数。旧 T 按 token 加权，旧 M 按旧任务等权。",
        table("k 当前任务 标定 新题 旧题 新CE 旧T 旧M", panels),
        "以下下降量为更新前减更新后，正值有利。同号比较当前标定集的预测下降量与独立新题实测下降量。"
        "预算、含岭代价与纯响应均对 48 个投影求和。"
    ]
    for fraction in FRACTIONS:
        lines = []
        for r in rows:
            if r["fraction"] == fraction:
                lines.append([r["stage"], TASKS[tag][r["stage"]-1], r["mode"], *(f"{r[k]:+.4f}" for k in GAINS),
                              "是" if r["predicted"] * r["new"] > 0 else "否",
                              *(f"{r[k]:.5f}" for k in ("budget", "spent", "response"))])
        parts.extend([f"## 预算比例 {scale(fraction)}",
                      table("k 当前任务 方案 预测新 实测新 旧T 旧M 同号 预算 含岭代价 纯响应", lines)])
    parts.extend([
        "## 保护空间中的梯度和输入",
        "梯度占比是四轮投影到保护空间后的梯度平方和除以原梯度平方和。"
        "离散度是各轮保护空间内输入二阶矩偏离轮均值的平方和除以原二阶矩的平方和。"
        "相干度是各轮投影梯度之和的平方范数除以四倍的各轮平方范数之和。"
        "相干度同时受轮间范数差异和方向夹角影响。归档字段 `cancellation` 在梯度非零时等于 1 减相干度，"
        "即相对于各轮总能量的轮间离差。当保护空间内的梯度非零时，只有相干度小于 1/4 才表示"
        "各轮梯度之间的两两内积之和为负。",
        f"全部 {48*len(records)} 个投影与切换组合中，有 {sum(counts)} 个的两两内积之和为负。"
        "下表以每次切换的 48 个投影为分母。",
        table("k 当前任务 内积和为负的投影数", [[r["stage"],r["task"],n]
                                   for r,n in zip(records,counts,strict=True)]),
        "秩依次给出 ours、tied、pooled 的平均有效秩。末三列为 10⁻⁵ 档的单投影平均预测下降量，"
        "10⁻⁴ 档乘以 √10。每个切换和投影只计一次。各层独立的实测下降量无法由整模型前向分解。",
        "### 各次切换，48 个投影等权",
        geometry_table([(f"k={r['stage']}", geometry([r], PROJECTIONS)) for r in records]),
        "### 每层 Q 和 V，各次切换等权",
        geometry_table([(f"{i}.{kind.upper()}", geometry(records, [f"core.{i}.{kind}_proj"]))
                        for i in range(24) for kind in "qv"]),
        "## 校验依据",
        f"日程 SHA-256 为 `{records[0]['schedule']}`。训练配置 SHA-256 为 `{records[0]['signature']}`。",
        table("来源 SHA-256", [(f"`{name}`", f"`{key}`") for name, key in sorted(records[0]["sources"].items())]),
    ])
    return "\n\n".join(parts) + "\n"


INTRO = """# 一阶预测与独立样本的末轮交叉熵

[实验协议](../../README.md) · [局部最优性的条件](../../../../docs/studies/depth-reuse/method.md)

在 Ouro-1.4B 原生四轮、种子 101、256k 样本暴露的静态 InfLoRA 轨迹上，每次切换都临时插入一个秩至多 2 的分支。ours 使用逐轮输入方向和逐轮历史二阶矩，tied 共享输入方向，pooled 只合并历史二阶矩。各方案共享输出列空间的秩上限。候选及预算在离线打分前固定，打分后立即移除。

**下降量均为更新前减更新后。** 预测新是当前任务 128 条训练标定记录上的一阶下降量。实测新使用与标定集分离的固定训练题，最多 64 条。每个旧任务最多取 16 条，也与本任务的 128 条标定题互斥。旧题曾参与原轨迹训练。离线预测时重建各项结束时的统计，旧题打分只用于诊断。后续顺序训练只读取当前任务样本和历史统计量，不回放旧例，也不按这些下降量选步长。

实测为 BF16 前向、末轮教师强制交叉熵，单位为 nat/监督 token，含 EOS。旧 T 把所有旧题的监督 token 合并加权，旧 M 先对每个旧任务按监督 token 计算 CE，再把任务等权平均。下降量均先在每次切换内计算，再对切换等权平均。另列实测新题下降量的中位数。± 列依次给出严格正、零、严格负的次数，按舍入前的数值判断。同号要求预测与实测新题下降量严格同号，双降要求新题与旧 T 的 CE 均严格下降。

每个投影的预算等于历史输出能量乘以表中比例。含岭代价按转成 BF16 之前的 FP32 因子核算。纯响应按求解时的分轮二阶矩计算，不含岭项。纯响应占比先逐次除以该次预算再平均。预测使用局部线性近似，代理预算约束的是固定历史输入上的响应。它不保证独立样本的 CE 降低，也不约束后续 AdamW 训练或生成得分。"""

REBUILD = """## 离线复算

在仓库根目录用 Python 3.11 或更高版本执行 `python -m experiments.depth_reuse.forecast_report --check`，去掉 `--check` 即可重建表格。只需标准库和仓库内的压缩记录、源码及长度表。复算核对日程、校准和评分编号、各项监督 token 数、重放记录、源码哈希、逐投影代价与预测值，再由逐任务 CE 重算下降量。它不会重新运行模型。

在已有预测与静态检查点的数据机上，每次只导入一套完整基准，保留其余已归档结果。将 `LOOPLORA_DATA` 设为数据根目录。CRG 使用原生训练的 inflora-adam，TRACE 只接受去补齐训练的静态 InfLoRA。按基准选择命令。

```bash
bash experiments/depth_reuse/run.sh cpu forecast_report --archive ouro-crg
DEPTH_REUSE_ROOT="$LOOPLORA_DATA/depth-reuse-ouro-packed-101" bash experiments/depth_reuse/run.sh cpu forecast_report --archive ouro-trace
```

导入会核对实际检查点的 SHA-256。归档保留样本行号、原始数值与哈希，不含提示文本、答案或机器路径。"""


def run(out=REPORT, *, check=False):
    index, files = [INTRO], {}
    for tag in TASKS:
        path = out / f"{tag}.json.gz"
        if not path.exists():
            require(not any((out / f"{tag}{suffix}").exists() for suffix in (".md", "-tasks.csv")),
                    f"Missing archive for {tag}")
            continue
        data = load(path)
        rows = audit(tag, data)
        records = data["rows"]
        index.extend(summary_section(tag, data, rows))
        files[f"{tag}.md"] = details(tag, records, rows)
        files[f"{tag}-tasks.csv"] = tasks_csv(records)
    require(files, "No forecast archive found")
    files["README.md"] = "\n\n".join([*index, REBUILD]) + "\n"
    for name, content in files.items():
        path = out / name
        if check:
            require(path.exists() and path.read_bytes() == content.encode(), f"Stale forecast report: {name}")
        else:
            path.write_bytes(content.encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--archive", choices=TASKS, help="Import a complete 256k forecast from the data volume")
    mode.add_argument("--check", action="store_true", help="Verify the archived reports without writing")
    args = cli.parse_args()
    if args.archive:
        archive(args.archive, REPORT)
    run(check=args.check)

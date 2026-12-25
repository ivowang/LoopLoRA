"""Offline dev-slice checks on the measured queues. No test examples or GPU calls."""
from collections import Counter
import csv
import math
from statistics import fmean
from types import SimpleNamespace

from looplora.backends import model_snapshot
from looplora.scoring import score_task
from experiments.working_memory.report import csv_file, table
from . import protocol as p, rollback, throughput, throughput_report as report
from .result_view import LABELS, OUTPUT, equal


def decode(record, tokenizer):
    texts = []
    for ids, (tokens, text, _, size) in zip(record["generated_ids"], record["outputs"], strict=True):
        if (not ids or len(ids) != size or any(type(n) is not int or n < 0 for n in ids)
                or p.digest(ids) != tokens):
            raise ValueError("Token IDs differ from timed output.")
        s = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if p.digest(s) != text:
            raise ValueError("Different CPU decode after generation.")
        texts.append(s)
    return texts


def pairs(modes):
    if not modes or modes[0] != "original" or modes != modes[::-1]:
        raise ValueError("Need counterbalanced repeats with the same baseline.")
    group = {k: [i for i, x in enumerate(modes) if k == x] for k in dict.fromkeys(modes)}
    if any(len(v) != 2 for v in group.values()):
        raise ValueError("Expected two measurements per condition.")
    for mode, ids in group.items():
        if mode != "original":
            yield "original", mode, group["original"], ids
        yield "repeat", mode, ids[:1], ids[1:]


def scored_pairs(tasks, left, right, copies):
    """Each task list is repeated as a whole within its own block of requests."""
    expected = copies * sum(map(len, tasks.values()))
    if (not left or len(left) != len(right) or copies < 1
            or any(len(x) != expected for x in [*left, *right])):
        raise ValueError("Missing requests or paired rounds.")
    out, start = [], 0
    for name, rows in tasks.items():
        n = len(rows)
        per_row = []
        for i, row in enumerate(rows):
            scores = {}
            for a, b in zip(left, right, strict=True):
                for j in range(copies):
                    pos = start + j * n + i
                    x, y = a[pos], b[pos]
                    for s in (x, y):
                        if s not in scores:
                            v = score_task(name, [s], [row])
                            if not 0 <= v <= 1:
                                raise ValueError("Score outside unit interval.")
                            scores[s] = v
                    per_row.append((i, x != y, scores[x], scores[y]))
        up = sum(b > a for _, _, a, b in per_row)
        down = sum(b < a for _, _, a, b in per_row)
        out.append(dict(task=name, unique=n, pairs=len(per_row),
                        unique_text=len({i for i, changed, _, _ in per_row if changed}),
                        unique_score=len({i for i, _, a, b in per_row if a != b}),
                        text_changes=sum(changed for _, changed, _, _ in per_row),
                        higher=up, lower=down, score_changes=up + down,
                        score_delta=100 * fmean(b - a for _, _, a, b in per_row)))
        start += n * copies
    return out


def copy_differences(tasks, first, copies):
    """Count a prompt once if any of its copies within the first window differ."""
    baseline = []
    for group in tasks.values():
        start = len(baseline)
        baseline.extend(first[start:start + len(group)] * copies)
    rows = scored_pairs(tasks, [baseline], [first], copies)
    return [dict(task=r["task"], prompts=r["unique"], differing_text=r["unique_text"],
                 differing_score=r["unique_score"]) for r in rows]


def combine(rows):
    """Change rates count request pairs. The score delta weights tasks equally."""
    total = {k: sum(row[k] for row in rows) for k in
             ("unique", "pairs", "unique_text", "unique_score", "text_changes", "score_changes",
              "higher", "lower")}
    if (not 0 <= total["unique_score"] <= total["unique_text"] <= total["unique"] <= total["pairs"]
            or not 0 <= total["score_changes"] <= total["text_changes"] <= total["pairs"]):
        raise ValueError("Invalid output comparison counts.")
    return total | dict(text_pct=100 * total["text_changes"] / total["pairs"],
                        score_pct=100 * total["score_changes"] / total["pairs"],
                        score_delta=fmean(r["score_delta"] for r in rows))


def bucket(counts):
    hist = {int(k): v for k, v in counts.items()}
    throughput.occupancy(hist)
    return {"n_1_16": sum(v for n, v in hist.items() if n <= 16),
            "n_17_64": sum(v for n, v in hist.items() if 17 <= n <= 64),
            "n_65_127": sum(v for n, v in hist.items() if 65 <= n < 128),
            "n_128": hist.get(128, 0)}


def decomposition(a, b):
    if a["requests"] != b["requests"] or min(x[k] for x in (a, b) for k in ("seconds", "steps", "requests")) <= 0:
        raise ValueError("Scheduling comparison requires identical request counts.")
    first, second = (1000 * x["seconds"] / x["steps"] for x in (a, b))
    ratio = a["steps"] / b["steps"]
    speedup = a["seconds"] / b["seconds"]
    equal(speedup, ratio * first / second)
    return dict(orig_ms=first, mode_ms=second, steps_ratio=ratio, speedup=speedup)


def inspect(model, bench, arm, tokenizer, receipt, archive):
    cfg, _, rows, binding, profile = throughput.plan(model, bench, arm)
    data = p.read(throughput.ROOT / model / bench / arm / "complete.json")
    signed = data.pop("sha256")
    panel = rollback.sd.prepare(SimpleNamespace(tokenizer=tokenizer, config=cfg), rows)
    if (p.digest(data) != signed or signed != receipt["sha256"] or profile != data["profile"]
            or rollback.panel_receipt(panel, binding) != data["inputs"]):
        raise ValueError("The regraded development prompts or timing receipts changed.")
    runs = data["runs"]
    limits = [profile["limits"][t] for t, group in rows.items() for _ in range(len(group) * throughput.COPIES)]
    times = report.aggregate(report.measurements(profile, runs, limits))
    by_mode = {x["mode"]: x for x in times}
    texts = [decode(r, tokenizer) for r in runs]
    tag = dict(model=model, bench=bench, arm=arm)
    summary, tasks, batch, copies = [], [], [], []
    for reference, mode, left, right in pairs([r["mode"] for r in runs]):
        result = scored_pairs(rows, [texts[i] for i in left], [texts[i] for i in right], throughput.COPIES)
        joined = combine(result)
        if reference == "original":
            equal(joined["text_pct"], by_mode[mode]["text_change_pct"])
        else:
            equal(joined["text_changes"], by_mode[mode]["repeat_text"])
            copies.extend(tag | dict(mode=mode) | item for item in
                          copy_differences(rows, texts[left[0]], throughput.COPIES))
        base = tag | dict(comparison=reference, mode=mode)
        summary.append(base | joined)
        tasks.extend([base | item for item in result])
    for k, current in by_mode.items():
        hist = Counter()
        for r in runs:
            if r["mode"] == k:
                hist.update(r["scheduled"])
        group = bucket(hist)
        equal(sum(group.values()), current["steps"])
        for col in ("steps", "seconds", "requests_per_step", "gpu_pct", "speedup", "text_change_pct", "repeat_text"):
            equal(current[col], float(archive[model, bench, arm, k][col]))
        batch.append(tag | dict(mode=k, steps=current["steps"], **group,
                                **decomposition(by_mode["original"], current)))
    return summary, tasks, batch, copies


def render(summary, batch):
    doc = ["# 调度步数与输出变化",
           "[吞吐量与设备采样](throughput.md) · [协议](../../../docs/studies/cross-loop-operators/throughput.md) · "
           "[批量分布](scheduling-steps.csv) · [输出对比](scheduling-scores.csv) · [逐任务分解](scheduling-tasks.csv)",
           "每个检查点比较历史与新调度，两次同序配对。开发调参片只用于检查工程差异。每条提示每次出现四遍，"
           "复制的请求相关，不能当成独立样本。原始调度同样使用四倍负载。时间与分数均不能替代正式全量测试。",
           "原步数 / 新步数乘以原单步毫秒 / 新单步毫秒得到墙钟倍速。单步毫秒用整段耗时除以非空调度步数，"
           "包含提交、批间等待和收集结果。小批表示本步调度不超过 16 个请求，满批表示 128 个。",
           "改文和改分按配对请求数计算。独立提示列把同一题的八次对照合为一次，只要任何一次评分不同就计入。"
           "均分变化用新调度减历史调度，先对同一任务内各次请求取均值，再对任务等权，单位为百分点。"
           "TRACE 使用严格计分。另在 CSV 中报告同调度第二次减第一次的差异。所有评分均在计时外由 CPU 复算。"]
    for model in ("inkling", "ouro"):
        for bench in ("trace", "crg"):
            timings = [r for r in batch if (r["model"],r["bench"]) == (model,bench)]
            comparisons = [r for r in summary if (r["model"],r["bench"],r["comparison"]) == (model,bench,"original")]
            doc += [f"## {model.title()} · {bench.upper()}",
                    table(["方法", "调度", "非空步数", "小批 %", "满批 %", "单步 ms", "原步数 / 新步数", "倍速"],
                          [[LABELS[r["arm"]], report.NAMES[r["mode"]], r["steps"],
                            *[f"{100*r[k]/r['steps']:.2f}" for k in ("n_1_16", "n_128")],
                            *[f"{r[k]:.2f}" for k in ("mode_ms", "steps_ratio", "speedup")]] for r in timings], 2),
                    table(["方法", "调度", "配对请求", "改文 %", "改分 %", "改分的独立提示", "均分变化"],
                          [[LABELS[r["arm"]], report.NAMES[r["mode"]], r["pairs"],
                            f"{r['text_pct']:.2f}", f"{r['score_pct']:.2f}", f"{r['unique_score']} / {r['unique']}",
                            f"{r['score_delta']:+.3f}"] for r in comparisons], 2)]
    return "\n\n".join(doc) + "\n"


def index(rows, key, count):
    values = {key(r): r for r in rows}
    if len(rows) != count or len(values) != count:
        raise ValueError("Missing or duplicate engineering measurements.")
    return values


def main():
    from transformers import AutoTokenizer

    receipts = index(p.read(OUTPUT / "throughput-receipts.json"),
                     lambda r: (r["profile"]["model"], r["profile"]["bench"], r["profile"]["arm"]), 8)
    with (OUTPUT / "throughput.csv").open() as f:
        archive = index(list(csv.DictReader(f)), lambda r: (r["model"], r["bench"], r["arm"], r["mode"]), 20)
    summary, tasks, batch, copies = [], [], [], []
    for m in ("inkling", "ouro"):
        cfg = p.recipe(m, "trace", "lag")
        tok = AutoTokenizer.from_pretrained(str(model_snapshot(m, cfg.cache_dir)),
                                           local_files_only=True, trust_remote_code=m == "ouro")
        for b in ("trace", "crg"):
            for a in throughput.ARMS:
                for dest, part in zip((summary, tasks, batch, copies), inspect(m, b, a, tok, receipts[m, b, a], archive),
                                      strict=True):
                    dest.extend(part)
    if ((len(summary),len(tasks),len(batch),len(copies)) != (32,288,20,180)
            or sum(r["prompts"] for r in copies) != 11090
            or not all(0 <= r["differing_score"] <= r["differing_text"] <= r["prompts"] for r in copies)
            or sum(r["pairs"] for r in summary if r["comparison"] == "original") != 53232
            or sum(r["pairs"] for r in summary if r["comparison"] == "repeat") != 44360
            or not all(math.isfinite(r["score_delta"]) for r in summary)):
        raise ValueError("Incomplete scheduling measurements.")
    for name, result in (("steps",batch), ("tasks",tasks), ("scores",summary), ("copies",copies)):
        csv_file(OUTPUT / f"scheduling-{name}.csv", result)
    (OUTPUT / "scheduling.md").write_text(render(summary, batch))


if __name__ == "__main__":
    main()

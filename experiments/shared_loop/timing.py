"""Read-only timing breakdown for the 20 original stagewise evaluation streams."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from statistics import fmean

from . import protocol as p
from .fixed_inputs import ARMS, LABEL, OUTPUT, csv_file, table


def align(seq,marker,tasks):
    depth,stage = [marker["binding"][k] for k in ("depth","stage")]
    if (len(seq)!=len(tasks)*2+1 or seq[-1]["event"]!="evaluation_complete"
            or seq[-1]["stage"]!=stage or seq[-1]["seconds"]!=marker["seconds"]):
        raise ValueError("Unmatched stage timing.")
    rows = []
    for i,task in enumerate(tasks):
        g,e = seq[2*i:2*i+2]
        score = marker["scores"][task]
        if (e!=dict(event="evaluation",depth=depth,task=task,**score) or g["event"]!="vllm_generation"
                or (g["depth"],g["task"],g["requests"])!=(depth,task,score["count"])
                or not 0 < g["seconds"] <= score["seconds"] or not math.isclose(
                    g["generated_tokens_per_second"],g["generated_tokens"]/g["seconds"])):
            raise ValueError("Generation event differs from the committed score record.")
        rows.append({k:g[k] for k in ("task","requests","generated_tokens","prompt_tokens","seconds")} |
                    {"forwards":marker["calls"][task].get("forwards")})
    return rows


def aggregate(rows):
    r = {k:sum(v[k] for v in rows) for k in ("requests","generated_tokens","prompt_tokens","seconds")}
    if len({row["forwards"] is None for row in rows})!=1:
        raise ValueError("Incomplete forward counters.")
    n = sum(row["forwards"] or 0 for row in rows)
    return r | dict(forwards=n or None,tokens_per_second=r["generated_tokens"]/r["seconds"],
                    requests_per_second=r["requests"]/r["seconds"],
                    emitted_per_forward=r["generated_tokens"]/n if n else None)


def collect(model,bench,arm):
    base = p.ROOT/model/bench/arm
    tasks = p.order(p.recipe(model,bench,arm),bench)
    data,stages = [],[]
    logs = sorted((p.ROOT/"logs").glob(f"{model}-{bench}-{arm}-evaluate-*.log"))
    for log in logs:
        first,last = map(int,log.stem.split("-evaluate-")[-1].split("-"))
        seq = [json.loads(line) for line in log.read_text().splitlines()
               if line.startswith(('{"event": "vllm_generation"', '{"event": "evaluation"','{"event": "evaluation_complete"'))]
        length = 2*len(tasks)+1
        if len(seq) != (last-first+1)*length:
            raise ValueError("Audit interrupted or duplicate generation before reporting time.")
        for j in range(first,last+1):
            marker = p.read(base/"evaluation"/f"stage-{j}.json")
            pos = (j-first)*length
            data.extend(align(seq[pos:pos+length],marker,tasks))
            stages.append(marker["seconds"])
    if len(stages)!=len(tasks) or len({r["task"] for r in data})!=len(tasks):
        raise ValueError("Missing evaluation timing.")
    tag = dict(model=model,bench=bench,arm=arm)
    by_task = [tag | {"task":t} | aggregate([r for r in data if r["task"]==t]) for t in tasks]
    return tag | dict(engines=len(logs),stage_seconds=sum(stages)) | aggregate(data),by_task


def samples():
    """Optional NVML spot checks. Keep only aggregates from each observed job window."""
    groups = defaultdict(list)
    for path in sorted((p.ROOT/"throughput").glob("*[0-9].csv")):
        with path.open() as f:
            for r in csv.DictReader(f):
                groups[(path.stem,r["gpu"],r["job"])].append(r)
    output = []
    for (sample,gpu,job),rows in groups.items():
        def stamp(row):
            return datetime.fromtimestamp(float(row["stamp"]),tz=timezone.utc).isoformat(timespec="milliseconds")
        output.append(dict(window=sample,gpu=gpu,job=job,start=stamp(rows[0]),end=stamp(rows[-1]),n=len(rows),
                           **{k:fmean(float(r[k]) for r in rows) for k in
                              ("util_pct","busy_mem_pct","power_w","sm_mhz","cpu_pct")}))
    if output:
        csv_file(OUTPUT/"timing-nvml.csv",output)


def main():
    all_rows,details = [],[]
    for m in p.MODELS:
        for b in p.BENCHES:
            for a in ARMS:
                row,parts = collect(m,b,a)
                all_rows.append(row)
                details.extend(parts)
    if sum(r["requests"] for r in all_rows)!=1023520 or len(details)!=180:
        raise ValueError("Incomplete request counts for the 20 trajectories.")
    csv_file(OUTPUT/"timing.csv",all_rows)
    csv_file(OUTPUT/"timing-tasks.csv",details)
    samples()
    doc = ["# 原始评测的生成耗时", "[调度设置](../../../docs/studies/cross-loop-operators/throughput.md) · [按方法汇总](timing.csv) · [逐任务](timing-tasks.csv)",
           "本次 20 条新训练轨迹共 1,023,520 道次。对齐每个阶段的 vLLM 生成日志和已核验的评分回执。生成时间含调度、预填充和解码。阶段时间另含装载适配权重、分词、评分和写盘。两者都在引擎就绪后开始，按单卡耗时求和。多卡并行时总和大于墙钟时间。",
           "每次前向返回的 token 数用实际返回数除以执行完整原生循环的物理调用数，包含预填充与异步调度开销。它与纯解码时的并发数不同。仅保护 SD-LoRA 不安装跨轮计数钩子，调用数留空。各组输出长度可能不同。"]
    for m in p.MODELS:
        for b in p.BENCHES:
            sub = [r for r in all_rows if r["model"]==m and r["bench"]==b]
            doc += [f"## {m.title()} · {b.upper()}", table(
                ["配置","阶段分钟","生成分钟","生成 token","token/s","请求/s","token/前向"],
                [[LABEL[r["arm"]],f'{r["stage_seconds"]/60:.1f}',f'{r["seconds"]/60:.1f}',r["generated_tokens"],
                  f'{r["tokens_per_second"]:.1f}',f'{r["requests_per_second"]:.1f}',
                  f'{r["emitted_per_forward"]:.1f}' if r["forwards"] else "—"] for r in sub])]
    (OUTPUT/"timing.md").write_text("\n\n".join(doc)+"\n")


if __name__ == "__main__":
    main()

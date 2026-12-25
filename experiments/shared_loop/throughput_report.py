"""Verify and summarize the paired offline vLLM timing runs without per-prompt exports."""
import math
from statistics import median

from experiments.working_memory.report import csv_file, table
from . import throughput as t, protocol as p
from .fixed_inputs import LABEL, OUTPUT

NAMES = {"original":"历史", "task":"逐任务补位", "pool":"合并补位"}


def measurements(profile, saved, limits):
    model, bench, arm = [profile[k] for k in ("model","bench","arm")]
    size = profile["unique"]*profile["copies"]
    if (profile["order"] != t.sequence(model,arm) or [r["mode"] for r in saved] != profile["order"]
            or len(limits) != size):
        raise ValueError("Missing request budgets or timing runs.")
    originals = (saved[0]["outputs"], saved[-1]["outputs"])
    first, rows = {}, []
    for j,record in enumerate(saved,1):
        stats,mode,outputs,calls = [record[k] for k in ("stats","mode","outputs","calls")]
        if (any(not math.isfinite(x) or x <= 0 for x in stats.values()) or stats["gpu_pct"] > 100
                or any(len(ids)!=64 or len(text)!=64 or stop not in ("length","stop") or not 0 < n <= cap
                       or (stop=="length" and n!=cap)
                       for (ids,text,stop,n),cap in zip(outputs,limits,strict=True))):
            raise ValueError("Malformed measurements or completions.")
        hist, single = [{int(k):v for k,v in record[key].items()} for key in ("scheduled","single")]
        if any(v > hist.get(k,0) for k,v in single.items()):
            raise ValueError("One-token schedule not contained in the measured steps.")
        occupancy = t.occupancy(hist)
        t.verify_steps(model,arm,calls,occupancy["steps"],size)
        baseline = originals[int(mode in first)]
        repeat = t.differences(first.setdefault(mode,outputs),outputs)
        rows.append(dict(model=model,bench=bench,arm=arm,index=j,mode=mode,requests=size,
                         tokens=sum(o[3] for o in outputs), **stats, **occupancy,
                         single_steps=sum(single.values()),
                         single_requests_per_step=t.occupancy(single)["requests_per_step"],
                         **t.differences(baseline,outputs), **{"same_mode_"+k:v for k,v in repeat.items()}))
    return rows


def aggregate(rows):
    result = []
    for mode in dict.fromkeys(r["mode"] for r in rows):
        runs = [r for r in rows if r["mode"] == mode]
        if len(runs) != 2:
            raise ValueError("Need two measurements for every mode.")
        def total(k):
            return sum(r[k] for r in runs)
        def avg(k,w):
            return sum(r[k]*r[w] for r in runs)/total(w)
        tm = total("seconds")
        if not result:
            base = tm
        diff = {k+"_change_pct":100*total(k+"_changes")/total("requests") for k in ("token","text","stop")}
        result.append(dict(model=rows[0]["model"],bench=rows[0]["bench"],arm=rows[0]["arm"],mode=mode,
                           requests=total("requests"),seconds=tm,speedup=base/tm,
                           requests_per_second=total("requests")/tm,tokens_per_second=total("tokens")/tm,
                           gpu_pct=avg("gpu_pct","samples"),power_w=avg("power_w","samples"),
                           cpu_cores=total("cpu_seconds")/tm,
                           peak_allocated_mib=max(r["peak_allocated_mib"] for r in runs),
                           steps=total("steps"),requests_per_step=avg("requests_per_step","steps"),
                           single_requests_per_step=avg("single_requests_per_step","single_steps"),
                           small_pct=avg("small_pct","steps"),full_pct=avg("full_pct","steps"),
                           **diff,repeat_size=runs[0]["requests"],repeat_tokens=total("same_mode_token_changes"),
                           repeat_text=total("same_mode_text_changes"),repeat_stop=total("same_mode_stop_changes")))
    return result


def public_receipt(data, signature, serial):
    fields = {"profile", "gpu", "hardware", "inputs", "prompt_tokens", "versions", "latency"}
    if set(data) != fields or len(serial) != 32:
        raise ValueError("Unexpected measurement fields in public receipt.")
    return data | dict(sha256=signature,one_token_p50_ms=median(serial),one_token_p95_ms=serial[30])


def check(model,bench,arm):
    _,_,rows,_,profile = t.plan(model,bench,arm)
    data = p.read(t.ROOT/model/bench/arm/"complete.json")
    signature = data.pop("sha256")
    if (signature != p.digest(data) or data["profile"] != profile or data["gpu"] not in range(4)
            or len(data["latency"]) != 32 or not data["prompt_tokens"] > 0):
        raise ValueError("Different plan or throughput record.")
    limits = [profile["limits"][task] for task,g in rows.items() for _ in range(len(g)*t.COPIES)]
    serial = sorted(ms for n,ms in data["latency"] if n>0 and math.isfinite(ms) and ms>0)
    if len(serial) != 32:
        raise ValueError("Missing one-token measurements.")
    details = measurements(profile,data.pop("runs"),limits)
    return details, public_receipt(data, signature, serial)


def main():
    receipts,items,abbreviated = [],[],[]
    for model in ("inkling","ouro"):
        for bench in ("trace","crg"):
            paired = set()
            for arm in t.ARMS:
                rows,meta = check(model,bench,arm)
                paired.add((meta["inputs"],meta["prompt_tokens"],p.digest(meta["versions"]),meta["hardware"]))
                receipts.append(meta)
                items.extend(rows)
                abbreviated.extend(aggregate(rows))
            if len(paired)!=1:
                raise ValueError("Different prompts, software or device model.")
    if len(items)!=40 or len(abbreviated)!=20 or sum(r["requests"] for r in items)!=88720:
        raise ValueError("Incomplete engineering measurements.")
    csv_file(OUTPUT/"throughput-windows.csv",items)
    csv_file(OUTPUT/"throughput.csv",abbreviated)
    p.run.write_json(OUTPUT/"throughput-receipts.json",receipts)
    lines = ["# vLLM 离线请求调度实测",
             "[实验口径](../../../docs/studies/cross-loop-operators/throughput.md) · [两次合计](throughput.csv) · [单次计时](throughput-windows.csv) · [来源与单请求延迟](throughput-receipts.json)",
             "仅使用调参片。Ouro 和 Inkling 均使用原生深度、eager 与同一末阶段权重。每条提示在负载内出现四次，每种调度计时两次。每张表中同一方法使用同一张卡。速度比为两次历史耗时之和除以两次当前耗时之和。包含预填充、生成和调度，排除加载、输入分词和文本解码。token/s 只计实际返回的 token。",
             "请求/步是所有非空调度步的均值，单词元步一列限于每个请求各调度一个 token 的步。小批表示不超过 16 个请求。GPU 是 NVML 的设备利用率，不能解释为峰值算力比例。改词、改文和停止分别相对同次序的历史调度统计。历史行自身的这三列留空。重复差异是同调度前后两次输出 token 序列不同的请求数与配对请求总数。文本分歧不等同于判分变化。"]
    for model in ("inkling","ouro"):
        for bench in ("trace","crg"):
            rows = [r for r in abbreviated if (r["model"],r["bench"]) == (model,bench)]
            lines.extend([f"## {model.title()} · {bench.upper()}",
                          table(["方法","调度","倍速","请求/s","token/s","GPU %","CPU 核","请求/步","单词元步","小批 %"],
                                [[LABEL[r["arm"]],NAMES[r["mode"]],*[f"{r[k]:.2f}" for k in
                                  ("speedup","requests_per_second","tokens_per_second","gpu_pct","cpu_cores",
                                   "requests_per_step","single_requests_per_step","small_pct")]] for r in rows],2),
                          table(["方法","调度","请求总数","改词 %","改文 %","停止 %","重复差异","峰值 MiB"],
                                [[LABEL[r["arm"]],NAMES[r["mode"]],r["requests"],*[f"{r[k]:.3f}" if r["mode"] != "original" else "—" for k in
                                  ("token_change_pct","text_change_pct","stop_change_pct")],
                                  f"{r['repeat_tokens']} / {r['repeat_size']}",round(r["peak_allocated_mib"])] for r in rows],2)])
    (OUTPUT/"throughput.md").write_text("\n\n".join(lines)+"\n")


if __name__ == "__main__":
    main()

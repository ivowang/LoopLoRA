"""Account for one successful four-GPU run, including process launch and barriers."""
from collections import Counter
from datetime import datetime
import re

from .figures import read_csv
from .protocol import CORE, ROOT, digest, read
from .result_view import OUTPUT, equal
from experiments.working_memory.report import csv_file, table

KINDS = ("train", "audit", "evaluate", "control")
TAG = re.compile(r"(ouro|inkling)-(trace|crg)-(.+)-(train|audit|evaluate|control)(?:-(\d+)-(\d+))?")


def parse(lines, release):
    first, *body, last = [line.split() for line in lines]
    if first[1:] != ["release", release] or last[1:3] != ["complete", "formal"]:
        raise ValueError("Expected a single signed run with a completion record.")
    start = datetime.fromisoformat(first[0])
    def elapsed(s):
        return int((datetime.fromisoformat(s) - start).total_seconds())
    split, prior = None, 0
    jobs, active = [], {}
    for row in body:
        at = elapsed(row[0])
        if at < prior or at > elapsed(last[0]):
            raise ValueError("Non-monotonic time.")
        prior = at
        if row[1:] == ["all-audits-verified", release]:
            if active or split is not None:
                raise ValueError("Audit and test phases overlap.")
            split = at
            continue
        if len(row) != 5 or row[2] not in ("0","1","2","3") or row[1] not in ("start","finish"):
            raise ValueError("Unexpected queue event.")
        card, tag = int(row[2]), row[3]
        if row[1] == "start":
            if card in active:
                raise ValueError("Overlapping GPU leases.")
            active[card] = at, tag
            continue
        begin, label = active.pop(card, (None, None))
        match = TAG.fullmatch(tag)
        if row[4] != "0" or tag != label or match is None or at <= begin:
            raise ValueError("Mismatched, failed, or missing job.")
        m, b, arm, kind, lo, hi = match.groups()
        if (kind in KINDS[:2]) != (split is None) or (lo is not None) != (split is not None):
            raise ValueError("Wrong side of the audit boundary.")
        jobs.append(dict(gpu=card, model=m, benchmark=b, arm=arm, kind=kind, first=lo, last=hi,
                         start=begin, end=at, seconds=at-begin))
    if active or split is None or not 0 < split < elapsed(last[0]):
        raise ValueError("Unfinished or missing phase.")
    return sorted(jobs, key=lambda x: (x["start"], x["gpu"])), elapsed(last[0]), split


def summary(jobs, total, split):
    spans = []
    for phase, start, end in (("train_audit", 0, split), ("eval_controls", split, total), ("all", 0, total)):
        capacity = 4*(end-start)
        items = [j for j in jobs if start <= j["start"] < j["end"] <= end]
        used = sum(j["seconds"] for j in items)
        times = {k:sum(j["seconds"] for j in items if j["kind"] == k) for k in KINDS}
        spans.append(dict(phase=phase, jobs=len(items), elapsed=end-start, total=capacity, assigned=used,
                          unassigned=capacity-used, assigned_pct=100*used/capacity, **times))
    return spans


def validate(jobs):
    extra = "protect-sd-lora"
    expected = set()
    for bench, n, width in (("trace", 8, 2), ("crg", 10, 5)):
        for model in ("ouro", "inkling"):
            for arm in (*CORE, extra):
                for k in KINDS[:2]:
                    expected.add((model,bench,arm,k,None,None))
            for k, arms in (("evaluate", (*CORE, extra)),
                            ("control", ("sd-lora","final-fisher","ours-rank8") if model == "ouro" else ())):
                for a in arms:
                    for j in range(1, n+1, width):
                        expected.add((model,bench,a,k,str(j),str(j+width-1)))
    keys = Counter(tuple(j[k] for k in ("model","benchmark","arm","kind","first","last")) for j in jobs)
    if keys != Counter(expected):
        raise ValueError("Expected 20 trainings, 20 audits and 60+18 evaluation workers without retries.")
    times = read_csv("timing.csv")
    if len(times) != 20:
        raise ValueError("Missing generation records.")
    for r in times:
        subset = [j for j in jobs if j["kind"]=="evaluate" and
                  (j["model"],j["benchmark"],j["arm"])==(r["model"],r["bench"],r["arm"])]
        equal(len(subset), int(r["engines"]))
        if not 0 < float(r["seconds"]) <= float(r["stage_seconds"]) <= sum(j["seconds"] for j in subset):
            raise ValueError("Inconsistent process and generation windows.")
    return sum(float(r["seconds"]) for r in times), sum(float(r["stage_seconds"]) for r in times)


def main():
    release, = OUTPUT.glob("release-*.json")
    jobs, total, split = parse((ROOT / "formal.queue.log").read_text().splitlines(), digest(read(release)))
    generation, stage = validate(jobs)
    spans = summary(jobs, total, split)
    csv_file(OUTPUT / "queue-jobs.csv", jobs)
    csv_file(OUTPUT / "queue-times.csv", spans)
    hours = ("total", *KINDS, "unassigned")
    active = spans[-1]["evaluate"]
    doc = ["# 四卡主队列的时间分配",
           "[逐进程秒数](queue-jobs.csv) · [分段与总计](queue-times.csv) · "
           "[正式生成计时](timing.md) · [设备采样](../../../docs/studies/cross-loop-operators/throughput.md)",
           "从正式队列发布到全批复核结束。分界为全部训练及开发审计通过复核的时间点。"
           "训练和审计可同时在不同卡上运行，正式测试与同模式基线复测在分界后进行。"
           "日志时间精确到秒。逐进程记录给出相对发布时刻的秒数。卡时为 GPU 0–3 可用墙钟时间相加。",
           table(["时段","进程","墙钟小时","总卡时","训练","审计","新增测试","基线复测","未分配","分配率"],
                 [[label,s["jobs"],f"{s['elapsed']/3600:.3f}",*[f"{s[k]/3600:.3f}" for k in hours],
                   f"{s['assigned_pct']:.2f}%"] for label,s in zip(("训练和审计","测试和复测","合计"),spans,strict=True)]),
           f"20 条新增轨迹的 60 个测试进程共占用 {active/3600:.3f} 卡时。"
           f"其中生成 {generation/3600:.3f} 卡时，占进程总时长的 {100*generation/active:.2f}%。"
           f"其余阶段内工作 {(stage-generation)/3600:.3f} 卡时，阶段计时以外 {(active-stage)/3600:.3f} 卡时。"
           "后者包含启动、初始化、回收和队列轮询等开销。未分配部分包含批次之间等待、全批复核和最后几项的等待时间。",
           "分配率只统计队列中有运行进程的时间，进程可能在等待 CPU。设备忙碌比例由 NVML 单独采样，"
           "调度器每步安排的实际请求数在开发集上另测。不能从分配率推算两者或计算单元的峰值利用率。"]
    (OUTPUT / "queue-timing.md").write_text("\n\n".join(doc)+"\n")


if __name__ == "__main__":
    main()

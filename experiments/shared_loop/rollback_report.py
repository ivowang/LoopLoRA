"""Reconstruct dev-only generation effects from paired branch interventions."""
from itertools import permutations
import math
from statistics import fmean
from types import SimpleNamespace

import numpy as np

from experiments.working_memory.report import csv_file, table
from looplora import run
from looplora.backends import model_snapshot
from . import protocol as p, rollback as rb
from .fixed_inputs import LABEL, OUTPUT, compressed_csv
from .sd_report import check_tokens

FIELDS = ("entry","end","net","host","shared","interaction","remove_host_update",
          "remove_shared_update","old_amplitude","new_direction","shared_three","sd_interaction")
COLUMNS = ("00","01","10","11","000","001","010","011","100","101","110","111","full",*rb.FINAL)


def shapley(values,n):
    terms = [[] for _ in range(n)]
    for order in permutations(range(n)):
        key = "0"*n
        for j in order:
            nxt = key[:j]+"1"+key[j+1:]
            terms[j].append(values[nxt]-values[key])
            key = nxt
    out = list(map(fmean,terms))
    if not math.isclose(sum(out),values["1"*n]-values["0"*n],rel_tol=0.,abs_tol=1.e-10):
        raise ValueError("Order-averaged contributions do not add up.")
    return out


def credits(arm,values):
    if arm == "lag" or set(values) != set(rb.labels(arm,2,3)[:-1]) or not all(map(math.isfinite,values.values())):
        raise ValueError("Expected exact intervention scores for a full factorial.")
    first,last = values["0"*len(rb.end_cell(arm))],values[rb.end_cell(arm)]
    result = dict.fromkeys(FIELDS) | dict(entry=first,end=last,net=last-first)
    def interaction(v):
        return v["11"]-v["10"]-v["01"]+v["00"]
    if arm == "protect-sd-lora":
        a,b = shapley(values,2)
        result.update(old_amplitude=a,new_direction=b,sd_interaction=interaction(values),
                      host=last-first,remove_host_update=last-first)
        return result
    if arm == "lag-sd-lora":
        a,b,s = shapley(values,3)
        result.update(old_amplitude=a,new_direction=b,shared_three=s)
        values = {k:values[k[0]+k] for k in ("00","10","01","11")}
    h,s = shapley(values,2)
    result.update(host=h,shared=s,interaction=interaction(values),
                  remove_host_update=last-values["01"],remove_shared_update=last-values["10"])
    return result


def endpoint(cases,removal):
    """Resample entire paired prompts, with replacement independently within task."""
    if (len(cases)<2 or removal not in rb.FINAL or
            any(x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all()
                or x.min() < 0 or x.max() > 100 for x in cases.values())):
        raise ValueError("Expected paired complete and ablated dev scores for each task.")
    rng = np.random.default_rng(11)
    boots = np.zeros(2000)
    points = np.stack([x.mean(axis=0,dtype=np.float64) for x in cases.values()])
    effects = points[:,0]-points[:,1]
    for x in cases.values():
        ids = rng.integers(len(x),size=(len(boots),len(x)))
        delta = x[:,0].astype(np.float64)-x[:,1]
        boots += delta[ids].mean(axis=1)/len(cases)
    lo,hi = np.quantile(boots,[.025,.975])
    return dict(removal=removal,full=float(points[:,0].mean()),removed=float(points[:,1].mean()),
                loss=float(effects.mean()),lower=float(lo),upper=float(hi),
                old=float(effects[:-1].mean()),last=float(effects[-1]))


def average(values):
    if not values:
        raise ValueError("Empty task or transition set.")
    out = {}
    for k in FIELDS:
        xs = [r[k] for r in values if r[k] is not None]
        if len(xs) not in (0,len(values)):
            raise ValueError("Missing estimates within the same intervention.")
        out[k] = fmean(xs) if xs else None
    if not math.isclose(out["net"],out["host"]+(out["shared"] or 0.),abs_tol=1.e-10):
        raise ValueError("Averaging has broken additivity.")
    return out


def verify_binding(config,meta,record,panels):
    binding = record["binding"]
    m,b,a = (meta[k] for k in ("model","bench","arm"))
    plans = p.read(rb.ROOT/"plans.json")
    if (record["signature"] != p.digest(binding) or any(binding.get(k) != v for k,v in meta.items())
            or plans[f"{m}-{b}-{a}-run"] != p.digest(meta)
            or binding["tokens"] != rb.panel_receipt(panels,meta) or config.model != m
            or len(binding["base_qv"]) != 64
            or binding["versions"]["vllm"] != (rb.sd.INKLING_VLLM_VERSION if m=="inkling" else rb.sd.VLLM_VERSION)
            or set(record["stages"]) != set(meta["stages"])):
        raise ValueError("Mismatched generation binding.")
    return binding


def check_views(data,binding,path,j):
    views,_ = rb.variants_from_disk(binding,path,j)
    seen = {}
    for key,(bank,shared,origin) in views.items():
        proof = data["proofs"][key]
        if origin != proof["host"] or proof["shared"] != rb.shared_digest(shared):
            raise ValueError("Intervention did not pin the expected shared factors.")
        if origin == "hybrid":
            identity = tuple(rb.sd.amplitudes(bank))
            if proof["qv"] != seen.setdefault(identity,proof["qv"]):
                raise ValueError("Different physical weights for identical SD hybrid.")


def grade(group,task,outputs,tokenizer,arm):
    values = {k:[] for k in outputs if k != "replay"}
    items = []
    end = rb.end_cell(arm)
    for idx,(target,receipt) in enumerate(zip(group.rows,group.receipts,strict=True)):
        gen = {k:out[task][idx] for k,out in outputs.items()}
        if any(out["id"] != receipt["id"] or out["prefix_sha256"] != receipt["prefix_sha256"]
               for out in gen.values()):
            raise ValueError("Changed question order or prefix.")
        check_tokens(task,tokenizer,receipt | dict(generation=gen),receipt)
        row = {"prefix":receipt["prefix_sha256"]} | dict.fromkeys(COLUMNS)
        for key,vals in values.items():
            generated = gen[key]
            score = rb.sd.grade(task,target,generated["prediction"],generated["finish_reason"])["score"]
            if not 0. <= score <= 100.:
                raise ValueError("Invalid individual score.")
            vals.append(score)
            row[key] = score
        items.append(row)
    scores = {k:fmean(xs) for k,xs in values.items()}
    changed = {k:100*fmean(a["prediction"] != b["prediction"]
               for a,b in zip(outputs[end][task],outputs[k][task],strict=True)) for k in values}
    return items,values,scores,changed


def analyze(m,b,a,tok):
    cfg,dest,path,tasks,meta = rb.inputs(m,b,a)
    panel = rb.sd.prepare(SimpleNamespace(tokenizer=tok,config=cfg),tasks)
    record = p.read(dest/"complete.json")
    binding = verify_binding(cfg,meta,record,panel)
    base = dict(model=m,bench=b,arm=a)
    previous,items,events,details = None,[],[],[]
    removed = ("no_previous",) if a == "lag" else () if a == "protect-sd-lora" else rb.FINAL
    end = rb.end_cell(a)
    paired = {k:{} for k in removed}
    changed = {k:[] for k in removed}
    seconds = 0.
    count = 0
    for j in rb.stages(a,len(tasks)):
        file = dest/f"stage-{j}.json"
        if run.dataset_hash(file) != record["stages"][str(j)]:
            raise ValueError("Changed generation file.")
        data = p.read(file)
        previous = rb.check_stage(data,binding,j,panel,previous)
        check_views(data,binding,path,j)
        seconds += data["seconds"]
        summary = []
        header = base | dict(stage=j,trained=data["task"])
        for task in list(tasks)[:j]:
            tag = header | dict(task=task)
            rows,scores,means,changes = grade(panel[task],task,data["outputs"],tok,a)
            items.extend(tag | row for row in rows)
            count += len(rows)*len(means)
            for label,value in means.items():
                details.append(tag | dict(condition=label,prompts=len(rows),score=value,
                                          text_changed=changes[label]))
            if a != "lag":
                summary.append(credits(a,{k:v for k,v in means.items() if k not in rb.FINAL}))
            if j == len(tasks):
                for key in removed:
                    paired[key][task] = np.column_stack([scores[end],scores[key]])
                    changed[key].append(changes[key])
        if summary:
            events.extend(header | dict(part=part) | average(group)
                          for part,group in (("earlier",summary[:-1]),("current",summary[-1:])))
    means = [] if not events else [base | dict(part=part) | average([x for x in events if x["part"]==part])
                                   for part in ("earlier","current")]
    ends = [base | endpoint(values,k) | {"text_changed":fmean(changed[k])} for k,values in paired.items()]
    index = base | dict(signature=record["signature"], stages=record["stages"], versions=binding["versions"],
                        seconds=seconds,scored=count,replayed=len(items),release=binding["release"],
                        tokens=binding["tokens"],base_qv=binding["base_qv"],weights=binding["weights"])
    return items,details,events,means,ends,index


def analyze_case(m,b):
    from transformers import AutoTokenizer
    folder = model_snapshot(m,p.recipe(m,b,"lag").cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(folder),trust_remote_code=m=="ouro",local_files_only=True)
    return [analyze(m,b,a,tokenizer) for a in rb.ARMS]


def report_text(summary,ends):
    lines = ["# 回退本段更新和关闭整个分支",
             "[定义与实验范围](../../../docs/studies/cross-loop-operators/rollback.md) · "
             "[主测试表](overview.md) · [旧 SD-LoRA 的四格干预](sd-interventions.md) · [局部能量](local-sources.md)",
             "这是开发调参片上的固定权重实验。TRACE 469 题，CRG 640 题，每次切换只读此前任务与本段任务。"
             "单卡 vLLM eager，全程重算。247,078 次计分生成，46,754 次重载复测。"
             "分数按任务等权，阶段变化另按切换等权，单位为百分点。结果不参与选参。",
             "[逐题分数，gzip](rollback-items.csv.gz) · [逐项与分支条件](rollback-tasks.csv) · "
             "[切换明细](rollback-switches.csv) · [切换汇总](rollback-summary.csv) · "
             "[关闭分支](rollback-endpoints.csv) · [运行摘要](rollback-receipts.json)",
             "## 1　训练结束时，关闭一整支会发生什么",
             "分差为完整分数减去关闭后分数，正数表示关闭后下降。旧项排除最后一个任务。"
             "95% 区间来自任务内对相同提示配对重抽 2,000 次。各题的实际提示摘要唯一。"
             "区间不含训练随机性和顺序方差，未经多重比较校正。文本变化率按任务等权。",
             "关闭上轮只清零 B₁。关闭共享模块清零 B₀ 和 B₁。关闭原方法清零全部宿主增量。"
             "各项均在各自训练完毕的固定权重上干预，未重新训练。"]
    title = {"no_host":"原方法","no_shared":"共享模块","no_previous":"上轮读取"}
    def fmt(x):
        return "—" if x is None else f"{x:+.2f}"
    for m in p.MODELS:
        for b in p.BENCHES:
            lines.append(f"### {m.capitalize()} · {b.upper()}")
            lines.append(table(["方法","关闭","完整","关闭后","分差 [95% 区间]","旧项差","末项差","文本变化率"],
                     [[LABEL[r["arm"]],title[r["removal"]],f"{r['full']:.2f}",f"{r['removed']:.2f}",
                       f"{fmt(r['loss'])} [{fmt(r['lower'])}, {fmt(r['upper'])}]",fmt(r["old"]),fmt(r["last"]),
                       f"{r['text_changed']:.1f}%"] for r in ends if (r["model"],r["bench"])==(m,b)],left=2))
    lines += ["## 2　相邻训练阶段的更新",
              "每格为旧题 / 新题。旧题为每次切换前已学的所有任务，新题为当时本段任务。"
              "两方贡献按两个先后顺序平均。两者之和等于一次切换内的平均总变化。"
              "单支回退列给出完整分数减去撤回本段该支更新后的分数，保留另一支更新。"
              "交互等于同时更新与分别更新的净变化之差。仅保护组没有共享分支。",
              "SD-LoRA 内部另按旧幅度、新方向和共享模块的六种顺序分配。仅保护组使用两种顺序。"
              "因交互的分配方式不同，二方分解和三方分解的共享贡献可以不同。"
              "逐项条件按位取段初 0 或段末 1。普通联合组为原方法、共享。仅保护组为旧幅度、新方向。"
              "Lag + SD-LoRA 为旧幅度、新方向、共享。仅保护组的 sd_interaction 取更新幅度与启用新方向的交互。"
              "原始 SD-LoRA 干预文件按恢复幅度定义交互，跨表比较该列时要反号。"]
    for m in p.MODELS:
        for b in p.BENCHES:
            pool = {(r["arm"],r["part"]):r for r in summary if (r["model"],r["bench"])==(m,b)}
            def pair(a,k):
                return " / ".join(fmt(pool[a,t][k]) for t in ("earlier","current"))
            lines.append(f"### {m.capitalize()} · {b.upper()}")
            lines.append(table(["方法","总变化","原方法贡献","共享贡献","交互","单退原方法","单退共享"],
                [[LABEL[a],*[pair(a,k) for k in FIELDS[2:8]]] for a in rb.ARMS if a!="lag"]))
            lines.append(table(["SD-LoRA","总变化","旧幅度贡献","新方向贡献","共享贡献"],
                [[LABEL[a],*[pair(a,k) for k in ("net","old_amplitude","new_direction","shared_three")]] for a in rb.SD]))
    return "\n\n".join(lines)+"\n"


def publish(items,details,events,summary,ends,logs):
    if (sum(r["scored"] for r in logs)!=247078 or sum(r["replayed"] for r in logs)!=46754
            or len(items)!=46754 or len(details)!=3956 or len(events)!=256
            or len(summary)!=32 or len(ends)!=40 or len(logs)!=20
            or len({r["signature"] for r in logs})!=20 or len({r["release"] for r in logs})!=1
            or sum(r["prompts"] for r in details)!=247078
            or sum(r[k] is not None for r in items for k in COLUMNS)!=247078
            or len({(r["model"],r["bench"],r["arm"],r["stage"],r["prefix"]) for r in items})!=len(items)):
        raise ValueError("Incomplete or duplicate dev intervention results.")
    for m in p.MODELS:
        for b in p.BENCHES:
            records = [r for r in logs if (r["model"],r["bench"])==(m,b)]
            if (set(r["arm"] for r in records) != set(rb.ARMS) or len(records)!=len(rb.ARMS)
                    or any(len({r[k] for r in records}) != 1 for k in ("tokens","base_qv"))):
                raise ValueError("Different base, inputs or compared methods.")
    (OUTPUT/"rollback-items.csv.gz").write_bytes(compressed_csv(items))
    for key,data in (("tasks",details),("switches",events),("summary",summary),("endpoints",ends)):
        csv_file(OUTPUT/f"rollback-{key}.csv",data)
    run.write_json(OUTPUT/"rollback-receipts.json",dict(plans=p.read(rb.ROOT/"plans.json"),runs=logs))
    (OUTPUT/"rollback.md").write_text(report_text(summary,ends))


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    records = [[] for _ in range(6)]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(analyze_case,m,b) for m in p.MODELS for b in p.BENCHES]
        for job in jobs:
            for result in job.result():
                for xs,ys in zip(records,result,strict=True):
                    if isinstance(ys,list):
                        xs.extend(ys)
                    else:
                        xs.append(ys)
    publish(*records)


if __name__ == "__main__":
    main()

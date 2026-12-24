"""Check the actual training penalty, clipping, sampled gradients and SD direction changes."""
from collections import defaultdict
import csv
import gzip
from importlib import import_module
import json
import math
from statistics import fmean, median

import torch

from experiments.working_memory.report import csv_file, table
from .fixed_inputs import (ARMS, LABEL, OUTPUT, _inner, compressed_csv, names, read_stage)
from .protocol import BENCHES, HERE, MODELS, ROOT, digest, read, recipe, reference, signature, treatment

SD_METHODS = ("sd-lora","protect-sd-lora","lag-sd-lora")
SOURCES = ("host","amplitudes","a","b0","b1")
TERMS = ("now","lag","cross","joint")


def _entry(entry, name, host):
    now, lag = [], []
    if host:
        layer = entry["bank"][name]
        if host == "inflora":
            now = [(a.double(),b.double()) for a,b in layer["updates"]]
        else:
            for branch in layer["all"]["branches"]:
                b = branch["b"].double()
                if host == "sd_lora":
                    b = b*branch["c"].double()
                now.append((branch["a"].double(),b))
    if entry["shared"]["layers"]:
        layer = entry["shared"]["layers"][name]
        now.append((layer["a"].double(),layer["b0"].double()))
        lag.append((layer["a"].double(),layer["b1"].double()))
    return _inner(now,now), _inner(lag,lag)


def projection(entry, name, host, row):
    """Use the previous stage's raw statistics, actual damping and marginal denominator."""
    a,ab,b = entry["shared"]["moments"][name].double().tolist()
    if [float(row[k]) for k in ("h00","h01","h11")] != [a,ab,b]:
        raise ValueError("Using history from a different stage or projection.")
    current, previous = _entry(entry,name,host)
    ridge = .0005*(a+b)
    den = (a+ridge)*current+(b+ridge)*previous
    if den < 0 or not math.isfinite(den):
        raise ValueError("Invalid entry normalization.")
    if not den:
        return {"denominator":den,**dict.fromkeys(TERMS)}
    now, cross, lag = ((a+ridge)*float(row["J00"])/den, 2*ab*float(row["J01"])/den,
                       (b+ridge)*float(row["J11"])/den)
    return dict(denominator=den,now=now,lag=lag,cross=cross,joint=now+cross+lag)


def verify_protection(terms, record):
    valid = [x for x in terms.values() if x["denominator"] > 0.]
    missing = {k for k,x in terms.items() if x["denominator"] == 0.}
    if (record["mode"] != "joint" or not valid or len(valid) != record["active"]
            or set(record["zero_denominators"]) != missing or len(missing) != record["skipped"]
            or len(terms) != record["projections"]):
        raise ValueError("Wrong active projections.")
    bounds = {}
    for k, op in (("min_denominator",min),("max_denominator",max)):
        expected = op(r["denominator"] for r in valid)
        bounds[k] = expected
        if not math.isclose(record[k],expected,rel_tol=2.e-5,abs_tol=1.e-16):
            raise ValueError("Inconsistent entry normalizer.")
    value = {k:fmean(row[k] for row in valid) for k in TERMS}
    value.update(block=value["now"]+value["lag"],penalty=value["joint"])
    errors = [abs(v-record[k]) for k,v in value.items()]
    # Training gradients use FP32. SD commits a normalized B before multiplying by c.
    if not all(math.isfinite(e) and e <= 2e-5*value["block"]+1.e-8 for e in errors):
        raise ValueError(f"Training and committed-factor protection differ: {max(errors)}")
    return value | bounds | dict(max_error=max(errors),active=len(valid),skipped=len(missing),
                        cross_fraction=value["cross"]/value["block"] if value["block"] else None)


def projection_rows(tag, terms):
    return [tag | {"projection":key} | value for key,value in terms.items()]


def validate_groups(arm, point):
    t = treatment(arm)
    expected = {"a","b0","b1"} if t.kind == "lag" else set()
    if t.host:
        expected.add("host")
    if t.host == "sd_lora":
        expected.add("amplitudes")
    if expected != set(point).intersection(SOURCES):
        raise ValueError("Missing or extra parameter group.")


def verify_clipping(rows, stages):
    expected = sum(s["updates"] for s in stages.values())
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} optimizer steps, found {len(rows)}.")
    offset = 0
    for i in range(1,len(stages)+1):
        stage = stages[str(i)]
        probes = {p["update"]:p["grad_norm"] for p in stage["gradient_probes"]}
        count = 0
        for j in range(1,stage["updates"]+1):
            row = rows[offset]
            norm = row["grad_norm"]
            count += int(norm > 1.)
            if (row["stage"] != i or row["update"] != j or not (math.isfinite(norm) and norm >= 0)
                    or row["clipped"] != count or probes.get(j,norm) != norm):
                raise ValueError(f"Gradient norm or clipping differs at stage {i}, update {j}.")
            offset += 1
        if count != stage["clipped"]:
            raise ValueError("Different clipping total.")


def gradient(point):
    parts = [dict(group=k,**point[k]) for k in SOURCES if k in point]
    if not parts or set(point) != ({"grad_norm","history_norm","update"} | {p["group"] for p in parts}):
        raise ValueError("Unexpected active parameter groups.")
    def norm(key):
        return math.sqrt(math.fsum(p[key]**2 for p in parts))
    ce, history, before = map(norm,("ce","history","before_clip"))
    if (not math.isclose(history,point["history_norm"],rel_tol=2.e-5,abs_tol=1.e-8)
            or not math.isclose(before,point["grad_norm"],rel_tol=2.e-5,abs_tol=1.e-8)):
        raise ValueError("Inconsistent gradient components.")
    clip = min(1.,1./(point["grad_norm"]+1.e-6))
    for p in parts:
        if not all(math.isfinite(p[k]) and p[k] >= 0 for k in ("ce","history","before_clip","after_clip","step")):
            raise ValueError("Invalid gradient or update magnitude.")
        if not math.isclose(p["after_clip"],p["before_clip"]*clip,rel_tol=2.e-5,abs_tol=1.e-8):
            raise ValueError("Inconsistent global clipping.")
        if (p["cosine"] is None) != (p["ce"]*p["history"] == 0.):
            raise ValueError("Invalid gradient cosine support.")
        c = p["cosine"] if p["cosine"] is not None else 0.
        energy = p["ce"]**2+p["history"]**2
        discrepancy = abs(p["before_clip"]**2 - energy - 2*c*p["ce"]*p["history"])
        if not abs(c) <= 1.00002 or discrepancy > 3.e-5*energy+1.e-12:
            raise ValueError("Inconsistent parameter-group gradient decomposition.")
    product = math.fsum((p["cosine"] or 0.)*p["ce"]*p["history"] for p in parts)
    if abs(before**2-ce**2-history**2-2*product) > 3.e-5*(ce**2+history**2)+1.e-12:
        raise ValueError("CE and historical gradients do not reconstruct the total.")
    return dict(update=point["update"],ce=ce,history=history,ratio=history/ce if ce else None,
                cosine=product/(ce*history) if ce*history else None,before_clip=before,
                after_clip=norm("after_clip"),step=norm("step")), parts


def directions(bank):
    if not bank:
        raise ValueError("Missing SD-LoRA directions.")
    sd = import_module("experiments.trace-native-ce-seed11.sd_history")
    return sum(sd.gram(layer["all"]["branches"]) for layer in bank.values())


def sd_effect(gram, before, after):
    t = len(after)
    if len(before)+1 != t or gram.shape[0] != gram.shape[1] or t > len(gram) or t < 2:
        raise ValueError("Inconsistent SD direction count.")
    old = gram[:t-1,:t-1].double()
    u,v = torch.tensor([before,after[:-1]],dtype=torch.float64)
    s1,s2 = math.sqrt(float(u@old@u)),math.sqrt(float(v@old@v))
    added = math.sqrt(float(gram[t-1,t-1]))*abs(after[-1])
    return dict(norm_before=s1,norm_after=s2,old_ratio=s2/s1 if s1 else None,
                old_cosine=float(u@old@v)/(s1*s2) if s1*s2 else None,new_norm=added,
                new_to_old=added/s1 if s1 else None)


def defined(values):
    present = [x for x in values if x is not None]
    return median(present) if present else None


def archived(m,b):
    path = HERE.parent / "trace-native-ce-seed11/report/sd-lora-history.json"
    body = read(path)[f"{m}-{b}"]
    base, old = reference(m,b,"sd_lora")
    stages = body["stages"]
    if (not body["old_factors_bitwise_equal"] or body["max_norm_error"] > 2.e-6
            or body["projections"] != len(names(m)) or [s["task"] for s in stages] != base["order"]
            or any(s["checkpoint_sha256"] != old["artifacts"]["checkpoints"][str(i)]["sha256"]
                   for i,s in enumerate(stages,1))):
        raise ValueError("Wrong SD-LoRA reference.")
    gram = torch.tensor(body["gram"],dtype=torch.float64)
    rows = sd_series(m,b,"sd-lora",gram,stages)
    for k,j in (("old_ratio","ratio"),("old_cosine","cosine")):
        if not math.isclose(rows[-1][k],body["history"][j],rel_tol=1.e-10,abs_tol=1.e-12):
            raise ValueError("Last SD switch differs from reference.")
    return rows


def sd_series(m,b,method,gram,stages):
    count = len(stages)
    if (gram.shape != (count,count) or not torch.isfinite(gram).all()
            or not torch.allclose(gram.diag(),gram.new_full((count,),len(names(m))),atol=1e-5,rtol=4e-6)
            or not torch.allclose(gram,gram.T)):
        raise ValueError("Invalid direction Gram matrix.")
    rows = []
    for i in range(1,count):
        row = sd_effect(gram,stages[i-1]["amplitudes"],stages[i]["amplitudes"])
        rows.append(dict(model=m,benchmark=b,method=method,stage=i+1,task=stages[i]["task"]) | row)
    return rows


def stage_summary(label, stats):
    probes, groups = [], []
    n = stats["updates"]
    points = stats["gradient_probes"]
    expected = sorted({1,2,math.ceil(n*.75),math.ceil(n*.875),n})
    if n < 10 or [p["update"] for p in points] != expected:
        raise ValueError("Missing formal gradient probes.")
    for item in points:
        validate_groups(label["method"],item)
        probe, members = gradient(item)
        probes.append(label | probe)
        groups.extend(label | {"update":probe["update"]} | group for group in members)
    it = stats["epochs"]
    if not (len(it) >= 2 and 0 <= stats["clipped"] <= n and 0 < stats["train_examples"]):
        raise ValueError("Incomplete training segment.")
    summary = label | dict(updates=n,clipped=stats["clipped"],clipped_fraction=stats["clipped"]/n,
                           epochs=len(it), first_ce=it[0]["loss"],last_ce=it[-1]["loss"],
                           penultimate_ce=it[-2]["loss"],ce=stats["loss"],mean_penalty=stats["penalty"],
                           late_ratio=defined(p["ratio"] for p in probes[-3:]),
                           late_cosine=defined(p["cosine"] for p in probes[-3:]))
    return summary, probes, groups


def collect():
    release = read(OUTPUT/f"release-{digest(sorted(ARMS))[:16]}.json")
    sources = read(OUTPUT/"fixed-sources.json")
    if digest(release) != sources["release"]:
        raise ValueError("Wrong diagnostics wave.")
    fixed = defaultdict(dict)
    with gzip.open(OUTPUT/"fixed-projections.csv.gz","rt",encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            key = (r["model"],r["bench"],r["arm"],int(r["stage"]))
            if r["projection"] in fixed[key]:
                raise ValueError("Duplicate physical projection.")
            fixed[key][r["projection"]] = r
    data = {"stages":[], "probes":[], "groups":[], "protection":[], "projections":[], "sd-directions":[]}
    for model in MODELS:
        for bench in BENCHES:
            data["sd-directions"].extend(archived(model,bench))
            for arm in ARMS:
                label = f"{model}-{bench}-{arm}"
                cfg = recipe(model,bench,arm)
                folder = ROOT/model/bench/arm
                info = read(folder/"training.json")
                seal = info["signature"]
                if seal != signature(cfg,bench,arm) or seal != release["plans"][label]["signature"]:
                    raise ValueError("Training identity changed.")
                verify_clipping([json.loads(r) for r in (folder/"updates.jsonl").read_bytes().splitlines()],
                                info["stages"])
                steps, before = [], None
                tasks = sources["inputs"][f"{model}-{bench}"]["order"]
                for stage,task in enumerate(tasks,1):
                    stats = info["stages"][str(stage)]
                    after,sha = read_stage(folder,seal,stage,stats)
                    if sha != sources["weights"][label][stage-1] or task != stats["task"]:
                        raise ValueError("Physical output and training diagnostic refer to different checkpoints.")
                    tag = dict(model=model,benchmark=bench,method=arm,stage=stage,task=task)
                    summary, probes, groups = stage_summary(tag,stats)
                    data["stages"].append(summary)
                    data["probes"].extend(probes)
                    data["groups"].extend(groups)
                    if before is not None:
                        rows = fixed.pop((model,bench,arm,stage))
                        if sorted(rows) != names(model) or any(r["task"] != task for r in rows.values()):
                            raise ValueError("Incomplete physical probes.")
                        host = treatment(arm).host
                        terms = {k:projection(before,k,host,r) for k,r in rows.items()}
                        checks = verify_protection(terms,stats["history"])
                        data["projections"].extend(projection_rows(tag,terms))
                        data["protection"].append(tag | checks)
                    elif stats["history"]["active"] or stats["history"]["penalty"] or stats["penalty"]:
                        raise ValueError("Unexpected first-stage regularization.")
                    before = after
                    steps.append(stats)
                if arm in SD_METHODS:
                    data["sd-directions"].extend(sd_series(model,bench,arm,directions(after["bank"]),steps))
    if (fixed or len(data["sd-directions"]) != 96 or len(data["protection"]) != 160
            or len(data["probes"]) != 900 or len(data["stages"]) != 180
            or len(data["groups"]) != 3240 or len(data["projections"]) != 5760
            or sum(s["updates"] for s in data["stages"]) != 52200):
        raise ValueError("Incomplete diagnostic accounting.")
    return data


def publish(data):
    for label,rows in data.items():
        if label == "projections":
            (OUTPUT/"optimization-projections.csv.gz").write_bytes(compressed_csv(rows))
        else:
            csv_file(OUTPUT/f"optimization-{label}.csv",rows)
    worst = max(v["max_error"] for v in data["protection"])
    lines = ["# 训练过程与历史项复核",
             "[验证口径](../../../docs/studies/cross-loop-operators/checks.md#6固定配方的训练复核) · "
             "[逐投影分母与组成项，gzip](optimization-projections.csv.gz) · "
             "[历史项](optimization-protection.csv) · [各阶段训练](optimization-stages.csv) · "
             "[梯度](optimization-probes.csv) · [参数组](optimization-groups.csv) · [SD 方向](optimization-sd-directions.csv)",
             f"从 180 份正式权重重建 160 次切换的历史项。在所有切换和记录的组成项中，"
             f"与训练回执的最大绝对差为 {worst:.3g}。训练总计 52,200 步，梯度探针 900 次。"
             "逐阶段矩阵下方的历史项和训练 CSV 的 mean_penalty 是该段各步更新前的代价均值。"
             "历史项复核使用该段末步更新后的权重。两者分别记录。",
             "裁剪率取整个任务流被全局裁剪的步数比例。CE 列是各任务首遍和末遍训练损失的等权平均。"
             "保护 / CE 和余弦先在每项后 3 次探针取中位数，再对有历史的阶段取中位数。"
             "交叉占比为末次更新后保护交叉项与两个边际项之和的比，表中取各切换中位数。"
             "训练 CE 不衡量开发集泛化，也不说明更多更新是否有益。",
             "第二张表中原生、仅保护、组合三列都只统计 SD-LoRA 在切换前已存在的方向，"
             "分别列出段末与段初的范数比和两者余弦。共享模块和新增方向均不计入。"]
    def fmt(x):
        return "—" if x is None else f"{x:.4g}"
    for m in MODELS:
        for b in BENCHES:
            def rows(k,a):
                return [r for r in data[k] if (r["model"],r["benchmark"],r["method"]) == (m,b,a)]
            first,second = [],[]
            for arm in ARMS:
                s = rows("stages",arm)
                frac = sum(r["clipped"] for r in s)/sum(r["updates"] for r in s)
                first.append([LABEL[arm], f"{frac:.1%}",fmt(fmean(r["first_ce"] for r in s)),
                              fmt(fmean(r["last_ce"] for r in s)),
                              fmt(defined(r["late_ratio"] for r in s[1:])),
                              fmt(defined(r["late_cosine"] for r in s[1:])),
                              fmt(defined(r["cross_fraction"] for r in rows("protection",arm)))])
            for parts in zip(*(rows("sd-directions",a) for a in SD_METHODS),strict=True):
                if len({p["task"] for p in parts}) != 1:
                    raise ValueError("Misaligned SD directions.")
                second.append([parts[0]["task"],*[fmt(p["old_ratio"])+" / "+fmt(p["old_cosine"]) for p in parts]])
            lines += ["## "+m.capitalize()+" · "+b.upper(),
                      table(["方法","裁剪率","首遍 CE","末遍 CE","保护 / CE","梯度余弦","交叉占比"],first),
                      table(["切换至","原生 SD-LoRA","仅保护 SD-LoRA","Lag + SD-LoRA"],second)]
    (OUTPUT/"optimization.md").write_text("\n\n".join(lines)+"\n")


if __name__ == "__main__":
    publish(collect())

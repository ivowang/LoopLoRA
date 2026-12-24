"""Reconstruct the paper tables from immutable stage receipts and same-engine comparators."""
import argparse
import gzip
import json
from importlib import import_module
import math
from pathlib import Path
from statistics import fmean

from experiments.working_memory import protocol as previous
from experiments.working_memory import report as wm
from looplora import run
from . import controls, validation
from .protocol import (BENCHES, CORE, HERE, MODELS, ROOT, digest, read, recipe, reference, signature, spec,
                       treatment, verify_budget)

OUTPUT = HERE / "report"
REFERENCES = ("lora","sd-lora","inflora","final-fisher","ours-rank8")
LABEL = {"lora":"LoRA", "sd-lora":"SD-LoRA", "inflora":"InfLoRA", "final-fisher":"Final Fisher",
         "ours-rank8":"Multi-depth Fisher", "lag":"Lag", "lag-lora":"Lag + LoRA",
         "lag-sd-lora":"Lag + SD-LoRA", "lag-inflora":"Lag + InfLoRA",
         "protect-sd-lora":"SD-LoRA + 当前映射保护", "protect-inflora":"InfLoRA + 当前映射保护",
         "single":"LoRA + 当前映射保护", "now2":"Now2"}
FIELDS = ("F", "I", "L", "oldI", "oldF", "last", "acquisition", "fwt")
DISPLAY = ("最终 F","即时 I","净遗忘 L","旧项即时","旧项最终","末项","即时增益","前向迁移")
HOST = {"lag":"lora","lag-lora":"lora","lag-sd-lora":"sd-lora","lag-inflora":"inflora",
        "protect-sd-lora":"sd-lora","protect-inflora":"inflora","single":"lora","now2":"lora"}


def precision(bench):
    return 3 if bench == "crg" else 2


def summarize(tasks, frozen, matrix):
    if len(tasks) < 2:
        raise ValueError("At least two stages required.")
    result = wm.metrics(tasks, frozen, matrix)
    old = [result["per_task"][task] for task in tasks[:-1]]
    return {"F":100*result["average"], "I":100*result["immediate"], "L":-100*result["bwt"],
            "oldI":100*fmean(x["acquired"] for x in old), "oldF":100*fmean(x["final"] for x in old),
            "last":100*result["per_task"][tasks[-1]]["final"],
            "acquisition":100*result["acquisition"], "fwt":100*result["forward_transfer"]}


def change(treatment, control, n):
    row = {k:treatment[k]-control[k] for k in FIELDS}
    row["retention"] = -(n-1)*row["L"]/n
    for a in (row, treatment, control):
        if (abs(a["F"] - a["I"] + (n-1)*a["L"]/n) > 1e-8
                or abs(a["L"] - (a["oldI"]-a["oldF"])) > 1e-8
                or abs(n*a["F"] - ((n-1)*a["oldF"]+a["last"])) > 1e-8
                or not all(map(math.isfinite, a.values()))):
            raise ValueError("Acquisition, retention and last-task scores disagree.")
    return row


def render(order, frozen, matrix, digits):
    rows = []
    for i, step in enumerate(["冻结",*order]):
        row = frozen if not i else matrix[str(i)]
        cols = [f"{row[t]['score']*100:.{digits}f}" for t in order]
        if i:
            cols[i-1] = f"**{cols[i-1]}**"
        rows.append([f"{i} · {step}",*cols])
    return wm.table(["训练至",*order],rows)


def verify_journal(rows, stages):
    """Check every optimizer step and reconstruct stage and epoch token-weighted CE."""
    if not rows or len(rows) != sum(stage["updates"] for stage in stages.values()):
        raise ValueError("Incomplete or duplicated optimizer samples.")
    identities = []
    offset = 0
    for i in range(1,len(stages)+1):
        stage = stages[str(i)]
        span = rows[offset:offset+stage["updates"]]
        total, clipped = 0, 0
        loss = 0.
        for j, r in enumerate(span,1):
            total += r["batch_tokens"]
            loss += r["batch_loss"]*r["batch_tokens"]
            if (r["stage"] != i or r["update"] != j or r["optimizer_update"] != offset+j
                    or r["target_tokens"] != total or r["batch_tokens"] <= 0 or len(r["batch_sha256"]) != 64
                    or not math.isclose(r["loss"],loss/total,abs_tol=1e-8,rel_tol=0.)
                    or r["clipped"] - clipped not in (0,1)
                    or not math.isfinite(r["grad_norm"]) or not math.isfinite(r["penalty"])):
                raise ValueError(f"Invalid optimizer update {i}/{j}.")
            clipped = r["clipped"]
            identities.append([i,j,r["epoch"],r["batch_tokens"],r["batch_sha256"]])
        if (total != stage["tokens"] or stage["clipped"] != clipped or span[-1]["loss"] != stage["loss"]
                or not math.isclose(fmean(x["penalty"] for x in span),stage["penalty"],abs_tol=1e-9)):
            raise ValueError("Optimizer log does not reconstruct this stage.")
        epochs = [r["epoch"] for r in span]
        if sorted(epochs) != epochs or set(epochs) != set(range(1,len(stage["epochs"])+1)):
            raise ValueError("Missing or interleaved epochs.")
        for e in stage["epochs"]:
            items = [x for x in span if x["epoch"] == e["epoch"]]
            count = sum(x["batch_tokens"] for x in items)
            if (count != e["tokens"] or not math.isclose(
                    sum(x["batch_loss"]*x["batch_tokens"] for x in items)/count, e["loss"],abs_tol=1e-8)):
                raise ValueError("Epoch tokens or loss differ.")
        offset += stage["updates"]
    return digest(identities)


def predictions(model, bench, arm, stage, task):
    if arm not in REFERENCES:
        directory = Path(recipe(model, bench, arm).run_dir)
        row = f"stage-{stage}"
    elif model == "ouro":
        directory = (previous.ROOT / "ouro-eager-control" / bench / arm if arm in ("lora","inflora")
                     else controls.directory(bench,arm))
        row = f"stage-{stage}"
    else:
        directory = Path(original(model,bench,arm)[1]["config"]["run_dir"])
        row = f"stage-{stage}-depth-3"
    return directory / "predictions" / row / f"{task}.json"


def original(model, bench, arm):
    if arm == "sd-lora":
        return reference(model,bench,"sd_lora")
    return wm.control(model,bench,arm)


def weight_index(record, count):
    checkpoint = import_module("experiments.refinement-drift-seed11.protocol").checkpoint
    if len(record["artifacts"]["checkpoints"]) != count:
        raise ValueError("Different number of archived checkpoints.")
    return {str(i):checkpoint(record,i)[1] for i in range(1,count+1)}


def baseline(model, bench, arm, release, *, regrade):
    data, ref = original(model,bench,arm)
    weight_sha = weight_index(ref,len(data["order"]))
    if model == "inkling":
        source = "archive-eager"
        matrix = ref["matrix"]
        wm.check_scores(wm.metrics(data["order"],wm.frozen(data),matrix),ref["metrics"])
    elif arm in ("lora","inflora"):
        source = "wm-eager"
        matrix = wm.checked_eager(wm.OUTPUT/"ouro-eager",bench,arm)["matrix"]
    else:
        source = "shared-loop-eager"
        matrix = {}
        for i in range(1,len(data["order"])+1):
            record = read(controls.marker(bench,arm,i))
            if (record["binding"]["release"] != release
                    or record["binding"]["checkpoint_sha256"] != weight_sha[str(i)]):
                raise ValueError("Mismatched eager control.")
            matrix[str(i)] = record["scores"]
    if regrade:
        cfg = run.Config(**ref["config"])
        for step,row in matrix.items():
            folder = predictions(model,bench,arm,int(step),data["order"][0]).parent
            validation.verify_predictions(folder,cfg,row)
    return dict(source=source, weights=weight_sha, matrix=matrix, original=digest(ref),
                archived_final=100*ref["metrics"]["average"])


def inspect_training(model,bench,arm):
    cfg = recipe(model,bench,arm)
    folder = Path(cfg.run_dir)
    data, seal = read(folder/"training.json"), signature(cfg,bench,arm)
    config = read(folder/"config.json")
    if data["signature"] != seal or digest(config) != digest(spec(cfg,bench,arm) | {"signature":seal}):
        raise ValueError("Different training settings.")
    stats = data["stages"]
    journal = (folder/"updates.jsonl").read_bytes()
    entries = [json.loads(line) for line in journal.splitlines()]
    update_order = verify_journal(entries,stats)
    if set(stats) != {str(i) for i in range(1,len(config["order"])+1)}:
        raise ValueError("Incomplete training stages.")
    markers = {}
    for i, task in enumerate(config["order"], 1):
        k = str(i)
        marker = read(folder/f"stage-{i}.json")
        if (marker["stage"] != i or marker["signature"] != seal or marker["statistics"] != stats[k]
                or marker["sha256"] != run.dataset_hash(folder / f"stage-{i}.pt")
                or stats[k]["task"] != task or bool(marker["folded_qv"]) != bool(treatment(arm).host)):
            raise ValueError("Inconsistent training slice, weight or host.")
        verify_budget(cfg,bench,arm,i,stats[k])
        validation.check_gradients(stats[k]["gradient_probes"],treatment(arm),i)
        markers[k] = marker
    return dict(config=config, batch_order=update_order, stages=stats, markers=markers, journal=journal)


def trajectory(model,bench,arm,release):
    cfg = recipe(model,bench,arm)
    folder = Path(cfg.run_dir)
    validation.verify_audit(cfg,bench,arm,release)
    train = inspect_training(model,bench,arm)
    config, stats = train["config"], train["stages"]
    matrix, receipts, weights = {}, {}, {}
    for i in range(1,len(config["order"])+1):
        k = str(i)
        marker = train["markers"][k]
        record = read(folder/"evaluation"/f"stage-{i}.json")
        binding = record["binding"]
        if (marker["sha256"] != binding["checkpoint_sha256"] or binding["training_signature"] != config["signature"]
                or binding["stage"] != i or binding["depth"] != cfg.train_depth
                or binding["protocol"] != "eager-historical" or record["verified_qv"] != len(marker["folded_qv"])
                or bool(marker["folded_qv"]) != bool(treatment(arm).host)):
            raise ValueError("Wrong training slice or merged host.")
        matrix[k], weights[k] = record["scores"], marker["sha256"]
        receipts[k] = dict(stage=digest(marker), evaluation=digest(record), seconds=record["seconds"],
                           verified_qv=record["verified_qv"],calls=record["calls"])
    logs = OUTPUT/"logs"/f"{model}-{bench}"
    logs.mkdir(parents=True,exist_ok=True)
    compressed = logs/f"{arm}.jsonl.gz"
    compressed.write_bytes(gzip.compress(train["journal"],compresslevel=9,mtime=0))
    return dict(source="trained", release=release, weights=weights, matrix=matrix, updates_sha=run.dataset_hash(compressed),
                batch_order=train["batch_order"], config=config, stages=stats, evaluation=receipts, audit=read(folder/"audit.json"))


def stamp(model,bench,arm,data,body):
    tasks, frozen = data["order"],wm.frozen(data)
    matrix = body["matrix"]
    count = wm.check_cells(data,matrix)
    if set(body["weights"]) != set(matrix) or any(not 0 <= s["score"] <= 1 for row in matrix.values() for s in row.values()):
        raise ValueError("Missing weights or wrong score range.")
    summary = summarize(tasks,frozen,matrix)
    return body | dict(model=model, benchmark=bench, arm=arm, order=tasks, frozen=frozen, predictions=count,
                       summary=summary)


def export_case(model,bench,case):
    folder = OUTPUT/f"{model}-{bench}"
    folder.mkdir(exist_ok=True,parents=True)
    task_list = next(iter(case.values()))["order"]
    if len({d["batch_order"] for d in case.values() if d["source"] == "trained"}) != 1:
        raise ValueError("Methods did not receive identical token batches.")
    name, unit, d = f"{wm.NAMES[model]} · {wm.BENCH_LABEL[bench]}", wm.UNITS[bench], precision(bench)
    index = ["# "+name, "[四组设置汇总](../overview.md)",
             f"同一底座、同一数据顺序与种子 11。末轮 {unit}，百分制。按行查看各次更新后的知识保留，按列查看单个任务的变化。"]
    links = []
    for arm,record in case.items():
        if task_list != record["order"]:
            raise ValueError("Task order changed.")
        s = record["summary"]
        run.write_json(folder/f"{arm}.json",record)
        title = f"{name} · {LABEL[arm]}"
        lines = ["# "+title, f"[本表索引](README.md) · [原始数值与证据摘要]({arm}.json)",
                 f"末轮 {unit}，百分制。列为评测任务，行为已训练至的任务。粗体为刚学完的分数。"
                 "冻结行取原始基线记录，后续各行均为单卡 vLLM eager 历史对齐解码。",
                 wm.table(list(DISPLAY), [[f"{s[k]:.{d}f}" for k in FIELDS]],left=0),
                 render(task_list,record["frozen"],record["matrix"],d)]
        if record["source"] == "trained":
            lines.append(f"[每步日志，gzip](../logs/{model}-{bench}/{arm}.jsonl.gz)")
            lines.append(wm.table(["阶段","任务","更新","目标 token","CE","历史项","可训参数","训练秒","评测秒"],[
                [i, st["task"], st["updates"],st["tokens"],f"{st['loss']:.4f}",f"{st['penalty']:.6g}",
                 st["trainable_parameters"],round(st["seconds"]),round(record["evaluation"][str(i)]["seconds"])]
                for i in range(1,len(task_list)+1) for st in (record["stages"][str(i)],)
            ],left=2))
        (folder/f"{arm}.md").write_text("\n\n".join(lines)+"\n")
        links.append([f"[{LABEL[arm]}]({arm}.md)",*[f"{s[k]:.{d}f}" for k in FIELDS]])
    index.append(wm.table(["方法与完整矩阵",*DISPLAY],links))
    (folder/"README.md").write_text("\n\n".join(index)+"\n")


def publish(cases, arms):
    overview = ["# 共享跨轮 Q/V 适配实验", "[实验复现](../README.md) · [配对分析](paired.md) · [逐题变化](stability.md) · "
                "[SD-LoRA 干预](sd-interventions.md) · [成绩 CSV](scores.csv) · [完整矩阵 CSV](matrices.csv)",
                "种子 11。Ouro 读出第 4 轮，Inkling 第 3 轮，训练只用末轮答案 CE。TRACE 为严格 OP，CRG 为 pass@1。"
                "均按任务等权报百分制。历史对齐的生成长度按任务预留。各设置名称链接到所有矩阵。",
                "F 为最后一行均值，I 为对角均值，L 为前 T−1 项即时分减最终分的均值。"
                "旧项仅统计前 T−1 个任务，末项只经历一次读出。F = I − (T−1)L/T。F、I 越大越好，L 越小越好。",
                "新增模块共享秩 5。独立版与普通秩 8 LoRA 预算接近。组合版同时保留原方法的全部参数和训练规则，"
                "相对原方法的变化包含额外容量、跨轮读取和历史约束。原方法使用相同底座和解码模式的原始权重。"]
    scores, deltas, cells, audits, budgets = [], [], [], [], []
    grid = []
    for model,bench in cases:
        export_case(model,bench,cases[model,bench])
    for arm in (*REFERENCES,*arms):
        grid.append([LABEL[arm],*[f"[{case[arm]['summary']['F']:.{precision(b)}f}]({m}-{b}/{arm}.md)"
                                 for (m,b),case in cases.items()]])
    overview += ["## 最终均分和矩阵入口", wm.table(["方法", *[
        f"[{wm.NAMES[m]} · {wm.BENCH_LABEL[b]}]({m}-{b}/README.md)" for m,b in cases]],grid)]
    for (model, bench),case in cases.items():
        d, rows = precision(bench), []
        for arm,rec in case.items():
            base = dict(model=model,benchmark=bench,method=arm)
            scores.append(base | rec["summary"] | dict(generations=rec["predictions"],source=rec["source"]))
            for i in range(1,len(rec["order"])+1):
                k = str(i)
                for t in rec["order"]:
                    x = rec["matrix"][k][t]
                    cells.append(base | dict(stage=i,learned=rec["order"][i-1],evaluated=t,score=100*x["score"],
                                             n=x["count"],ids=x["ids_sha256"],predictions=x["predictions_sha256"]))
            if arm not in arms:
                continue
            native = HOST[arm]
            delta = change(rec["summary"],case[native]["summary"],len(rec["order"]))
            deltas.append(base | {"control":native} | delta)
            rows.append([f"[{LABEL[arm]}]({model}-{bench}/{arm}.md)",LABEL[native],
                         *[f"{delta[k]:+.{d}f}" for k in ("F","I","L","oldF","last","retention")]])
            a = rec["audit"]
            audits.append(base | {k:a[k] for k in ("count","average","prompt_clipped","at_cap","seconds")})
            stages = list(rec["stages"].values())
            budgets.append(base | dict(steps=sum(st["updates"] for st in stages),
                                       exposures=sum(st["example_exposures"] for st in stages),
                                       target_tokens=sum(st["tokens"] for st in stages),
                                       padded_tokens=sum(st["padded_tokens"] for st in stages),
                                       max_parameters=max(st["trainable_parameters"] for st in stages),
                                       shared=stages[0]["shared_parameters"], peak_bytes=max(st["peak_bytes"] for st in stages),
                                       train_hours=sum(st["seconds"] for st in stages)/3600,
                                       evaluation_hours=sum(st["seconds"] for st in rec["evaluation"].values())/3600))
        overview += [f"## {wm.NAMES[model]} · {wm.BENCH_LABEL[bench]} 相对原方法的变化",
                     wm.table(["方法","参照","ΔF","ΔI","ΔL","Δ旧项最终","Δ末项","−(T−1)ΔL/T"],rows,left=2)]
    overview += ["## 计算量与开发审计", "[计算量与计时](budget.csv) · [差值明细](contrasts.csv) · [匿名开发审计](audits.csv)",
                 "时间为各阶段内部计时之和，不含进程和模型启动、预检和额外干预。"
                 "开发审计只测末阶段，同一底座统一预留 192 token。审计成绩独立于历史对齐测试，开发题曾用于历史研究。"]
    for name,data in (("scores",scores),("contrasts",deltas),("matrices",cells),("audits",audits),("budget",budgets)):
        wm.csv_file(OUTPUT/f"{name}.csv",data)
    (OUTPUT/"overview.md").write_text("\n\n".join(overview)+"\n")


def main(extra=("protect-sd-lora",)):
    from . import runner
    arms = (*CORE,*extra)
    waves = [validation.PROTECTED_WAVE]
    rest = tuple(a for a in extra if a not in waves[0])
    if rest:
        waves.append(rest)
    releases = {}
    for wave in waves:
        identifier = validation.lock(wave)
        runner.verify_wave(wave,identifier)
        runner.verify_finished("formal",wave,identifier)
        releases.update(dict.fromkeys(wave,identifier))
        name = f"release-{digest(sorted(wave))[:16]}.json"
        OUTPUT.mkdir(exist_ok=True,parents=True)
        run.write_json(OUTPUT/name,read(ROOT/name))
    cases = {}
    for m in MODELS:
        for b in BENCHES:
            data = reference(m,b,"lora")[0]
            case = {}
            for a in REFERENCES:
                body = baseline(m,b,a,releases[CORE[0]],regrade=(m=="inkling" or a in ("lora","inflora")))
                case[a] = stamp(m,b,a,data,body)
            for a in arms:
                case[a] = stamp(m,b,a,data,trajectory(m,b,a,releases[a]))
            cases[m,b] = case
    publish(cases,arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extra",nargs="+",choices=tuple(k for k in HOST if k not in CORE),default=["protect-sd-lora"])
    main(tuple(p.parse_args().extra))

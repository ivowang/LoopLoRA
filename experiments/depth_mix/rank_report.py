"""Secondary U75 rank-eight analysis, separate from the 19-policy tables and envelope."""
import gzip
import json
from math import isclose, sqrt
from pathlib import Path

import numpy as np

from experiments.long_training_retention.catalog import digest, require, sha
from . import analysis as a, policy as p, records as rec, spectrum

FILE = p.HERE/"records"/"rank8.json.gz"
LABEL = "U75-r8"
REFS = ("U75", "NNNN", "OOOO", "NNNO", "NNON", "NONN", "ONNN")


def validate(archive, main):
    require(archive["main"] == p.ORIGINAL and archive["spectrum"] == sha(p.HERE/"records"/"singular.csv"),
            "Changed LoRA source or spectrum")
    stats = {r["k"]: r for r in spectrum.summaries() if r["label"] == "U75"}
    require([r["spec"]["k"] for r in archive["rows"]] == list(range(2,11)), "Incomplete rank control")
    view, errors = {}, []
    for k, row in enumerate(archive["rows"], 2):
        baseline = main[k,"U75"]
        src = baseline["spec"]
        spec = row["spec"]
        driver = digest([src["driver"], sha(p.HERE/"rank_control.py"), sha(spectrum.__file__),
                         sha(p.HERE/"run_rank.sh")])
        require(rec.check_hash(spec["factor_hash"]) and spec == dict(src, label=LABEL, rank=8,
                driver=driver, postprocess="best-rank-8", factor_hash=spec["factor_hash"]), "Changed rank policy")
        receipt = dict(key=digest(spec), receipt=[x["meta_sha256"] for x in row["cells"]])
        require(row["receipt"] == digest(receipt) and len(row["cells"]) == 10, "Wrong rank receipt")
        for c, original in zip(row["cells"], baseline["cells"], strict=True):
            rec.validate_cell(c, original)
        cpu, q = row["cpu"], row["stats"]
        require(cpu["fold"] == row["projection_sha256"] and rec.check_hash(cpu["fold"]) and
                cpu["untruncated"] == baseline["projection_sha256"] != cpu["fold"] and
                0 < cpu["bf16_different"] < cpu["bf16_total"] == 48*2048**2,
                "Unmatched CPU reconstruction")
        require(isclose(cpu["error"], q["tail"], rel_tol=1e-5, abs_tol=1e-10) and q["from_current"] > 0 and
                isclose(q["tail"],stats[k]["tail"],abs_tol=5e-9,rel_tol=1e-8) and
                isclose(q["total"],stats[k]["total"],abs_tol=5e-9,rel_tol=1e-8) and
                isclose(q["relative_gap"],stats[k]["min_gap"],abs_tol=1e-6),
                "SVD residual or eighth singular gap mismatch")
        view[k] = row
        errors.append(dict(k=k, energy_pct=100*q["tail"]/q["total"], relative_pct=100*sqrt(q["tail"]/q["total"]),
                           vs_move_pct=100*sqrt(q["tail"]/q["from_current"]),
                           bf16_pct=100*cpu["bf16_different"]/cpu["bf16_total"], gap_min=q["relative_gap"],
                           fold=cpu["fold"], uniform=cpu["untruncated"]))
    return view, errors


def calculate(main, view, draws=10000):
    require(set(view) == set(range(2,11)), "Missing supplementary rows")
    main_values = a.values(main)
    ranked = np.array([main_values[0,0], *[[x["pass"] for x in view[k]["cells"]] for k in range(2,11)]])
    values = np.array([ranked, *[main_values[p.POLICIES.index(s)] for s in REFS]])
    require(values.shape == (8,10,10,256), "Unexpected paired rank panel")
    summary = [dict(label=s, **a.means(100*obs.mean(-1))) for s, obs in zip((LABEL,*REFS), values, strict=True)]
    part = a.prompt_contributions(values)
    sample = a.resample({key: part[key] for key in ("A","R","final")}, draws=draws)
    paired = []
    for j, label in enumerate(REFS, 1):
        diff = ranked-values[j]
        seen = diff[np.tri(10,dtype=bool)]
        row = dict(label=LABEL, against=label, all_flips=int(np.sum(diff != 0)),
                   seen_flips=int(np.sum(seen != 0)), seen_gained=int(np.sum(seen > 0)), seen_lost=int(np.sum(seen < 0)))
        for key, samples in sample.items():
            row[key] = summary[0][key] - summary[j][key]
            row[key+"_lo"], row[key+"_hi"] = a.interval(samples[:,0]-samples[:,j])
        paired.append(row)
    stages, cells = [], []
    for k in range(2,11):
        s = 100*ranked[k-1].mean(-1)
        diff = ranked[k-1]-values[1, k-1]
        stages.append(dict(k=k, A=s[k-1], R=s[:k-1].mean(), dA=100*diff[k-1].mean(),
                           dR=100*diff[:k-1].mean(), seen_gained=int(np.sum(diff[:k]>0)),
                           seen_lost=int(np.sum(diff[:k]<0)), changes=int(np.sum(diff != 0))))
        for i, x in enumerate(view[k]["cells"],1):
            cells.append(dict(k=k,i=i,task=x["task"],correct=sum(x["pass"]),score=s[i-1],delta=100*diff[i-1].mean(),
                              changes=int(np.sum(diff[i-1] != 0)), output=x["sha256"], seconds=x["elapsed"],
                              tokens=sum(x["tokens"]), calls=x["calls"], peak=x["peak"]))
    return dict(stages=stages, cells=cells, paired=paired, summary=summary)


def publish(out, names, main, data):
    from .report import md, fmt, ci, write, csv_table
    for key, rows in data.items():
        csv_table(out/"rank"/(key+".csv"), rows)
    by = {(1, i): c["score"]*100 for i,c in enumerate(main[1,p.CURRENT]["cells"], 1)}
    by.update({(r["k"],r["i"]): r["score"] for r in data["cells"]})
    grid = [[f"{k} {names[k-1]}"] +
            [f"**{by[k,i]:.2f}**" if k == i else fmt(by[k,i]) for i in range(1,11)] for k in range(1,11)]
    focus = data["paired"][0]
    total = sum(r["seconds"] for r in data["cells"])
    write(out/"rank"/"README.md", [
        "# 事后对照　把 U75 的有效增量截回秩 8",
        "[主实验](../README.md) · [设计与推导](../../rank-control.md) · [逐投影频谱](../../records/singular.csv)",
        "对 $0.25M_{k-1}+0.75M_k$ 的各 Q/V 增量先做最优秩 8 截断，四轮共用，"
        "不重新训练或缩放。保持原底座和同一解码器。在已知第一组插值成绩后追加，未加入 19 组主面板。",
        "## 相同题目、阶段和训练轨迹",
        md(["安排", "新任务 A", "旧任务 R", "上一项", "更早项", "终点旧九项", "终点十项"],
           [[r["label"], *[fmt(r[k]) for k in ("A","R","previous","earlier","final_old","final")]]
            for r in data["summary"]]),
        f'与 U75 相比，已见任务的 13,824 次判分中，{focus["seen_gained"]} 次由错变对、'
        f'{focus["seen_lost"]} 次由对变错。含未见任务的 23,040 次判分中共 {focus["all_flips"]} 次改变。'
        f'独立新增 90 个单元，生成计时合计 {total/3600:.3f} 卡时。阶段 1 共用同一行。',
        "下表为 U75-r8 减去行内对照的百分点差，括号内为按题配对的 95% 区间。"
        "与主面板有相同的 10,000 次重采样。截断会同时改变方向和范数。",
        md(["减去", "ΔA", "ΔR", "Δ终点十项"],
           [[r["against"], *[ci(r,key) for key in ("A","R","final")]] for r in data["paired"]]),
        "## U75-r8 阶段 × 任务矩阵",
        "列依照左侧任务编号。各格为完整生成 pass@1（%），右上方为未见任务。",
        md(["学完的任务", *range(1,11)], grid),
        "## 截断前后",
        "每阶段合并 48 个 Q/V 投影的范数平方。尾能量占比为舍弃的第 9–16 个分量平方和占整个增量平方和的百分比。"
        "相对位移是截断误差的 Frobenius 范数与未截断 U75 到 NNNN 距离的比值。"
        "BF16 比例按每阶段 201,326,592 个融合后 Q/V 元素计数。最后两列相对 U75。",
        md(["阶段", "尾能量 %", "相对位移 %", "BF16 改变 %", "Δ新题", "Δ旧题"],
           [[q["k"], f'{q["energy_pct"]:.4f}', fmt(q["vs_move_pct"]), fmt(q["bf16_pct"]),
             fmt(r["dA"],True),fmt(r["dR"],True)] for q,r in zip(data["errors"],data["stages"],strict=True)]),
        "[频谱分组](spectra.csv) · [误差](errors.csv) · [90 个独立单元](cells.csv) · [配对](paired.csv)"
    ])


def run(out, names, main, source=FILE):
    archive = json.loads(gzip.decompress(Path(source).read_bytes()))
    view, errors = validate(archive, main)
    data = calculate(main, view)
    data.update(errors=errors, spectra=spectrum.summaries())
    publish(out, names, main, data)

"""Pair the archived multi-depth Fisher ranks. Uses CPU and the two original decode settings."""
from importlib import import_module
from math import isclose
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch

from experiments.working_memory.features import eval_inputs
from experiments.working_memory.report import csv_file, table
from looplora import run
from looplora.backends import model_snapshot

protocol = import_module("experiments.refinement-drift-seed11.protocol")
uncertainty = import_module("experiments.fisher-paths-seed11.uncertainty")
REPORT = Path(__file__).resolve().parent / "report"
BUDGET = ("task", "train_examples", "example_exposures", "updates", "tokens", "padded_tokens", "target_tokens_by_epoch")
RANKS = (8, 32)
WEIGHTS = ("weight", "current", "previous")


def check_pair(small, large):
    def config(r):
        return {k: v for k, v in r["config"].items() if k not in ("rank", "run_dir")}
    if (config(small) != config(large) or (small["config"]["rank"], large["config"]["rank"]) != RANKS
            or not small["training"] or set(small["training"]) != set(large["training"])):
        raise ValueError("Different training recipe or tasks.")
    for stage, a in small["training"].items():
        b = large["training"][stage]
        if (any(a[k] != b[k] for k in BUDGET) or sum(a["target_tokens_by_epoch"]) != a["tokens"]
                or any(a["calibration"][k] != b["calibration"][k]
                       for k in ("readout_passes", "rank", "tokens_by_depth", "tokens"))
                or a["trainable_parameters"] * 4 != b["trainable_parameters"]):
            raise ValueError("Unmatched training or parameter budget.")


def spectrum(a, b, sketches):
    """SVD of BA via thin QR. Project the SAME weight-SVD directions onto task sketches."""
    if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or a.shape[0] < 8
            or min(a.shape[1], b.shape[0]) < a.shape[0] or sketches.ndim != 3
            or sketches.shape[1] != a.shape[1] or not len(sketches)):
        raise ValueError("Mismatched LoRA factors or sketches.")
    q, ra = torch.linalg.qr(a.double().T, mode="reduced")
    rb = torch.linalg.qr(b.double(), mode="r").R
    _, singular, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    energy = singular.square()
    if not torch.isfinite(energy).all() or energy.sum() <= 0:
        raise ValueError("Non-finite or zero update.")
    sketch_energy = (vh @ (q.T @ sketches.double())).square().sum(-1) * energy
    if not torch.isfinite(sketch_energy).all():
        raise ValueError("Non-finite sketch.")
    row = dict(r95=1 + int((energy.cumsum(0) < .95*energy.sum()).sum()),
               stable_rank=float(energy.sum()/energy[0]))
    for name, v in zip(WEIGHTS, (energy, sketch_energy[-1],
                                  sketch_energy[:-1].sum(0) if len(sketches)>1 else None), strict=True):
        total = float(v.sum()) if v is not None else None
        row[name+"_energy"] = total
        row[name+"_top8_pct"] = 100*float(v[:8].sum())/total if total else None
    return row


def weights(model, bench, rank, record, order):
    path, fingerprint = protocol.checkpoint(record, len(order))
    data = torch.load(protocol.checked(path, fingerprint), map_location="cpu", weights_only=True, mmap=True)
    bank = data["bank"]
    if (data["done"] != len(order) or len(bank) != {"ouro":48, "inkling":24}[model]
            or data["config"]["rank"] != rank):
        raise ValueError("Wrong final checkpoint.")
    rows, count = [], 0
    for layer, block in sorted(bank.items()):
        state = block["all"]
        sketches = torch.stack(state["history"]).double()
        if len(sketches) != len(order) or sketches.shape[-1] != 24:
            raise ValueError("Unexpected archived sketch dimensions.")
        for i, (task, factors) in enumerate(zip(order, state["branches"], strict=True), 1):
            a, b = factors["a"], factors["b"]
            count += a.numel()+b.numel()
            if a.shape[0] != rank:
                raise ValueError("Wrong branch rank.")
            rows.append(dict(model=model, benchmark=bench, rank=rank, layer=layer, stage=i, task=task,
                             **spectrum(a, b, sketches[:i])))
    if count != sum(item["trainable_parameters"] for item in record["training"].values()):
        raise ValueError("Missing frozen branch parameters.")
    return rows


def scores(model, bench, tokenizer):
    data = {r: protocol.archive(model, bench, f"ours-rank{r}") for r in RANKS}
    small, large = (data[r][1] for r in RANKS)
    check_pair(small, large)
    cfg, order = protocol.config(small), data[8][0]["order"]
    depth = protocol.DEPTH[model]
    expected = (2, 2, 3, 3, 4, 4) if depth == 4 else (2, 2, 2, 3, 3, 3)
    if (data[32][0]["order"] != order or cfg.seed != 11 or cfg.train_depth != depth
            or cfg.auxiliary_depth_weight or cfg.shared_fisher_rank != 24 or cfg.probe_width != 8
            or tuple(cfg.shared_fisher_readouts) != expected or cfg.method != "shared_fisher_lora"
            or cfg.strength != .1 or cfg.learning_rate != .0003 or cfg.eval_split != "test"):
        raise ValueError("Wrong Fisher protocol.")
    manifest = Path(cfg.manifest)
    meta = protocol.read(manifest)
    by_task, clusters, raw = [], [], {r:{} for r in RANKS}
    n = len(order)
    key = dict(model=model, benchmark=bench)
    for i, t in enumerate(order, 1):
        run.verify_split_hash(manifest, meta, t, "test")
        records = run.evaluation_records(cfg, manifest, t, depth)
        ids = uncertainty.analysis.clusters(eval_inputs(tokenizer, cfg, t, records))
        clusters.append(ids)
        info = dict(**key, task=t, stage=i, count=len(records), clusters=len(set(ids)))
        for rank, (source, record) in data.items():
            if (source["samples"][t]["test_sha256"] != run.dataset_hash(manifest.parent / t / "test.jsonl")
                    or record["training"][str(i)]["task"] != t):
                raise ValueError("Test set or task order changed.")
            folder = Path(record["config"]["run_dir"]) / "predictions"
            values = {j: uncertainty.individual(folder/f"stage-{j}-depth-{depth}"/f"{t}.json",
                                                 t, records, record["matrix"][str(j)][t])
                      for j in {i, n}}
            raw[rank][t] = np.column_stack((values[i], values[n]))
            info[f"I{rank}"], info[f"F{rank}"] = 100*raw[rank][t].mean(axis=0)
        info["delta_I"] = info["I32"]-info["I8"]
        info["delta_F"] = info["F32"]-info["F8"]
        info["contribution"] = info["delta_F"]/n
        by_task.append(info)
    for row in by_task:
        row["without_task"] = fmean(x["delta_F"] for x in by_task if x != row)
    stats = uncertainty.intervals(order, raw, clusters, {"rank": (32,8)})["rank"]
    result = dict(**key)
    for field, name in (("A","average"), ("I","immediate"), ("BWT","bwt")):
        s = "F" if field == "A" else field
        for r in RANKS:
            result[f"{s}{r}"] = data[r][1]["metrics"][name]*100
            estimate = (fmean(t[f"F{r}"] - t[f"I{r}"] for t in by_task[:-1]) if s == "BWT"
                        else fmean(t[f"{s}{r}"] for t in by_task))
            if not isclose(result[f"{s}{r}"], estimate, abs_tol=1e-8, rel_tol=0):
                raise ValueError("Paired predictions do not reproduce the archived score.")
        diff = stats[field]
        result["delta_"+s] = diff["delta"]
        result[s+"_lower"], result[s+"_upper"] = diff["prompt_lower"], diff["prompt_upper"]
        if not isclose(result[s+"32"]-result[s+"8"], diff["delta"], abs_tol=1e-8, rel_tol=0):
            raise ValueError("Paired score does not reproduce the archived gap.")
    if not isclose(result["delta_F"], result["delta_I"]+(n-1)/n*result["delta_BWT"], abs_tol=1e-8):
        raise ValueError("Unreconciled score components.")
    for name in ("train_examples", "example_exposures", "updates", "tokens"):
        result[name] = sum(v[name] for v in small["training"].values())
    detail = []
    for rank in RANKS:
        record = data[rank][1]
        result[f"trainable{rank}"] = record["training"]["1"]["trainable_parameters"]
        result[f"state_mib{rank}"] = record["training"][str(n)]["adapter_state_tensor_bytes"]/2**20
        entries = weights(model, bench, rank, record, order)
        for metric in ("r95", "stable_rank", *(key+"_top8_pct" for key in WEIGHTS)):
            result[f"{metric}_median{rank}"] = median(row[metric] for row in entries if row[metric] is not None)
        result[f"checkpoint{rank}"] = protocol.checkpoint(record, n)[1]
        detail.extend(entries)
    return result, by_task, detail


def report(rows, tasks):
    def title(row):
        return row["model"].title()+" "+row["benchmark"].upper()
    def ci(row, field):
        return (f"{row['delta_'+field]:+.3f} "
                f"[{row[field+'_lower']:+.3f}, {row[field+'_upper']:+.3f}]")
    parts = [
        "# Multi-depth Fisher 每任务秩 8 与 32",
        "[原始主表](comparison.md) · [各项分差与逐项剔除](rank-tasks.csv) · [配对区间与开销](rank-contrast.csv) · "
        "[各阶段分支的权重谱](rank-spectra.csv) · [复算](../rank_contrast.py)",
        "使用种子 11 的原生末轮监督主表。每个底座与基准内，除秩和运行目录外两份训练配置相同。"
        "逐阶段核对样本数、样本暴露次数、步数、监督 token 和各深度的标定预算。每阶段训练一套新 Q/V 因子，旧分支冻结。"
        "两组均保留每段每投影秩 24 的 Fisher 摘要。两档均用原归档解码，未引入 Lag 实验中 Ouro 的重解码。",
        "## 分数、区间与按任务分解",
        "分差为秩 32 减秩 8，单位为百分点。F 为最终分，I 为各项即时均分。BWT 为旧项最终分减即时分，"
        "正数表示后续训练后上升。每个任务内按截断后的提示 token 分簇，有放回地抽 2,000 次。"
        "每簇中的题目在两个检查点和两个秩之间保持配对。方括号为 95% 分位区间，固定当前顺序和种子，"
        "不含训练随机性，未做多重比较校正。",
        table(["设置", "F₈", "F₃₂", "ΔF", "ΔI", "ΔBWT"],
              [[title(r), f"{r['F8']:.3f}", f"{r['F32']:.3f}", *[ci(r, k) for k in ("F","I","BWT")]]
               for r in rows], left=1),
        "下面依次从最终均分中排除一个评测任务，训练轨迹和其余任务分数不变。最大正贡献项在查看结果后选择。"
        "贡献是单项分差除以任务数。各行重新计算去掉该列后的其余任务均分。",
    ]
    cells = []
    for r in rows:
        group = [row for row in tasks if title(row) == title(r)]
        best = max(group, key=lambda x:x["delta_F"])
        cells.append([title(r), best["task"], best["count"], f"{best['delta_F']:+.3f}",
                      f"{best['contribution']:+.3f}", f"{best['without_task']:+.3f}"])
    parts.append(table(["设置", "最大正贡献项", "题数", "该项分差", "贡献", "剔除后 ΔF"], cells, left=2))
    parts.extend([
        "## 主监督预算和状态",
        "暴露量按实际参与监督更新的样本次数累计。每 1,000 次为 1k。token 只计答案及结束符。"
        "训练参数为每一阶段更新的标量数。持久张量包含末阶段全部 LoRA 因子和历史摘要，按 MiB 计。",
        table(["设置", "每遍样本", "暴露次数", "步数", "监督 token", "训练参数 8 / 32", "持久张量 8 / 32"],
              [[title(r), *[f'{r[k]:,}' for k in ("train_examples","example_exposures","updates","tokens")],
                f"{r['trainable8']:,} / {r['trainable32']:,}", f"{r['state_mib8']:g} / {r['state_mib32']:g}"]
               for r in rows], left=1),
        "## 每个任务的 Q/V 权重增量",
        "仅用 FP64 分析末阶段检查点保存的各个分支。对同一任务、同一物理 Q 或 V 的增量 "
        "$W=BA$ 做 SVD。先薄 QR 分解 $B$ 和 $A^T$，再分解中间小矩阵。"
        "表中先在每一分支计算，再对任务和投影的全部组合取中位数。"
        "r95 为覆盖 95% 平方奇异值之和的最小项数。$W_8$ 表示保留该秩 32 分支前八项所得的近似。",
        "权重列报告 $100\\|W_8\\|_F^2/\\|W\\|_F^2$。后两列在相同奇异分解下报告 "
        "$100\\|W_8 C\\|_F^2/\\|W C\\|_F^2$。$C$ 分别取该任务结束时保存的 Fisher 输入摘要和此前任务摘要的列拼接。"
        "第一阶段没有历史摘要，故该阶段的更新不参与最后一列的统计。只看单个分支，未计算多个分支的交叉项。"
        "本段没有裁剪权重后重测。以上比例不代表保留的成绩，也不表示秩 8 重新训练后得到相同方向。",
        table(["设置", "r95（秩 8）", "r95（秩 32）", "前八项占比 %", "当期摘要 %", "以前各项摘要 %"],
              [[title(r), f"{r['r95_median8']:g}", f"{r['r95_median32']:g}",
                *[f"{r[k+'_top8_pct_median32']:.2f}" for k in WEIGHTS]] for r in rows], left=1),
    ])
    return "\n\n".join(parts)+"\n"


def main():
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    tables = ([], [], [])
    for model in protocol.DEPTH:
        cfg = protocol.config(protocol.archive(model,"trace","ours-rank8")[1])
        tok = AutoTokenizer.from_pretrained(str(model_snapshot(model,cfg.cache_dir)),
                                           local_files_only=True,trust_remote_code=model=="ouro")
        for bench in protocol.BENCHMARKS:
            summary, tasks, detail = scores(model, bench, tok)
            tables[0].append(summary)
            tables[1].extend(tasks)
            tables[2].extend(detail)
    if list(map(len,tables)) != [4,36,2592]:
        raise ValueError("Missing model, task or projection.")
    for name, rows in zip(("contrast", "tasks", "spectra"), tables, strict=True):
        csv_file(REPORT/f"rank-{name}.csv",rows)
    (REPORT/"rank-contrast.md").write_text(report(tables[0],tables[1]))


if __name__ == "__main__":
    main()

"""Reconstruct the task coefficients in the effective-batch cross-entropy from the committed logs."""

from itertools import chain
from math import fsum, isclose

from .protocol import BENCHMARKS, MODELS, digest, plan, read, reference
from .report import LOGS, REPORT, decode_csv, published


def fractions(lengths, batches, rows):
    """Mean of within-step target-token shares, not shares of the pooled corpus."""
    if not rows or any(not 0 < target < total for task in lengths for total, target in task):
        raise ValueError("Empty training run or invalid causal sequences.")
    shares = [[] for _ in lengths]
    for group, row in zip(chain.from_iterable(batches), rows, strict=True):
        tokens = [0] * len(lengths)
        for t, i in group:
            tokens[t] += lengths[t][i][1]
        total = sum(tokens)
        if total != row["target_tokens"] or total == 0:
            raise ValueError("Target lengths do not reproduce the logged loss denominator.")
        for task, n in enumerate(tokens):
            shares[task].append(n / total)
    weights = [fsum(x) / len(rows) for x in shares]
    if not isclose(fsum(weights), 1., abs_tol=1e-12, rel_tol=0.):
        raise ValueError("Task coefficients must sum to one.")
    return weights


def weights(model, bench):
    published(model, bench)
    stem = f"{model}-{bench}"
    data = read(REPORT / f"{stem}.json")
    cfg, _, history = reference(model, bench)
    lengths = read(LOGS / "lengths" / f"{stem}.json")
    counts = [h["train_examples"] for h in history]
    if (digest(lengths) != data["replay"]["lengths_sha256"] or list(map(len, lengths)) != counts
            or any(cfg.epochs * sum(n for _, n in task) != h["tokens"]
                   for task, h in zip(lengths, history, strict=True))):
        raise ValueError("Task lengths differ from the audited mixed or sequential run.")
    batches = plan(counts, cfg.effective_batch, cfg.epochs, cfg.seed)
    rows = decode_csv((LOGS / f"{stem}.csv").read_text())
    values = fractions(lengths, batches, rows)
    return {h["task"]: (h["example_exposures"], h["updates"] / len(rows), h["tokens"], w)
            for h, w in zip(history, values, strict=True)}


def report():
    lines = ["# 训练样本与交叉熵中的任务权重", "",
             "顺序 LoRA 和混合 LoRA 在相同底座上使用相同的样本、轮数和监督 token。"
             "两者都在每步对有效批内所有答案 token 的交叉熵取平均。", "",
             "设 $n_{bt}$ 为第 $b$ 步中任务 $t$ 的监督 token 数，$B$ 为总优化步数。"
             "任务 $t$ 在每步的交叉熵中所占权重的平均值为 "
             r"$w_t=\frac{1}{B}\sum_{b=1}^{B}\frac{n_{bt}}{\sum_j n_{bj}}$。"
             "无该任务的步按零计。顺序训练的系数等于分配给该任务的优化步占比。"
             "这些系数描述损失的归一化，不衡量梯度大小或 AdamW 的参数位移。", "",
             "表中样本次数和监督 token 数均为训练全程合计，权重以百分比表示。"
             "监督长度含编码器附加的结束标记，不含提示和填充。"
             "按[样本长度](../logs/lengths/)与[分批方案](../protocol.py)重建分母，"
             "逐步核对[训练日志](../logs/)。[逐任务最终表现](comparison.md) · [训练配方](../README.md)", ""]
    for bench in BENCHMARKS:
        ouro, ink = (weights(model, bench) for model in MODELS)
        if list(ouro) != list(ink) or any(ouro[t][:2] != ink[t][:2] for t in ouro):
            raise ValueError("Mismatched task order, sample count or sequential update fraction.")
        lines.extend([f"## {bench.upper()}", "",
                      "| 任务 | 样本次数 | 顺序权重 | Ouro 监督 token | Ouro 混合权重 | Inkling 监督 token | Inkling 混合权重 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for task, (examples, seq, tok, mixed) in ouro.items():
            lines.append(f"| {task} | {examples:,} | {seq:.2%} | {tok:,} | {mixed:.2%} | "
                         f"{ink[task][2]:,} | {ink[task][3]:.2%} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    (REPORT / "supervision.md").write_text(report())

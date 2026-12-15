# LoopLoRA 文档

以 main 分支上的论文草稿为写作入口。本页索引完整分数、方法定义、复现实验和运行日志。 [paper.md](../paper.md) · [共享 LoRA 与多深度 Fisher](studies/shared-fisher-lora/method.md) · [指标定义](../paper.md#43-指标与矩阵)

## Ouro-1.4B 的 CRG 主结果

两档 Ours 和六条基线都采用四轮末轮监督。每张表的行是训练阶段，列是全部十个测试任务。 [主表与实验预算](../experiments/trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [机器可读分数与溯源](../experiments/trace-crg-shared-fisher-seed11/report/summary.json)

| 方法 | CRG Algorithmic |
| --- | --- |
| LoRA | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#lora) |
| O-LoRA | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#o-lora) |
| SD-LoRA | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#sd-lora) |
| InfLoRA | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#inflora) |
| HiDe-Prompt | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#hide-prompt) |
| CODA-Prompt | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#coda-prompt) |
| Ours，秩 8 | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-8) |
| Ours，秩 32 | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-32) |

## Ouro-1.4B 的 CRG 机制消融

秩 8 对照包含无 Fisher、第四轮单读出和第二、第四轮双读出。 [CRG 消融汇总](../experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic) · [CRG 各阶段矩阵](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

## TRACE 末轮监督重跑

Ouro 运行八条主轨迹和三条消融轨迹，Inkling 运行八条主轨迹。两套比较都从各自冻结底座重新训练，以原生最后一轮为唯一任务监督。 [统一监督的实验配方](../experiments/trace-native-ce-seed11/README.md) · [两套真权重预检](../experiments/trace-native-ce-seed11/README.md#真权重预检) · [SwanLab 新轨迹](../experiments/trace-native-ce-seed11/swanlab-runs.json)

Ouro 的秩 8 Ours 和 InfLoRA 均已核验完整的 8×8 矩阵，最终 OP 分别为 56.73 和 56.03。 [Ouro TRACE 秩 8 Ours](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) · [Ouro TRACE InfLoRA](../experiments/trace-native-ce-seed11/report/ouro-trace/inflora.md)

秩 32 Ours 的最终 OP 为 57.91。 [Ouro TRACE 秩 32 Ours](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank32.md)

Ouro 的顺序 LoRA 最终 OP 为 42.09，去除四个整串匹配任务答案的首尾空白后为 46.24。 [Ouro TRACE 顺序 LoRA](../experiments/trace-native-ce-seed11/report/ouro-trace/lora.md)

Ouro 的 O-LoRA 最终 OP 为 52.23，BWT 为 -5.15 个百分点。 [Ouro TRACE O-LoRA](../experiments/trace-native-ce-seed11/report/ouro-trace/o-lora.md)

Ouro 的 SD-LoRA 已完成八阶段训练与评测，严格计分下的最终 OP 为 20.82，BWT 为 -42.16 个百分点。 [SD-LoRA 完整矩阵](../experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md) · [训练核验](studies/spectral-looplora/sd-lora-audit.md#原生第四轮监督重跑)

Inkling 的顺序 LoRA 已核验完整的 8×8 矩阵。最终 OP 在严格匹配下为 22.89，去除四个整串匹配任务答案的首尾空白后为 53.90。 [Inkling TRACE 顺序 LoRA](../experiments/trace-native-ce-seed11/report/inkling-trace/lora.md) · [已核验方法的计分敏感性](../experiments/trace-native-ce-seed11/report/trace-whitespace.md)

## Inkling 2 Mini Base 的 CRG 比较

原生三轮配方已通过真权重预检，完整比较涵盖两档 Ours 和六条基线。 [论文实验设置](../paper.md#46-inkling-2-mini-base-跨底座比较) · [真权重预检](../experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json) · [SwanLab 轨迹索引](../experiments/inkling-mini-trace-crg-seed11/swanlab-runs.json)

秩 8 Ours 与 InfLoRA 已完成 10×10 全量评测，最终 pass@1 分别为 47.850% 和 47.925%。 [Inkling CRG 秩 8 Ours](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) · [Inkling CRG InfLoRA](../experiments/trace-native-ce-seed11/report/inkling-crg/inflora.md)

## 方法、复现与日志

| 内容 | 入口 |
| --- | --- |
| 六个基线 | [论文说明](../paper.md#42-对比基线) · [配置与评测](../experiments/trace-crg-seven-methods-seed11/README.md) |
| 数据与计分 | [主实验设置](../paper.md#41-实验设置) · [TRACE 数据](studies/spectral-looplora/protocol.md) · [CRG 划分](../experiments/crg-algorithmic-seed11/README.md) |
| 原始日志与复现 | [共享 LoRA 实验](../experiments/trace-crg-shared-fisher-seed11/README.md) · [独立审查](../experiments/trace-crg-shared-fisher-seed11/review.md) · [基线审查](../experiments/trace-crg-seven-methods-seed11/review.md) |
| 评测后端与实验追踪 | [Ouro vLLM](guides/ouro-vllm.md) · [SwanLab](guides/swanlab.md) · [Ouro 轨迹](../experiments/trace-crg-shared-fisher-seed11/swanlab-runs.json) · [Inkling 轨迹](../experiments/inkling-mini-trace-crg-seed11/swanlab-runs.json) |

## 补充实验与历史记录

[历史研究线、配方和结果](archive.md)

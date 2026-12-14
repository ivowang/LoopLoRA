# LoopLoRA 文档

以 main 分支上的论文草稿为写作入口。本页索引完整分数、方法定义、复现实验和运行日志。 [paper.md](../paper.md) · [共享 LoRA 与多深度 Fisher](studies/shared-fisher-lora/method.md) · [指标定义](../paper.md#43-指标与矩阵)

## Ouro-1.4B 主结果

已核验 16 张主比较矩阵。每张表的行是训练阶段，列是全部测试任务。两档 Ours 与六条基线均用四轮评测。 [主表与实验预算](../experiments/trace-crg-shared-fisher-seed11/report/main-summary.md) · [机器可读分数与溯源](../experiments/trace-crg-shared-fisher-seed11/report/summary.json)

| 方法 | TRACE 官方顺序 1 | CRG Algorithmic |
| --- | --- | --- |
| LoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#lora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#lora) |
| O-LoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#o-lora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#o-lora) |
| SD-LoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#sd-lora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#sd-lora) |
| InfLoRA | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#inflora) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#inflora) |
| HiDe-Prompt | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#hide-prompt) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#hide-prompt) |
| CODA-Prompt | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#coda-prompt) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#coda-prompt) |
| Ours，秩 8 | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#ours-rank-8) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-8) |
| Ours，秩 32 | [8×8](../experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md#ours-rank-32) | [10×10](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-32) |

## Ouro-1.4B 机制消融

每套任务流使用同一秩 8 的共享 LoRA，比较跳过 Fisher、第四轮单读出、第二及第四轮双读出与 Ours 的三读出。 [消融汇总](../experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md) · [TRACE 矩阵](../experiments/trace-crg-shared-fisher-seed11/report/trace-ablations.md) · [CRG 矩阵](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

## Inkling 2 Mini Base 主比较

三轮真权重预检已通过，正式训练与评测进行中。TRACE 与 CRG 各包含两档 Ours 和六个基线。 [论文实验设置](../paper.md#46-inkling-2-mini-base-跨底座比较) · [配方与复现](../experiments/inkling-mini-trace-crg-seed11/README.md) · [真权重预检](../experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json) · [16 条 SwanLab 轨迹](../experiments/inkling-mini-trace-crg-seed11/swanlab-runs.json)

## 方法、复现与日志

| 内容 | 入口 |
| --- | --- |
| 六个基线 | [论文说明](../paper.md#42-对比基线) · [配置与评测](../experiments/trace-crg-seven-methods-seed11/README.md) |
| 数据与计分 | [主实验设置](../paper.md#41-实验设置) · [TRACE 数据](studies/spectral-looplora/protocol.md) · [CRG 划分](../experiments/crg-algorithmic-seed11/README.md) |
| 原始日志与复现 | [共享 LoRA 实验](../experiments/trace-crg-shared-fisher-seed11/README.md) · [独立审查](../experiments/trace-crg-shared-fisher-seed11/review.md) · [基线审查](../experiments/trace-crg-seven-methods-seed11/review.md) |
| 评测后端与实验追踪 | [Ouro vLLM](guides/ouro-vllm.md) · [SwanLab](guides/swanlab.md) · [Ouro 轨迹](../experiments/trace-crg-shared-fisher-seed11/swanlab-runs.json) · [Inkling 轨迹](../experiments/inkling-mini-trace-crg-seed11/swanlab-runs.json) |

## 补充实验与历史记录

[历史研究线、配方和结果](archive.md)

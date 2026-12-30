# LoopLM 动机实验

**[换机接手指南](handoff/README.md)** · [内网拉取与两套环境](handoff/environment.md) · [恢复件、复跑和归档](handoff/runs.md)

给定相同的训练数据，批内混合 LoRA 和串行训练的表现如何随训练量、任务数变化？

| 想比较什么 | 怎么读横轴 | 看哪些实验 |
| --- | --- | --- |
| **[增加每项数据量](exposure/README.md)** | 任务集合不变，总样本暴露量从 1k 翻倍到 256k | 两个模型 × 两个基准，共九档 |
| **[增加已训练任务数](task-count/README.md)** | 固定每项暴露量，依次学完第 1 到第 10 项 | 仅 Ouro × CRG，共五档 |

所有现行结果都用原生深度、seed 101 和开发集。**混合**指批内混合的普通 LoRA。**串行原始 LoRA** 全程更新同一组参数，无持续学习机制。**串行 InfLoRA** 使用静态 InfLoRA。串行组同时报告每项刚学完时的**即时分**和全部学完后的**最终分**。

## 按模型、基准和方法看曲线与均分

| 模型 × 基准 | 混合 vs 串行原始 LoRA | 混合 vs 串行 InfLoRA | 增加任务数 |
| --- | --- | --- | --- |
| Ouro-1.4B Base × CRG | [九档均分](exposure/ouro-crg/README.md#串行原始-lora) · [均分图](figures/ouro-crg/means.png) | [九档均分](exposure/ouro-crg/README.md#串行-inflora) · [逐任务图](figures/ouro-crg/exposure.png) | [两种串行方法](task-count/README.md) |
| Ouro-1.4B Base × TRACE | — | [九档均分](exposure/ouro-trace/README.md#串行-inflora) · [逐任务图](figures/ouro-trace/exposure.png) | — |
| Inkling 2 Mini Base × CRG | — | [九档均分](exposure/inkling-crg/README.md#串行-inflora) · [逐任务图](figures/inkling-crg/exposure.png) | — |
| Inkling 2 Mini Base × TRACE | — | [九档均分](exposure/inkling-trace/README.md#串行-inflora) · [逐任务图](figures/inkling-trace/exposure.png) | — |

“—” 表示本轮未做。Ouro × CRG 的两组普通 LoRA 可直接对照 [混合逐任务图](figures/ouro-crg/mixed.png) 和 [串行逐任务图](figures/ouro-crg/plain.png)。

## 按训练量查逐任务分数

1k 是 1,000 次样本暴露，重复样本重复计数。中间四列可查各项任务的即时分与最终分，最后一列按已学任务数比较。后者在每个阶段只混合相同的前 k 项，匹配累计训练量。

| 完整预算 | Ouro × CRG | Ouro × TRACE | Inkling × CRG | Inkling × TRACE | Ouro × CRG 增加任务数 |
| ---: | --- | --- | --- | --- | --- |
| 1k | [1k](exposure/ouro-crg/immediate.md#总暴露量-1k) | [1k](exposure/ouro-trace/immediate.md#总暴露量-1k) | [1k](exposure/inkling-crg/immediate.md#总暴露量-1k) | [1k](exposure/inkling-trace/immediate.md#总暴露量-1k) | — |
| 2k | [2k](exposure/ouro-crg/immediate.md#总暴露量-2k) | [2k](exposure/ouro-trace/immediate.md#总暴露量-2k) | [2k](exposure/inkling-crg/immediate.md#总暴露量-2k) | [2k](exposure/inkling-trace/immediate.md#总暴露量-2k) | — |
| 4k | [4k](exposure/ouro-crg/immediate.md#总暴露量-4k) | [4k](exposure/ouro-trace/immediate.md#总暴露量-4k) | [4k](exposure/inkling-crg/immediate.md#总暴露量-4k) | [4k](exposure/inkling-trace/immediate.md#总暴露量-4k) | [第 1–10 项](task-count/ouro-crg/4k.md) |
| 8k | [8k](exposure/ouro-crg/immediate.md#总暴露量-8k) | [8k](exposure/ouro-trace/immediate.md#总暴露量-8k) | [8k](exposure/inkling-crg/immediate.md#总暴露量-8k) | [8k](exposure/inkling-trace/immediate.md#总暴露量-8k) | — |
| 16k | [16k](exposure/ouro-crg/immediate.md#总暴露量-16k) | [16k](exposure/ouro-trace/immediate.md#总暴露量-16k) | [16k](exposure/inkling-crg/immediate.md#总暴露量-16k) | [16k](exposure/inkling-trace/immediate.md#总暴露量-16k) | [第 1–10 项](task-count/ouro-crg/16k.md) |
| 32k | [32k](exposure/ouro-crg/immediate.md#总暴露量-32k) | [32k](exposure/ouro-trace/immediate.md#总暴露量-32k) | [32k](exposure/inkling-crg/immediate.md#总暴露量-32k) | [32k](exposure/inkling-trace/immediate.md#总暴露量-32k) | — |
| 64k | [64k](exposure/ouro-crg/immediate.md#总暴露量-64k) | [64k](exposure/ouro-trace/immediate.md#总暴露量-64k) | [64k](exposure/inkling-crg/immediate.md#总暴露量-64k) | [64k](exposure/inkling-trace/immediate.md#总暴露量-64k) | [第 1–10 项](task-count/ouro-crg/64k.md) |
| 128k | [128k](exposure/ouro-crg/immediate.md#总暴露量-128k) | [128k](exposure/ouro-trace/immediate.md#总暴露量-128k) | [128k](exposure/inkling-crg/immediate.md#总暴露量-128k) | [128k](exposure/inkling-trace/immediate.md#总暴露量-128k) | [第 1–10 项](task-count/ouro-crg/128k.md) |
| 256k | [256k](exposure/ouro-crg/immediate.md#总暴露量-256k) | [256k](exposure/ouro-trace/immediate.md#总暴露量-256k) | [256k](exposure/inkling-crg/immediate.md#总暴露量-256k) | [256k](exposure/inkling-trace/immediate.md#总暴露量-256k) | [第 1–10 项](task-count/ouro-crg/256k.md) |

例如看 [128k 的第 2 项](task-count/ouro-crg/128k.md)，三组都只学过前两项，各累计 25,600 次暴露。比较的是**当前阶段**这两项的均分。

## 延伸阅读

- [实验方案、任务顺序和指标](protocol.md) · [结果解读与例子](notes/README.md) · [论文第 4.9 节](../../paper.md#49-混合训练与串行训练的数据量曲线)
- [下载 CSV 与查看评测记录](tables/README.md) · [复现与核验](reproduce.md) · [实验代码](../../experiments/inflora_scaling/)
- [历史实验](archive/README.md)收录旧版 LoopLoRA 曲线、全参及 PEFT 的批间混合对照、循环深度与遗忘实验。

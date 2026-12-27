# Inkling 2 Mini Base × TRACE · 增加数据量

[动机实验](../../README.md) › [增加数据量](../README.md) · [实验方案](../../protocol.md)

原生深度 3，seed 101。固定 8 项任务，比较批内混合 LoRA 和串行训练。报告开发集八项原始指标的等权均分 OP。点击总暴露量查看该档的逐任务得分。

**即时**取各任务刚学完时的分数，**最终**取全部任务学完后在相同题目上的分数。混合 LoRA 取该档完整预算的全任务检查点。各任务等权，分数为百分制，分差用未舍入值计算，单位为百分点。

[逐任务即时分与最终分](immediate.md) · [均分 CSV](../../tables/inkling-trace/averages.csv) · [逐项 CSV](../../tables/inkling-trace/immediate.csv) · [空白敏感性核查](format.md)

## 串行 InfLoRA

| 总暴露量 | 混合终点 | 串行即时 | 串行最终 | 最终 − 混合 | 最终 − 即时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [1k](immediate.md#总暴露量-1k) | 52.81 | 26.37 | 26.39 | −26.42 | +0.02 |
| [2k](immediate.md#总暴露量-2k) | 60.52 | 28.28 | 28.19 | −32.32 | −0.09 |
| [4k](immediate.md#总暴露量-4k) | 61.07 | 47.37 | 47.63 | −13.44 | +0.26 |
| [8k](immediate.md#总暴露量-8k) | 63.29 | 62.44 | 61.55 | −1.73 | −0.89 |
| [16k](immediate.md#总暴露量-16k) | 64.31 | 65.14 | 65.72 | +1.41 | +0.58 |
| [32k](immediate.md#总暴露量-32k) | 65.10 | 65.18 | 65.36 | +0.27 | +0.18 |
| [64k](immediate.md#总暴露量-64k) | 67.06 | 65.85 | 65.71 | −1.35 | −0.14 |
| [128k](immediate.md#总暴露量-128k) | 65.67 | 66.31 | 66.42 | +0.76 | +0.12 |
| [256k](immediate.md#总暴露量-256k) | 65.42 | 65.86 | 64.68 | −0.74 | −1.18 |

## 逐任务曲线

![混合 LoRA 和串行 InfLoRA 逐任务分数](../../figures/inkling-trace/exposure.png)

[双图 PDF](../../figures/inkling-trace/exposure.pdf) · [混合 LoRA](../../figures/inkling-trace/mixed.png) · [串行 InfLoRA](../../figures/inkling-trace/inflora.png)

[图件下载](../../figures/inkling-trace/) · [分数与评测记录](../../tables/README.md)

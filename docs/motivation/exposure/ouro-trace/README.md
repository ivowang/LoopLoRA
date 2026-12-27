# Ouro-1.4B Base × TRACE · 增加数据量

[动机实验](../../README.md) › [增加数据量](../README.md) · [实验方案](../../protocol.md)

原生深度 4，seed 101。固定 8 项任务，比较批内混合 LoRA 和串行训练。报告开发集八项原始指标的等权均分 OP。点击总暴露量查看该档的逐任务得分。

**即时**取各任务刚学完时的分数，**最终**取全部任务学完后在相同题目上的分数。混合 LoRA 取该档完整预算的全任务检查点。各任务等权，分数为百分制，分差用未舍入值计算，单位为百分点。

[逐任务即时分与最终分](immediate.md) · [均分 CSV](../../tables/ouro-trace/averages.csv) · [逐项 CSV](../../tables/ouro-trace/immediate.csv) · [空白敏感性核查](format.md)

## 串行 InfLoRA

| 总暴露量 | 混合终点 | 串行即时 | 串行最终 | 最终 − 混合 | 最终 − 即时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [1k](immediate.md#总暴露量-1k) | 47.02 | 37.38 | 36.99 | −10.03 | −0.39 |
| [2k](immediate.md#总暴露量-2k) | 47.23 | 45.57 | 45.72 | −1.51 | +0.15 |
| [4k](immediate.md#总暴露量-4k) | 49.31 | 46.17 | 46.70 | −2.61 | +0.53 |
| [8k](immediate.md#总暴露量-8k) | 54.31 | 48.50 | 49.52 | −4.79 | +1.02 |
| [16k](immediate.md#总暴露量-16k) | 55.06 | 51.52 | 51.44 | −3.62 | −0.07 |
| [32k](immediate.md#总暴露量-32k) | 56.48 | 57.43 | 57.01 | +0.54 | −0.42 |
| [64k](immediate.md#总暴露量-64k) | 57.20 | 57.39 | 57.60 | +0.40 | +0.21 |
| [128k](immediate.md#总暴露量-128k) | 56.75 | 55.23 | 54.91 | −1.84 | −0.33 |
| [256k](immediate.md#总暴露量-256k) | 57.30 | 52.94 | 51.05 | −6.26 | −1.90 |

## 逐任务曲线

![混合 LoRA 和串行 InfLoRA 逐任务分数](../../figures/ouro-trace/exposure.png)

[双图 PDF](../../figures/ouro-trace/exposure.pdf) · [混合 LoRA](../../figures/ouro-trace/mixed.png) · [串行 InfLoRA](../../figures/ouro-trace/inflora.png)

[图件下载](../../figures/ouro-trace/) · [分数与评测记录](../../tables/README.md)

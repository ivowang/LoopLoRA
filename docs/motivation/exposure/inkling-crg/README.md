# Inkling 2 Mini Base × CRG · 增加数据量

[动机实验](../../README.md) › [增加数据量](../README.md) · [实验方案](../../protocol.md)

原生深度 3，seed 101。固定 10 项任务，比较批内混合 LoRA 和串行训练。报告开发集宏平均 pass@1。点击总暴露量查看该档的逐任务得分。

**即时**取各任务刚学完时的分数，**最终**取全部任务学完后在相同题目上的分数。混合 LoRA 取该档完整预算的全任务检查点。各任务等权，分数为百分制，分差用未舍入值计算，单位为百分点。

[逐任务即时分与最终分](immediate.md) · [均分 CSV](../../tables/inkling-crg/averages.csv) · [逐项 CSV](../../tables/inkling-crg/immediate.csv)

## 串行 InfLoRA

| 总暴露量 | 混合终点 | 串行即时 | 串行最终 | 最终 − 混合 | 最终 − 即时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [1k](immediate.md#总暴露量-1k) | 20.39 | 14.41 | 14.22 | −6.17 | −0.20 |
| [2k](immediate.md#总暴露量-2k) | 22.89 | 22.03 | 21.91 | −0.98 | −0.12 |
| [4k](immediate.md#总暴露量-4k) | 32.27 | 30.78 | 31.48 | −0.78 | +0.70 |
| [8k](immediate.md#总暴露量-8k) | 36.17 | 37.27 | 36.60 | +0.43 | −0.66 |
| [16k](immediate.md#总暴露量-16k) | 45.08 | 43.95 | 44.45 | −0.62 | +0.51 |
| [32k](immediate.md#总暴露量-32k) | 47.27 | 48.48 | 48.20 | +0.94 | −0.27 |
| [64k](immediate.md#总暴露量-64k) | 51.09 | 48.83 | 49.22 | −1.88 | +0.39 |
| [128k](immediate.md#总暴露量-128k) | 52.03 | 50.27 | 50.59 | −1.45 | +0.31 |
| [256k](immediate.md#总暴露量-256k) | 52.89 | 50.16 | 49.88 | −3.01 | −0.27 |

## 逐任务曲线

![混合 LoRA 和串行 InfLoRA 逐任务分数](../../figures/inkling-crg/exposure.png)

[双图 PDF](../../figures/inkling-crg/exposure.pdf) · [混合 LoRA](../../figures/inkling-crg/mixed.png) · [串行 InfLoRA](../../figures/inkling-crg/inflora.png)

[图件下载](../../figures/inkling-crg/) · [分数与评测记录](../../tables/README.md)

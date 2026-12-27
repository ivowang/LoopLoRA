# Ouro-1.4B Base × CRG · 增加数据量

[动机实验](../../README.md) › [增加数据量](../README.md) · [实验方案](../../protocol.md)

原生深度 4，seed 101。固定 10 项任务，比较批内混合 LoRA 和串行训练。报告开发集宏平均 pass@1。点击总暴露量查看该档的逐任务得分。

**即时**取各任务刚学完时的分数，**最终**取全部任务学完后在相同题目上的分数。混合 LoRA 取该档完整预算的全任务检查点。各任务等权，分数为百分制，分差用未舍入值计算，单位为百分点。

[逐任务即时分与最终分](immediate.md) · [均分 CSV](../../tables/ouro-crg/averages.csv) · [逐项 CSV](../../tables/ouro-crg/immediate.csv) · [增加任务数](../../task-count/README.md)

## 串行原始 LoRA

| 总暴露量 | 混合终点 | 串行即时 | 串行最终 | 最终 − 混合 | 最终 − 即时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [1k](immediate.md#总暴露量-1k) | 18.44 | 12.70 | 16.09 | −2.34 | +3.40 |
| [2k](immediate.md#总暴露量-2k) | 20.98 | 15.43 | 13.28 | −7.70 | −2.15 |
| [4k](immediate.md#总暴露量-4k) | 26.99 | 18.20 | 13.48 | −13.52 | −4.73 |
| [8k](immediate.md#总暴露量-8k) | 32.27 | 29.84 | 17.97 | −14.30 | −11.88 |
| [16k](immediate.md#总暴露量-16k) | 42.54 | 39.69 | 19.34 | −23.20 | −20.35 |
| [32k](immediate.md#总暴露量-32k) | 46.52 | 45.35 | 25.43 | −21.09 | −19.92 |
| [64k](immediate.md#总暴露量-64k) | 49.06 | 50.74 | 27.46 | −21.60 | −23.28 |
| [128k](immediate.md#总暴露量-128k) | 50.98 | 54.14 | 27.30 | −23.67 | −26.84 |
| [256k](immediate.md#总暴露量-256k) | 55.20 | 54.77 | 25.94 | −29.26 | −28.83 |

[混合曲线](../../figures/ouro-crg/mixed.png) · [串行原始 LoRA 曲线](../../figures/ouro-crg/plain.png) · [结果解读](../../notes/plain.md)

## 串行 InfLoRA

| 总暴露量 | 混合终点 | 串行即时 | 串行最终 | 最终 − 混合 | 最终 − 即时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [1k](immediate.md#总暴露量-1k) | 18.44 | 15.31 | 15.27 | −3.16 | −0.04 |
| [2k](immediate.md#总暴露量-2k) | 20.98 | 15.12 | 15.16 | −5.82 | +0.04 |
| [4k](immediate.md#总暴露量-4k) | 26.99 | 25.82 | 25.86 | −1.13 | +0.04 |
| [8k](immediate.md#总暴露量-8k) | 32.27 | 34.18 | 34.14 | +1.88 | −0.04 |
| [16k](immediate.md#总暴露量-16k) | 42.54 | 41.25 | 41.29 | −1.25 | +0.04 |
| [32k](immediate.md#总暴露量-32k) | 46.52 | 45.00 | 45.31 | −1.21 | +0.31 |
| [64k](immediate.md#总暴露量-64k) | 49.06 | 47.19 | 47.27 | −1.80 | +0.08 |
| [128k](immediate.md#总暴露量-128k) | 50.98 | 50.47 | 50.23 | −0.74 | −0.23 |
| [256k](immediate.md#总暴露量-256k) | 55.20 | 55.00 | 54.88 | −0.31 | −0.12 |

[混合曲线](../../figures/ouro-crg/mixed.png) · [串行 InfLoRA 曲线](../../figures/ouro-crg/inflora.png) · [结果解读](../../notes/inflora.md)

## 即时与最终均分

![两种串行方法的即时均分和三种方法的最终均分](../../figures/ouro-crg/means.png)

[均分图 PDF](../../figures/ouro-crg/means.pdf) · [逐任务答对情况](immediate.md#前九项中同一道题的答对情况)

## 逐任务曲线

![混合 LoRA 和串行 InfLoRA 逐任务分数](../../figures/ouro-crg/exposure.png)

[双图 PDF](../../figures/ouro-crg/exposure.pdf) · [混合 LoRA](../../figures/ouro-crg/mixed.png) · [串行 InfLoRA](../../figures/ouro-crg/inflora.png)

![串行原始 LoRA 的逐任务最终分](../../figures/ouro-crg/plain.png)

[串行原始 LoRA 曲线 PDF](../../figures/ouro-crg/plain.pdf) · [混合 LoRA 曲线 PDF](../../figures/ouro-crg/mixed.pdf)

[图件下载](../../figures/ouro-crg/) · [分数与评测记录](../../tables/README.md)

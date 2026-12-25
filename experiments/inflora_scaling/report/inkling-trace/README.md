# Inkling 2 Mini Base × TRACE

原生深度 3，seed 101。开发集分数为百分制，差值按未舍入分数计算，单位为百分点。已核对混合 LoRA 与串行 InfLoRA 的 7/9 个不同评测点。

即时分取每项任务刚结束时的检查点，最终分取学完全部任务的检查点。两种均分都按任务等权，最后一项的即时分和最终分来自同一份回答。混合 LoRA 只在匹配的样本暴露量处取分。破折号表示尚无核验结果或不在范围内，缺项不求均分。

[方案与任务顺序](../../../../docs/studies/inflora-scaling/README.md) · [原全任务混合对照](../../controls/inkling-trace.csv) · **[逐任务即时分与最终分](immediate.md)** · [均分和分解](averages.csv) · [逐项明细](tasks.csv) · [终点核验](../../evidence/inkling-trace/) · [原生回答](../../records/inkling-trace/) · [即时分回答](../../diagonal/records/inkling-trace/) · [空白敏感性核查](format.md)

## A　固定任务数

完整训练 8 项。曲线追踪终点的逐任务分数，横轴按样本暴露量翻倍。

| 总暴露 | 混合 LoRA | 串行 InfLoRA 即时 | 最终 | 最终 − 混合 |
| ---: | ---: | ---: | ---: | ---: |
| 1k | 52.81 | 26.37 | 26.39 | −26.42 |
| 2k | 60.52 | 28.28 | 28.19 | −32.32 |
| 4k | 61.07 | — | 47.63 | −13.44 |
| 8k | 63.29 | — | 61.55 | −1.73 |
| 16k | 64.31 | — | 65.72 | +1.41 |
| 32k | 65.10 | — | 65.36 | +0.27 |
| 64k | 67.06 | — | 65.71 | −1.35 |

![逐任务分数随总样本暴露量的变化](exposure.png)

[曲线 PDF](exposure.pdf) · [混合 LoRA](mixed.png) · [串行 InfLoRA](inflora.png)

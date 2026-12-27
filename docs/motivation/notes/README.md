# 结果解读

[动机实验](../README.md) · [实验方案](../protocol.md) · [原始分数](../tables/README.md)

| 想核对的问题 | 分析 | 对应数据 |
| --- | --- | --- |
| 普通 LoRA 改为串行训练后，刚学完时答对的题到最后还答对多少？ | [Ouro × CRG 逐题变化与首任务核查](plain.md) | [九档即时分与最终分](../exposure/ouro-crg/immediate.md) |
| 静态 InfLoRA 和混合 LoRA 的差异集中在哪些任务？ | [四组数据量曲线解读](inflora.md) | [两个基准的均分](../exposure/README.md#串行-inflora) |
| 增加任务时，旧任务保留和新任务学习各占多少？ | [前两项与最后两项的例子](task-count.md) | [五档阶段对照](../task-count/README.md) |
| TRACE 的原始得分有多大程度受输出空白影响？ | [同一份回答的两种计分](trace.md) | [Ouro](../exposure/ouro-trace/format.md) · [Inkling](../exposure/inkling-trace/format.md) |

混合组与串行组的分差比较训练方案。要看学完后发生的变化，应比较同一条串行轨迹中同一任务的即时分与后续分数。结果只覆盖一个训练种子和各基准的一个任务顺序。

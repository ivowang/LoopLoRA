# 历史实验

[返回现行动机实验](../README.md) · [现行实验口径](../protocol.md)

这里保留三组早期实验。它们的串行方法、数据混合方式或研究问题不同，分开查阅。

## 增加数据量时的串行 LoopLoRA

对照组使用批内混合原始 LoRA。每档串行训练独立初始化。旧实验只保存完整序列的终点成绩，没有逐项即时分。[原论文段落与归档补记](looplora/README.md)

| 模型 × 基准 | 训练量 | 分数与曲线 | 补充材料 |
| --- | --- | --- | --- |
| Ouro × CRG | 1k–512k | [十档结果](looplora/ouro-crg/report/summary.md) | [解读](looplora/ouro-crg/study.md) · [工作簿](looplora/ouro-crg/report/curves.xlsx) |
| Ouro × TRACE | 1k–512k | [原生十档](looplora/replication/report/ouro-trace/README.md) | [变长注意力实现对照](looplora/replication/packed-ouro.md) |
| Inkling × CRG | 1k–512k | [十档结果](looplora/replication/report/inkling-crg/README.md) | [与 Ouro 对照](looplora/replication/report/comparison-crg/README.md) |
| Inkling × TRACE | 1k–256k | [原表 1k–128k](looplora/replication/report/inkling-trace/README.md) · [256k 补记](looplora/README.md#归档补记) | [256k 明细](../../studies/inflora-scaling/archive-inkling-trace-256k.csv) · 512k 未完成 |

[Ouro × CRG 复现](looplora/ouro-crg/README.md) · [其余三组的方案](looplora/replication/study.md) · [原生环境与核查](looplora/replication/README.md)

## 固定遍数的早期顺序对照

这组 Ouro × CRG 实验按整批打乱，单个批次只含一个任务。与现行的批内混合实验分开报告。

| 训练方法 | 训练量 | 方法对比 | 结果 |
| --- | --- | --- | --- |
| 全参数微调 | 1 遍，16k | 串行与混合 | [均分与曲线](order/full-1epoch/README.md) · [明细](order/full-1epoch/report/summary.md) |
| 全参数微调 | 3 遍，48k | 串行与混合 | [均分与曲线](order/full-3epochs/README.md) · [明细](order/full-3epochs/report/summary.md) |
| PEFT | 1 遍、3 遍 | 串行原始 LoRA、串行 LoopLoRA、混合原始 LoRA | [六组对照](order/peft/README.md) · [明细](order/peft/report/summary.md) |

## 固定循环深度与灾难性遗忘

Ouro-1.4B Base 串行全参微调，训练和推理用相同深度。此处比较 d=1、2、3、4。

[四深度汇总](depth/extension/README.md) · [CRG](depth/extension/report/crg/summary.md) · [TRACE](depth/extension/report/trace/summary.md) · [最初的 CRG 三深度实验](depth/README.md)

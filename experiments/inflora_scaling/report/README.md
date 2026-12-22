# 静态 InfLoRA 和混合 LoRA 的配对结果

[设计、指标和预算清单](../../../docs/studies/inflora-scaling/README.md)

| 底座与基准 | A 训练量 | B 任务数 | 去重配对 | 已评 InfLoRA | 已评新增 LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ouro-1.4B Base × CRG](ouro-crg/README.md) | 1/9 | 0/20 | 1/27 | 1/27 | 0/18 |
| [Ouro-1.4B Base × TRACE](ouro-trace/README.md) | 0/9 | 0/16 | 0/23 | 0/23 | 0/14 |
| [Inkling 2 Mini Base × CRG](inkling-crg/README.md) | 0/9 | 0/20 | 0/27 | 0/27 | 0/18 |
| [Inkling 2 Mini Base × TRACE](inkling-trace/README.md) | 0/9 | 0/16 | 0/23 | 0/23 | 0/14 |

两条线共用每组 128k、256k 完整任务终点。分母合计为 100 对不同终点。配对前逐一核对主评和独立重放，单臂到达的阶段在另一臂完成后计入配对。另有 36 个原生全任务混合快照已全部复核。

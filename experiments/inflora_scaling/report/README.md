# 静态 InfLoRA 和混合 LoRA 的配对结果

[设计、指标和预算清单](../../../docs/studies/inflora-scaling/README.md)

| 底座与基准 | A 训练量 | B 任务数 | 去重配对 | 已评 InfLoRA | 已评新增 LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ouro-1.4B Base × CRG](ouro-crg/README.md) | 7/9 | 0/20 | 7/27 | 7/27 | 4/18 |
| [Ouro-1.4B Base × TRACE](ouro-trace/README.md) | 4/9 | 0/16 | 4/23 | 4/23 | 0/14 |
| [Inkling 2 Mini Base × CRG](inkling-crg/README.md) | 5/9 | 0/20 | 5/27 | 5/27 | 0/18 |
| [Inkling 2 Mini Base × TRACE](inkling-trace/README.md) | 2/9 | 0/16 | 2/23 | 2/23 | 0/14 |

两条线共用每组 128k、256k 完整任务终点。分母合计为 100 对不同终点。配对前逐一核对主评和独立重放，单臂到达的阶段在另一臂完成后计入配对。另有 36 个原生全任务混合快照已全部复核。

[四组配对均分与分解 CSV](means.csv)。表中均为开发集百分制得分。差值为串行 InfLoRA 减混合 LoRA 的百分点数，先相减再舍入。只展示已通过核验的配对。

## A　全部任务的宏平均

| 底座与基准 | 暴露 | 混合 LoRA | 串行 InfLoRA | 差值 |
| --- | ---: | ---: | ---: | ---: |
| Ouro × CRG | 1k | 18.44 | 15.27 | −3.16 |
| Ouro × CRG | 2k | 20.98 | 15.16 | −5.82 |
| Ouro × CRG | 4k | 26.99 | 25.86 | −1.13 |
| Ouro × CRG | 8k | 32.27 | 34.14 | +1.88 |
| Ouro × CRG | 16k | 42.54 | 41.29 | −1.25 |
| Ouro × CRG | 32k | 46.52 | 45.31 | −1.21 |
| Ouro × CRG | 64k | 49.06 | 47.27 | −1.80 |
| Ouro × TRACE | 1k | 47.02 | 36.99 | −10.03 |
| Ouro × TRACE | 2k | 47.23 | 45.72 | −1.51 |
| Ouro × TRACE | 4k | 49.31 | 46.70 | −2.61 |
| Ouro × TRACE | 8k | 54.31 | 49.52 | −4.79 |
| Inkling × CRG | 1k | 20.39 | 14.22 | −6.17 |
| Inkling × CRG | 2k | 22.89 | 21.91 | −0.98 |
| Inkling × CRG | 4k | 32.27 | 31.48 | −0.78 |
| Inkling × CRG | 8k | 36.17 | 36.60 | +0.43 |
| Inkling × CRG | 16k | 45.08 | 44.45 | −0.62 |
| Inkling × TRACE | 1k | 52.81 | 26.39 | −26.42 |
| Inkling × TRACE | 2k | 60.52 | 28.19 | −32.32 |

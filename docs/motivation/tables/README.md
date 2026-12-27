# 分数表与评测记录

[动机实验](../README.md) · [增加数据量](../exposure/README.md) · [增加任务数](../task-count/README.md) · [复现与离线核验](../reproduce.md)

[全部配对均分](means.csv) · [完成情况](progress.csv) · [训练与评测计划](../../studies/inflora-scaling/README.md)

**筛选规则**　均分表每行由模型与基准 `tag`、完整预算 `budget` 和已学任务数 `k` 确定。逐项表 `tasks.csv` 还要指定 `task`，阶段矩阵 `serial.csv` 还要指定 `method`。即时与最终分表 `immediate.csv` 按模型、基准、完整预算和任务查找。

固定任务数取 CRG 的 k=10 或 TRACE 的 k=8。增加任务数只取 ouro-crg 的五档预算，保留 k=1 到 10。`examples` 是实际累计暴露量，`steps` 是优化步数，`target_tokens` 是监督 token 数。

**方法**　`mixed` 是批内混合原始 LoRA，`plain` 是串行原始 LoRA，`inflora` 是串行 InfLoRA。`immediate` 和 `final` 指即时与最终。`delta_pp` 是当前 InfLoRA 减混合，`plain_delta_pp` 是当前串行原始 LoRA 减混合。`change_pp` 是最终减即时。分差单位为百分点。

**任务范围**　`seen` 为前 k 项，`old` 为前 k−1 项，`new` 为第 k 项，`future` 为其余任务，`all` 为全体。不适用或未核齐的字段留空。

## 分组下载

| 模型与基准 | 均分分解 | 各项学完与全程结束 | 各评测点 | 补充数据 |
| ---: | ---: | ---: | ---: | ---: |
| [Ouro-1.4B Base × CRG](../exposure/ouro-crg/README.md) | [均分](ouro-crg/averages.csv) | [即时与最终](ouro-crg/immediate.csv) | [逐任务](ouro-crg/tasks.csv) | [阶段矩阵](ouro-crg/serial.csv) · [答对变化](ouro-crg/changes.csv) |
| [Ouro-1.4B Base × TRACE](../exposure/ouro-trace/README.md) | [均分](ouro-trace/averages.csv) | [即时与最终](ouro-trace/immediate.csv) | [逐任务](ouro-trace/tasks.csv) | [空白均分](ouro-trace/format.csv) · [逐项核查](ouro-trace/whitespace.csv) |
| [Inkling 2 Mini Base × CRG](../exposure/inkling-crg/README.md) | [均分](inkling-crg/averages.csv) | [即时与最终](inkling-crg/immediate.csv) | [逐任务](inkling-crg/tasks.csv) | — |
| [Inkling 2 Mini Base × TRACE](../exposure/inkling-trace/README.md) | [均分](inkling-trace/averages.csv) | [即时与最终](inkling-trace/immediate.csv) | [逐任务](inkling-trace/tasks.csv) | [空白均分](inkling-trace/format.csv) · [逐项核查](inkling-trace/whitespace.csv) |

## 覆盖情况

A 为增加数据量，B 为增加已训练任务数。只补测刚学完任务的分数时，检查点不另计为配对位置。

| 底座与基准 | InfLoRA A | InfLoRA B | InfLoRA 去重 | InfLoRA 即时分 | 串行原始 LoRA 去重 | 串行原始 LoRA 即时分 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ouro × CRG](../exposure/ouro-crg/README.md) | 9/9 | 50/50 | 54/54 | [90/90](../exposure/ouro-crg/immediate.md) | 54/54 | [90/90](../exposure/ouro-crg/immediate.md) |
| [Ouro × TRACE](../exposure/ouro-trace/README.md) | 9/9 | — | 9/9 | [72/72](../exposure/ouro-trace/immediate.md) | — | — |
| [Inkling × CRG](../exposure/inkling-crg/README.md) | 9/9 | — | 9/9 | [90/90](../exposure/inkling-crg/immediate.md) | — | — |
| [Inkling × TRACE](../exposure/inkling-trace/README.md) | 9/9 | — | 9/9 | [72/72](../exposure/inkling-trace/immediate.md) | — | — |

InfLoRA 已配对 81/81 个位置。A 有 36 个终点，B 有 50 个阶段，共用 5 个终点。串行原始 LoRA 的 A 已配对 9/9，B 已配对 50/50，去重后为 54/54。仅补测当前任务的检查点不计入配对数。

## 核验材料

- **ouro-crg**　[混合基线](../../../experiments/inflora_scaling/controls/ouro-crg.csv) · [核验](../../../experiments/inflora_scaling/evidence/ouro-crg/) · [原生回答](../../../experiments/inflora_scaling/records/ouro-crg/) · [即时分回答](../../../experiments/inflora_scaling/diagonal/records/ouro-crg/) · [补充阶段](../../../experiments/inflora_scaling/extra/records/ouro-crg/) · [串行原始 LoRA](../../../experiments/inflora_scaling/plain/records/)
- **ouro-trace**　[混合基线](../../../experiments/inflora_scaling/controls/ouro-trace.csv) · [核验](../../../experiments/inflora_scaling/evidence/ouro-trace/) · [原生回答](../../../experiments/inflora_scaling/records/ouro-trace/) · [即时分回答](../../../experiments/inflora_scaling/diagonal/records/ouro-trace/)
- **inkling-crg**　[混合基线](../../../experiments/inflora_scaling/controls/inkling-crg.csv) · [核验](../../../experiments/inflora_scaling/evidence/inkling-crg/) · [原生回答](../../../experiments/inflora_scaling/records/inkling-crg/) · [即时分回答](../../../experiments/inflora_scaling/diagonal/records/inkling-crg/)
- **inkling-trace**　[混合基线](../../../experiments/inflora_scaling/controls/inkling-trace.csv) · [核验](../../../experiments/inflora_scaling/evidence/inkling-trace/) · [原生回答](../../../experiments/inflora_scaling/records/inkling-trace/) · [即时分回答](../../../experiments/inflora_scaling/diagonal/records/inkling-trace/)

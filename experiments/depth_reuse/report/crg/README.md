# CRG · 原生训练 · 256k 开发集

[全部实验](../README.md) · [阶段 × 任务矩阵](matrices.md) · [即时学习与旧题得失](tasks.md) · [逐阶段变化](path.md) · [分差与置信区间](paired.md) · [复跑差异](reference.md) · [成本与校验](training.md) · [真实权重响应](response.md) · [错误类型](errors.md) · [图表](figures/README.md)

表中只含通过完整性校验的配置。未完成的配置不填零。分数为任务等权的百分制均值。原始分数用于全部比较，方向干预、去空白重算和未学习任务分数单列。

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 55.55 | 28.32 | 27.23 | 30.25 | 52.91 | 28.98 | 1.76 |
| InfLoRA 8 | 51.02 | 50.94 | 0.08 | 0.09 | 55.16 | 1.25 | 1.17 |
| InfLoRA 10 | 53.95 | 53.59 | 0.35 | 0.39 | 52.95 | 1.25 | 0.90 |
| 逐轮复用 | 55.23 | 46.45 | 8.79 | 9.77 | 60.07 | 10.39 | 1.60 |
| Multi-depth Fisher 8 | 55.62 | 54.22 | 1.41 | 1.56 | 51.69 | 2.03 | 0.62 |
| Mixed LoRA | — | 55.47 | — | — | — | — | — |

## 补充参照

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 InfLoRA 8 | 55.20 | 54.92 | 0.27 | 0.30 | 56.99 | 1.09 | 0.82 |
| InfLoRA 8 + 历史响应正则 | 52.19 | 52.23 | -0.04 | -0.04 | 56.81 | 1.17 | 1.21 |

LoRA 与 InfLoRA 8 取此前同机 256k 重跑，训练和评测均在 A800 上。InfLoRA 8 + 历史响应正则同样来自此前同机实验，另有 14,400 题次的前向标定。Fisher、Mixed LoRA 和历史 InfLoRA 8 为另一台机器训练、在本机 A800 上复评。

## 文件

| 配置 | 数值与来源 | SwanLab |
| --- | ---: | ---: |
| LoRA | [逐题数值](../../../loop_adam/records/lora-adam.json.gz) | [核验记录](../../records/crg/tracking/lora.json) |
| InfLoRA 8 | [逐题数值](../../../loop_adam/records/inflora-adam.json.gz) | [核验记录](../../records/crg/tracking/inflora.json) |
| InfLoRA 10 | [逐题数值](../../records/crg/r10-scores.json.gz) | [核验记录](../../records/crg/tracking/r10.json) |
| 逐轮复用 | [逐题数值](../../records/crg/ours-scores.json.gz) | [核验记录](../../records/crg/tracking/ours.json) |
| Multi-depth Fisher 8 | [逐题数值](../../../lgr/records/256000/fisher.json.gz) | [核验记录](../../records/crg/tracking/fisher.json) |
| Mixed LoRA | [逐题数值](../../../lgr/records/256000/mixed.json.gz) | [核验记录](../../records/crg/tracking/mixed.json) |
| 历史 InfLoRA 8 | [逐题数值](../../../lgr/records/256000/inflora.json.gz) | [核验记录](../../records/crg/tracking/historical.json) |
| InfLoRA 8 + 历史响应正则 | [逐题数值](../../../loop_adam/records/inflora-penalty.json.gz) | [核验记录](../../records/crg/tracking/penalty.json) |

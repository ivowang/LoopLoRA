# TRACE · 去补齐训练 · 256k 开发集

[全部实验](../README.md) · [阶段 × 任务矩阵](matrices.md) · [即时学习与旧题得失](tasks.md) · [逐阶段变化](path.md) · [长度分组](lengths.md) · [分差与置信区间](paired.md) · [成本与校验](training.md) · [真实权重响应](response.md) · [图表](figures/README.md)

表中只含通过完整性校验的配置。未完成的配置不填零。分数为任务等权的百分制均值。原始分数用于全部比较，方向干预、去空白重算和未学习任务分数单列。

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| InfLoRA 8 | 56.17 | 53.60 | 2.57 | 2.93 | 34.13 | 5.42 | 2.86 |
| 逐轮复用 | 55.45 | 50.38 | 5.08 | 5.80 | 32.16 | 9.46 | 4.38 |

六个本地训练方法使用同一套去补齐计算和 A800。Fisher 与 mixed 取另一台机器上同一计算路径的存档。八项均使用本机原生 vLLM 评测。

## 文件

| 配置 | 数值与来源 | SwanLab |
| --- | ---: | ---: |
| InfLoRA 8 | [逐题数值](../../records/trace/inflora-scores.json.gz) | [核验记录](../../records/trace/tracking/inflora.json) |
| 逐轮复用 | [逐题数值](../../records/trace/ours-scores.json.gz) | [核验记录](../../records/trace/tracking/ours.json) |

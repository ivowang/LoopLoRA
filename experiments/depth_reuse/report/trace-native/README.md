# TRACE · 原生补齐复核 · 256k 开发集

[全部实验](../README.md) · [阶段 × 任务矩阵](matrices.md) · [即时学习与旧题得失](tasks.md) · [逐阶段变化](path.md) · [与混合训练的差距](mixed-gaps.md) · [分差与置信区间](paired.md) · [成本与校验](training.md) · [真实权重响应](response.md) · [图表](figures/README.md)

表中只含通过完整性校验的配置。未完成的配置不填零。分数为任务等权的百分制均值。原始分数用于全部比较，方向干预、去空白重算和未学习任务分数单列。

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐轮复用 | 55.05 | 49.93 | 5.12 | 5.85 | 40.63 | 9.07 | 3.95 |
| 历史 InfLoRA 8 | 53.03 | 51.36 | 1.66 | 1.90 | 38.32 | 4.71 | 3.04 |
| Multi-depth Fisher 8 | 53.88 | 53.57 | 0.31 | 0.35 | 30.07 | 4.88 | 4.58 |
| Mixed LoRA | — | 57.25 | — | — | — | — | — |

本表为补齐 SDPA 复核。三个对照均为另一台机器训练后在本机评测。与去补齐组分别列出。

## 文件

| 配置 | 数值与来源 | SwanLab |
| --- | ---: | ---: |
| 逐轮复用 | [逐题数值](../../records/trace-native/ours-scores.json.gz) | [核验记录](../../records/trace-native/tracking/ours.json) |
| 历史 InfLoRA 8 | [逐题数值](../../records/trace-native/historical-scores.json.gz) | [核验记录](../../records/trace-native/tracking/historical.json) |
| Multi-depth Fisher 8 | [逐题数值](../../records/trace-native/fisher-scores.json.gz) | [核验记录](../../records/trace-native/tracking/fisher.json) |
| Mixed LoRA | [逐题数值](../../records/trace-native/mixed-scores.json.gz) | [核验记录](../../records/trace-native/tracking/mixed.json) |

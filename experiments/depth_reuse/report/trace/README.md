# TRACE · 去补齐训练 · 256k 开发集

[全部实验](../README.md) · [阶段 × 任务矩阵](matrices.md) · [即时学习与旧题得失](tasks.md) · [逐阶段变化](path.md) · [与混合训练的差距](mixed-gaps.md) · [共同得分与各自领先部分](overlap.md) · [相同起点的训练曲线](first-switch.md) · [长度分组](lengths.md) · [初始方向与提交增量](alignment.md) · [四轮开关](depth-effects.md) · [分差与置信区间](paired.md) · [成本与校验](training.md) · [真实权重响应](response.md) · [冻结权重干预](interventions.md) · [当期开关](switches.md) · [图表](figures/README.md)

表中只含通过完整性校验的配置。未完成的配置不填零。分数为任务等权的百分制均值。原始分数用于全部比较，方向干预、去空白重算和未学习任务分数单列。

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 57.28 | 45.91 | 11.37 | 13.00 | 34.31 | 16.71 | 5.34 |
| InfLoRA 8 | 56.17 | 53.60 | 2.57 | 2.93 | 34.13 | 5.42 | 2.86 |
| InfLoRA 10 | 54.94 | 50.26 | 4.68 | 5.35 | 41.07 | 7.27 | 2.59 |
| 共享方向 | 56.87 | 46.89 | 9.98 | 11.40 | 32.67 | 14.81 | 4.84 |
| 合并二阶矩 | 55.40 | 51.16 | 4.24 | 4.84 | 32.68 | 9.28 | 5.04 |
| 逐轮复用 | 55.45 | 50.38 | 5.08 | 5.80 | 32.16 | 9.46 | 4.38 |
| Multi-depth Fisher 8 | 56.03 | 53.13 | 2.90 | 3.32 | 32.37 | 5.96 | 3.05 |
| Mixed LoRA | — | 55.64 | — | — | — | — | — |

## [看到原结果后增加的补空间训练](orthogonal.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 补空间逐轮增量 | 56.44 | 52.32 | 4.13 | 4.72 | 33.42 | 8.28 | 4.16 |

## [看到开关结果后增加的仅末轮训练](last-call.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅末轮额外分支 | 55.67 | 47.14 | 8.53 | 9.75 | 31.70 | 11.14 | 2.61 |

主表六个本地训练方法使用同一套去补齐计算和 A800。Fisher 与 mixed 取另一台机器上同一计算路径的存档。八项均使用本机原生 vLLM 评测。

## 距离预定提升幅度还有多少

每行取该范围内已完成的顺序对照最高终点加 2 分。顺序对照包含共享方向和合并二阶矩，不含混合训练、解码干预及事后新增的逐步约束复用、补空间逐轮增量和仅末轮额外分支。同机训练限于同一台 A800 服务器。主表另纳入异机训练的 Fisher。实际差额为目标减终点，零净降差额为目标减即时 A。正值表示仍需的分数。末列依赖开发标签，对每道题取刚学完与终点两个分数中的较高值再按任务平均，等于 P 加逐题下降量。它只描述这两次已有输出的覆盖情况，不能用来排名或限定重新训练后的得分。

| 候选 | 范围 | 对照 | 最高 P | 目标 | 实际差额 | 零净降差额 | 逐题取高 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐轮复用 | 同机训练 | InfLoRA 8 | 53.60 | 55.60 | +5.22 | +0.15 | 59.83 |
| 逐轮复用 | 主表 | InfLoRA 8 | 53.60 | 55.60 | +5.22 | +0.15 | 59.83 |
| 补空间逐轮增量 | 同机训练 | InfLoRA 8 | 53.60 | 55.60 | +3.28 | -0.84 | 60.60 |
| 补空间逐轮增量 | 主表 | InfLoRA 8 | 53.60 | 55.60 | +3.28 | -0.84 | 60.60 |
| 仅末轮额外分支 | 同机训练 | InfLoRA 8 | 53.60 | 55.60 | +8.46 | -0.07 | 58.28 |
| 仅末轮额外分支 | 主表 | InfLoRA 8 | 53.60 | 55.60 | +8.46 | -0.07 | 58.28 |

## 文件

| 配置 | 数值与来源 | SwanLab |
| --- | ---: | ---: |
| LoRA | [逐题数值](../../records/trace/lora-scores.json.gz) | [核验记录](../../records/trace/tracking/lora.json) |
| InfLoRA 8 | [逐题数值](../../records/trace/inflora-scores.json.gz) | [核验记录](../../records/trace/tracking/inflora.json) |
| InfLoRA 10 | [逐题数值](../../records/trace/r10-scores.json.gz) | [核验记录](../../records/trace/tracking/r10.json) |
| 共享方向 | [逐题数值](../../records/trace/tied-scores.json.gz) | [核验记录](../../records/trace/tracking/tied.json) |
| 合并二阶矩 | [逐题数值](../../records/trace/pooled-scores.json.gz) | [核验记录](../../records/trace/tracking/pooled.json) |
| 逐轮复用 | [逐题数值](../../records/trace/ours-scores.json.gz) | [核验记录](../../records/trace/tracking/ours.json) |
| Multi-depth Fisher 8 | [逐题数值](../../records/trace/fisher-scores.json.gz) | [核验记录](../../records/trace/tracking/fisher.json) |
| Mixed LoRA | [逐题数值](../../records/trace/mixed-scores.json.gz) | [核验记录](../../records/trace/tracking/mixed.json) |
| 补空间逐轮增量 | [逐题数值](../../records/trace/orthogonal-scores.json.gz) | [核验记录](../../records/trace/tracking/orthogonal.json) |
| 仅末轮额外分支 | [逐题数值](../../records/trace/last-call-scores.json.gz) | [核验记录](../../records/trace/tracking/last-call.json) |
| 关闭当期额外分支 | [逐题数值](../../records/trace/current-off-scores.json.gz) | [核验记录](../../records/trace/tracking/current-off.json) |
| 按响应上限缩放 | [逐题数值](../../records/trace/bounded-scores.json.gz) | [核验记录](../../records/trace/tracking/bounded.json) |

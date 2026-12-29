# CRG · 原生训练 · 256k 开发集

[全部实验](../README.md) · [阶段 × 任务矩阵](matrices.md) · [即时学习与旧题得失](tasks.md) · [逐阶段变化](path.md) · [与混合训练的差距](mixed-gaps.md) · [共同得分与各自领先部分](overlap.md) · [相同起点的训练曲线](first-switch.md) · [初始方向与提交增量](alignment.md) · [四轮开关](depth-effects.md) · [分差与置信区间](paired.md) · [复跑差异](reference.md) · [成本与校验](training.md) · [真实权重响应](response.md) · [冻结权重干预](interventions.md) · [错误类型](errors.md) · [图表](figures/README.md)

表中只含通过完整性校验的配置。未完成的配置不填零。分数为任务等权的百分制均值。原始分数用于全部比较，方向干预、去空白重算和未学习任务分数单列。

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 55.55 | 28.32 | 27.23 | 30.25 | 52.91 | 28.98 | 1.76 |
| InfLoRA 8 | 51.02 | 50.94 | 0.08 | 0.09 | 55.16 | 1.25 | 1.17 |
| InfLoRA 10 | 53.95 | 53.59 | 0.35 | 0.39 | 52.95 | 1.25 | 0.90 |
| 共享方向 | 55.27 | 40.66 | 14.61 | 16.23 | 60.33 | 16.95 | 2.34 |
| 合并二阶矩 | 53.12 | 43.63 | 9.49 | 10.55 | 57.73 | 11.72 | 2.23 |
| 逐轮复用 | 55.23 | 46.45 | 8.79 | 9.77 | 60.07 | 10.39 | 1.60 |
| Multi-depth Fisher 8 | 55.62 | 54.22 | 1.41 | 1.56 | 51.69 | 2.03 | 0.62 |
| Mixed LoRA | — | 55.47 | — | — | — | — | — |

## 补充参照

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 InfLoRA 8 | 55.20 | 54.92 | 0.27 | 0.30 | 56.99 | 1.09 | 0.82 |
| InfLoRA 8 + 历史响应正则 | 52.19 | 52.23 | -0.04 | -0.04 | 56.81 | 1.17 | 1.21 |

## [看到原结果后增加的逐步约束训练](projected.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐步约束复用 | 51.41 | 49.45 | 1.95 | 2.17 | 55.47 | 3.48 | 1.52 |

## [看到原结果后增加的补空间训练](orthogonal.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 补空间逐轮增量 | 52.93 | 50.16 | 2.77 | 3.08 | 57.07 | 4.77 | 1.99 |

## [看到开关结果后增加的仅末轮训练](last-call.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅末轮额外分支 | 51.64 | 49.92 | 1.72 | 1.91 | 56.42 | 3.44 | 1.72 |

LoRA 与 InfLoRA 8 取此前同机 256k 重跑，训练和评测均在 A800 上。InfLoRA 8 + 历史响应正则同样来自此前同机实验，另有 14,400 题次的前向标定。Fisher、Mixed LoRA 和历史 InfLoRA 8 为另一台机器训练、在本机 A800 上复评。

## 距离预定提升幅度还有多少

每行取该范围内已完成的顺序对照最高终点加 2 分。顺序对照包含共享方向和合并二阶矩，不含混合训练、解码干预及事后新增的逐步约束复用、补空间逐轮增量和仅末轮额外分支。同机训练限于同一台 A800 服务器。主表另纳入异机训练的 Fisher。实际差额为目标减终点，零净降差额为目标减即时 A。正值表示仍需的分数。末列依赖开发标签，对每道题取刚学完与终点两个分数中的较高值再按任务平均，等于 P 加逐题下降量。它只描述这两次已有输出的覆盖情况，不能用来排名或限定重新训练后的得分。

| 候选 | 范围 | 对照 | 最高 P | 目标 | 实际差额 | 零净降差额 | 逐题取高 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐轮复用 | 同机训练 | InfLoRA 10 | 53.59 | 55.59 | +9.15 | +0.36 | 56.84 |
| 逐轮复用 | 主表 | Multi-depth Fisher 8 | 54.22 | 56.22 | +9.77 | +0.98 | 56.84 |
| 逐轮复用 | 含补充参照 | 历史 InfLoRA 8 | 54.92 | 56.92 | +10.48 | +1.69 | 56.84 |
| 逐步约束复用 | 同机训练 | InfLoRA 10 | 53.59 | 55.59 | +6.14 | +4.19 | 52.93 |
| 逐步约束复用 | 主表 | Multi-depth Fisher 8 | 54.22 | 56.22 | +6.77 | +4.81 | 52.93 |
| 逐步约束复用 | 含补充参照 | 历史 InfLoRA 8 | 54.92 | 56.92 | +7.47 | +5.52 | 52.93 |
| 补空间逐轮增量 | 同机训练 | InfLoRA 10 | 53.59 | 55.59 | +5.44 | +2.66 | 54.92 |
| 补空间逐轮增量 | 主表 | Multi-depth Fisher 8 | 54.22 | 56.22 | +6.06 | +3.29 | 54.92 |
| 补空间逐轮增量 | 含补充参照 | 历史 InfLoRA 8 | 54.92 | 56.92 | +6.77 | +3.99 | 54.92 |
| 仅末轮额外分支 | 同机训练 | InfLoRA 10 | 53.59 | 55.59 | +5.67 | +3.95 | 53.36 |
| 仅末轮额外分支 | 主表 | Multi-depth Fisher 8 | 54.22 | 56.22 | +6.30 | +4.58 | 53.36 |
| 仅末轮额外分支 | 含补充参照 | 历史 InfLoRA 8 | 54.92 | 56.92 | +7.00 | +5.28 | 53.36 |

## 文件

| 配置 | 数值与来源 | SwanLab |
| --- | ---: | ---: |
| LoRA | [逐题数值](../../../loop_adam/records/lora-adam.json.gz) | [核验记录](../../records/crg/tracking/lora.json) |
| InfLoRA 8 | [逐题数值](../../../loop_adam/records/inflora-adam.json.gz) | [核验记录](../../records/crg/tracking/inflora.json) |
| InfLoRA 10 | [逐题数值](../../records/crg/r10-scores.json.gz) | [核验记录](../../records/crg/tracking/r10.json) |
| 共享方向 | [逐题数值](../../records/crg/tied-scores.json.gz) | [核验记录](../../records/crg/tracking/tied.json) |
| 合并二阶矩 | [逐题数值](../../records/crg/pooled-scores.json.gz) | [核验记录](../../records/crg/tracking/pooled.json) |
| 逐轮复用 | [逐题数值](../../records/crg/ours-scores.json.gz) | [核验记录](../../records/crg/tracking/ours.json) |
| Multi-depth Fisher 8 | [逐题数值](../../../lgr/records/256000/fisher.json.gz) | [核验记录](../../records/crg/tracking/fisher.json) |
| Mixed LoRA | [逐题数值](../../../lgr/records/256000/mixed.json.gz) | [核验记录](../../records/crg/tracking/mixed.json) |
| 历史 InfLoRA 8 | [逐题数值](../../../lgr/records/256000/inflora.json.gz) | [核验记录](../../records/crg/tracking/historical.json) |
| InfLoRA 8 + 历史响应正则 | [逐题数值](../../../loop_adam/records/inflora-penalty.json.gz) | [核验记录](../../records/crg/tracking/penalty.json) |
| 逐步约束复用 | [逐题数值](../../records/crg/projected-scores.json.gz) | [核验记录](../../records/crg/tracking/projected.json) |
| 补空间逐轮增量 | [逐题数值](../../records/crg/orthogonal-scores.json.gz) | [核验记录](../../records/crg/tracking/orthogonal.json) |
| 仅末轮额外分支 | [逐题数值](../../records/crg/last-call-scores.json.gz) | [核验记录](../../records/crg/tracking/last-call.json) |
| 关闭当期额外分支 | [逐题数值](../../records/crg/current-off-scores.json.gz) | [核验记录](../../records/crg/tracking/current-off.json) |
| 按响应上限缩放 | [逐题数值](../../records/crg/bounded-scores.json.gz) | [核验记录](../../records/crg/tracking/bounded.json) |

# CRG · 原生训练 · 与混合训练的差距

[任务原始分数](tasks.md) · [阶段矩阵](matrices.md) · [逐任务分差](mixed-gaps.csv)

本组 Mixed LoRA 终点 M 为 55.47。按任务等权计算 M−P = (M−A) + (A−P)。M−A 为混合终点减刚学完，A−P 为刚学完减顺序训练终点。M−A 同时受训练顺序、进入任务时的状态和适配方法影响。混合训练在另一台机器完成，本机统一解码。表中差值为描述统计，单位为百分点。

按每种方法各任务的净下降量事后取前两项。占比的分母是各任务正净降之和，先在任务内平均再取正部。其他任务若有回升，其幅度会减少全表净降，但不进入这个分母。下降任务不足两项时只列实际下降的任务。

| 方法 | M−A | A−P | M−P | 净下降最多的任务 | 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | -0.08 | +27.23 | +27.15 | binary_matrix、rotate_matrix | 61.3% |
| InfLoRA 8 | +4.45 | +0.08 | +4.53 | binary_matrix、base_conversion | 80.0% |
| InfLoRA 10 | +1.52 | +0.35 | +1.88 | jugs、binary_alternation | 83.3% |
| 共享方向 | +0.20 | +14.61 | +14.80 | binary_matrix、binary_alternation | 95.0% |
| 合并二阶矩 | +2.34 | +9.49 | +11.84 | binary_matrix、binary_alternation | 84.4% |
| 逐轮复用 | +0.23 | +8.79 | +9.02 | binary_matrix、binary_alternation | 84.9% |
| Multi-depth Fisher 8 | -0.16 | +1.41 | +1.25 | binary_alternation、base_conversion | 66.7% |
| 历史 InfLoRA 8 | +0.27 | +0.27 | +0.55 | string_manipulation、base_conversion | 60.0% |
| InfLoRA 8 + 历史响应正则 | +3.28 | -0.04 | +3.24 | isomorphic_strings、binary_matrix | 66.7% |
| 逐步约束复用 | +4.06 | +1.95 | +6.02 | binary_alternation、binary_matrix | 64.7% |
| 补空间逐轮增量 | +2.54 | +2.77 | +5.31 | binary_alternation、binary_matrix | 68.0% |
| 仅末轮额外分支 | +3.83 | +1.72 | +5.55 | binary_alternation、isomorphic_strings | 61.4% |

[主比较与追加训练的来源](README.md)

# TRACE · 去补齐训练 · 与混合训练的差距

[任务原始分数](tasks.md) · [阶段矩阵](matrices.md) · [逐任务分差](mixed-gaps.csv)

本组 Mixed LoRA 终点 M 为 55.64。按任务等权计算 M−P = (M−A) + (A−P)。M−A 为混合终点减刚学完，A−P 为刚学完减顺序训练终点。M−A 同时受训练顺序、进入任务时的状态和适配方法影响。混合训练在另一台机器完成，本机统一解码。表中差值为描述统计，单位为百分点。

按每种方法各任务的净下降量事后取前两项。占比的分母是各任务正净降之和，先在任务内平均再取正部。其他任务若有回升，其幅度会减少全表净降，但不进入这个分母。下降任务不足两项时只列实际下降的任务。

| 方法 | M−A | A−P | M−P | 净下降最多的任务 | 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | -1.64 | +11.37 | +9.73 | MeetingBank、FOMC | 69.9% |
| InfLoRA 8 | -0.53 | +2.57 | +2.04 | NumGLUE-cm、MeetingBank | 84.9% |
| InfLoRA 10 | +0.70 | +4.68 | +5.38 | MeetingBank、NumGLUE-cm | 65.8% |
| 共享方向 | -1.22 | +9.98 | +8.75 | MeetingBank、NumGLUE-cm | 72.5% |
| 合并二阶矩 | +0.24 | +4.24 | +4.48 | MeetingBank、C-STANCE | 71.8% |
| 逐轮复用 | +0.19 | +5.08 | +5.26 | MeetingBank、NumGLUE-cm | 74.6% |
| Multi-depth Fisher 8 | -0.39 | +2.90 | +2.51 | NumGLUE-cm、MeetingBank | 59.8% |
| 补空间逐轮增量 | -0.80 | +4.13 | +3.33 | MeetingBank、NumGLUE-cm | 85.6% |
| 仅末轮额外分支 | -0.03 | +8.53 | +8.50 | MeetingBank、NumGLUE-ds | 74.4% |

[主比较与追加训练的来源](README.md)

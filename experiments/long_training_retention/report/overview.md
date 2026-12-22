# 长程训练的开发集分数与阶段轨迹

[方法与读图](../../../docs/studies/long-training-retention/README.md) · [复算步骤](../README.md) · [原始曲线](archived.csv)

共 56 条分别训练的串行轨迹。每条预算曲线使用种子 101。各页含完整预算表、即时表现、终点表现、净遗忘、预算差分和共同答对子集。Multi-depth Fisher 页另含各选定预算的阶段表。静态 InfLoRA 在本次快照中尚无峰后预算。

| 模型及基准 | 串行方法一 | 串行方法二 | 补评中间阶段的预算 |
| --- | ---: | ---: | ---: |
| Ouro × TRACE | [Multi-depth Fisher](ouro-trace-fisher.md) | [InfLoRA](ouro-trace-inflora.md) | 64k、256k、512k |
| Inkling × TRACE | [Multi-depth Fisher](inkling-trace-fisher.md) | [InfLoRA](inkling-trace-inflora.md) | 32k、256k |
| Ouro × CRG | [Multi-depth Fisher](ouro-crg-fisher.md) | [InfLoRA](ouro-crg-inflora.md) | 256k、512k |
| Inkling × CRG | [Multi-depth Fisher](inkling-crg-fisher.md) | [InfLoRA](inkling-crg-inflora.md) | 256k、512k |

另有[静态 InfLoRA 在 Ouro CRG 的 128k 和 256k 完整阶段矩阵](inflora-ouro-crg/README.md)。这是后续归档的原机结果，在独立目录汇总，不拼接到首批曲线上。

## 最后一项训练前后，同一批旧任务的表现

TRACE 的最后一项为 20Minuten，CRG 为 ab。两次均分只取前 7 或 9 项。分差为高预算减低预算。净损失变化等于训练前分差减训练后分差，亦等于末阶段旧项损失变化乘 T/(T−1)。净损失变化后的方括号为逐项配对 95% 区间，末列为全部 39 项非首阶段旧任务损失变化的同时 95% 区间。[未舍入数值](last-stage.csv)

| 组别 | 预算 | 低档训练前 → 后 | 高档训练前 → 后 | 训练前分差 | 训练后分差 | 净损失变化 | 39 项同时区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro × TRACE | 64k → 256k | 58.01 → 58.04 | 57.16 → 55.16 | -0.85 | -2.88 | +2.03 [0.03, 4.05] | [-1.29, 5.34] |
| Inkling × TRACE | 32k → 256k | 70.74 → 70.52 | 68.55 → 66.45 | -2.20 | -4.07 | +1.87 [0.15, 3.71] | [-1.06, 4.80] |
| Ouro × CRG | 256k → 512k | 49.87 → 49.48 | 49.83 → 49.61 | -0.04 | +0.13 | -0.17 [-0.91, 0.56] | [-1.38, 1.03] |
| Inkling × CRG | 256k → 512k | 46.61 → 46.61 | 46.61 → 46.27 | 0.00 | -0.35 | +0.35 [-0.69, 1.39] | [-1.38, 2.08] |
| Ouro × TRACE | 64k → 512k | 58.01 → 58.04 | 59.60 → 56.73 | +1.58 | -1.31 | +2.89 [0.46, 5.36] | [-1.15, 6.93] |

## 图与数值文件

[峰后分解](figures/changes.pdf) · [固定题目的失答](figures/fixed-cohort.pdf) · [丢分与得分](figures/loss-gain.pdf) · [TRACE 分任务](figures/trace-tasks.pdf) · [CRG 分任务](figures/crg-tasks.pdf) · [Ouro TRACE 末档](figures/trace-last.pdf) · [TRACE 逐阶段](figures/trace-stages.pdf) · [CRG 逐阶段](figures/crg-stages.pdf) · [完整预算](figures/all-budgets.pdf) · [长程区间](figures/long-budgets.pdf) · [InfLoRA](figures/inflora-budgets.pdf)

[预算均分](budgets.csv) · [逐任务](tasks.csv) · [两档差分](contrasts.csv) · [剔除任务](by-task.csv) · [共同答对](common-correct.csv) · [失答率](common-summary.csv) · [失答剔除](common-loo.csv) · [自然停止子集](uncapped.csv)

[固定题目](fixed-cohort.csv) · [固定题目的净遗忘贡献](fixed-contribution.csv) · [留出检验](held-out.csv) · [选峰计数](selection.csv) · [阶段得分](path.csv) · [逐次转移](transitions.csv) · [阶段贡献](stages.csv)

[权重](weights.jsonl) · [开发题摘要](splits.csv) · [主分析回执](receipts.csv) · [主分析逐题数值](observations.csv.gz) · [新增阶段回执](intermediate.csv) · [新增阶段逐题数值](intermediate-items.csv.gz)

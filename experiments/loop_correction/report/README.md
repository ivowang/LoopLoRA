# 历史冲突下的分轮校正 · 开发集结果

[逐任务交互图](trajectories.html) · [论文 §4.16](../../../paper.md#416-历史冲突下的分轮校正) · [方法与复现](../README.md) · [数值归档](records) · [旧版原生解码曲线](../../long_training_retention/report/overview.md)

交互图下载后可直接用浏览器打开。点击任务行可查看每一阶段的分数，并对照退出该任务时保留的历史统计。

固定种子 101。每个预算独立完成 TRACE 8 项或 CRG 10 项训练。1k 为 1,000 次样本暴露，重复出现也计数。以下各列按同一预算、同一底座和相同 vLLM 设置比较。跨引擎复测在分组页另列。

## 最终分 P 和刚学完的分数 A

每个顺序方法列依次显示 P / A，越高越好。Mixed 只列 P。点击组名查看该预算的完整训练阶段 × 评测任务矩阵、逐题变化和历史间隔检查。

| 组别与预算 | 分轮校正 | InfLoRA | 多深度 Fisher | Mixed |
|---|---:|---:|---:|---:|
| [Ouro × CRG 64k](ouro-crg-64k.md) | 23.87 / 48.83 | 47.58 / 47.54 | 50.35 / 50.47 | 48.98 |
| [Inkling × CRG 64k](inkling-crg-64k.md) | 24.06 / 47.34 | 49.02 / 49.14 | 49.38 / 48.40 | 51.02 |

## 旧任务净遗忘和双向变化

净遗忘 F = A − P，正数表示下降，负数表示净提升。各任务按题均分，任务间再作等权平均。末项不参与本表。失分与得分列分别表示所有题中下降与上升部分的均值，二者之差为 F。

| 组别 | 分轮校正 F | InfLoRA F | 多深度 Fisher F | 分轮校正 失分 / 得分 | InfLoRA 失分 / 得分 | 多深度 Fisher 失分 / 得分 |
|---|---:|---:|---:|---:|---:|---:|
| [Ouro × CRG 64k](ouro-crg-64k.md) | 27.73 | -0.04 | 0.13 | 28.52 / 0.78 | 0.61 / 0.65 | 1.26 / 1.13 |
| [Inkling × CRG 64k](inkling-crg-64k.md) | 25.87 | 0.13 | -1.09 | 27.73 / 1.87 | 0.78 / 0.65 | 1.09 / 2.17 |

## 进入任务前、当前学习和后续变化

以下均为分轮校正减去同一行的对照。U 是当前任务开训前的分数，A − U 是该任务本段变化。两者之和等于 A。ΔP 等于 ΔA 减去旧项 ΔF 乘以旧项数占比。

| 组别 | 对照 | ΔU | Δ(A − U) | ΔA | 旧项 ΔF | ΔP |
|---|---:|---:|---:|---:|---:|---:|
| [Ouro × CRG 64k](ouro-crg-64k.md) | InfLoRA | +1.88 | -0.59 | +1.29 | +27.78 | -23.71 |
| [Ouro × CRG 64k](ouro-crg-64k.md) | 多深度 Fisher | +1.99 | -3.63 | -1.64 | +27.60 | -26.48 |
| [Inkling × CRG 64k](inkling-crg-64k.md) | InfLoRA | +3.63 | -5.43 | -1.80 | +25.74 | -24.96 |
| [Inkling × CRG 64k](inkling-crg-64k.md) | 多深度 Fisher | +1.88 | -2.93 | -1.05 | +26.95 | -25.31 |

## 校正使用量与标定间隔

更新次数不含没有历史的首段。局部增量按触发步累计一阶收益计算。终点间隔取每个旧任务的有效标定组平均，再对旧任务等权。正值表示所选历史位置相对刚学完时的平均间隔增加。位置选择和标定过程只用训练片。

| 组别 | 触发 / 有历史步数 | 触发 % | 局部增量 % | 系数 RMS | 预测 | 固定竞争者 | 当前竞争者 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Ouro × CRG 64k](ouro-crg-64k.md) | 279 / 3,600 | 7.75 | 0.0276 | 0.01636 | 1.941 | -0.958 | -3.691 |
| [Inkling × CRG 64k](inkling-crg-64k.md) | 301 / 3,600 | 8.36 | 0.0778 | 0.04128 | 3.587 | -0.796 | -4.834 |

### 按样本是否重复统计触发

只计有历史的阶段。依照原始训练行号，按有效批区分至少有一条初次出现的样本，或整批样本都在之前的更新中出现过。每列分别列出触发步数、总步数和比例。

| 组别 | 有新样本 | 触发 % | 全为重复 | 触发 % |
|---|---:|---:|---:|---:|
| [Ouro × CRG 64k](ouro-crg-64k.md) | 196 / 900 | 21.78 | 83 / 2,700 | 3.07 |
| [Inkling × CRG 64k](inkling-crg-64k.md) | 221 / 900 | 24.56 | 80 / 2,700 | 2.96 |

### 逐行核对预测与实测方向

每个有覆盖的标定组对应一条历史约束。按该组退出任务时选中的相同位置，分别在下一任务结束和整条任务流终点复算。仅在预测变化非负的行中统计实测下降。若沿用原竞争者时已下降，计入倒数第二列。若仅在重选竞争者后下降，计入末列。两列之和等于实测下降行数。对倒数第二个任务，两次读数来自同一权重。

| 组别 | 复算时点 | 有效行 | 预测非负 | 其中实测下降 | 固定时已下降 | 仅重选后下降 |
|---|---:|---:|---:|---:|---:|---:|
| Ouro × CRG 64k | 下一项 | 36 | 36 | 27 | 13 | 14 |
| Ouro × CRG 64k | 终点 | 36 | 36 | 32 | 27 | 5 |
| Inkling × CRG 64k | 下一项 | 36 | 36 | 28 | 24 | 4 |
| Inkling × CRG 64k | 终点 | 36 | 36 | 34 | 24 | 10 |

## CRG 中需要改变输入矩阵的题

事后分组，按原判分器先排除原样输出即可答对的题。数值为这个固定子集上刚学完 → 终点的正确题数。Mixed 只测终点，最后一列另给原生解码器下的分轮校正。

| 组别 | 任务 | 题数 | 分轮校正 | InfLoRA | 多深度 Fisher | Mixed | 原生分轮校正 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro × CRG 64k | binary_matrix | 233 | 220 → 0 | 227 → 228 | 223 → 230 | 230 | 220 → 0 |
| Ouro × CRG 64k | rotate_matrix | 192 | 188 → 0 | 183 → 181 | 180 → 178 | 187 | 188 → 0 |
| Inkling × CRG 64k | binary_matrix | 233 | 222 → 0 | 219 → 219 | 220 → 219 | 225 | 223 → 0 |
| Inkling × CRG 64k | rotate_matrix | 192 | 191 → 21 | 184 → 184 | 189 → 186 | 192 | 191 → 26 |

## 训练日志

SwanLab 私有项目 loora。每条记录按训练签名、步号、指标名与标量值回读核验。

| 组别 | 状态 | 步号数 | 指标序列 | 已核验标量 |
|---|---:|---:|---:|---:|
| [ours-ouro-crg-64k](https://swanlab.cn/@ziyiwang/loora/runs/looplora_0f375eabfec0be7e9372) | FINISHED | 410 | 28 | 6224 |
| [ours-inkling-crg-64k](https://swanlab.cn/@ziyiwang/loora/runs/looplora_a6a3fe700c8ed31dd1e4) | FINISHED | 410 | 28 | 6224 |

## 统计范围

- 同题误差使用任务内规范化提示文本分组，成组重采样 4,000 次，每次保留组内所有重复行，方法和阶段使用相同索引。区间为逐个比较的 2.5% 和 97.5% 分位数，不覆盖随机种子、任务顺序或其他数据集的变化。
- TRACE 的 MeetingBank、Py150、20Minuten 使用连续指标，其他五项和 CRG 用二值计分。额外列出 TRACE 空白字符敏感性、长度上限命中率和同一提示等权的分数。正式成绩使用原始文本。

## 数据文件

[swanlab.csv](swanlab.csv) · [cells.csv](cells.csv) · [transitions.csv](transitions.csv) · [endpoint-loss.csv](endpoint-loss.csv) · [training.csv](training.csv) · [paths.csv](paths.csv) · [budgets.csv](budgets.csv) · [tasks.csv](tasks.csv) · [pairs.csv](pairs.csv) · [pair-tasks.csv](pair-tasks.csv) · [margin-groups.csv](margin-groups.csv) · [margins.csv](margins.csv) · [constraint-signs.csv](constraint-signs.csv) · [probes.csv](probes.csv) · [decoders.csv](decoders.csv) · [native.csv](native.csv) · [matrix-operations.csv](matrix-operations.csv) · [readout-tasks.csv](readout-tasks.csv) · [readout.csv](readout.csv)

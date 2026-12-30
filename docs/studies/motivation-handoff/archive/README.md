# 训练量与任务数对照

[实验口径与复现记录](../README.md) · [全任务均分](exposure.csv) · [全任务逐项分数](tasks.csv) · [各阶段均分](task-count.csv) · [各阶段已见任务分数](prefix-tasks.csv)

以下六张图来自 [原报告](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation)，已在接收端从归档记录重建并与原图逐字节核对。均为种子 101 的开发集成绩。图中各点使用原机权重和原机回答。

## 固定任务集合，增加监督样本暴露量

每条混合曲线取一次连续训练中的九个快照。串行训练各档独立从底座开始。即时均分取各任务刚学完的成绩，最终均分取同一条训练结束时对所有任务的成绩。横轴按完整序列合计，重复样本重复计数。

### Ouro × CRG

![十项固定，混合 LoRA 与两种串行方法的即时和最终成绩](figures/ouro-crg/means.png)

在 256k 档，串行原始 LoRA 从即时均分 54.77 到最终均分 25.94，InfLoRA 从 55.00 到 54.88。混合 LoRA 的终点为 55.20。对应的原始逐项分数见 [tasks.csv](tasks.csv)，按 `tag=ouro-crg` 和 `budget=256000` 筛选。

### Ouro × TRACE

![Ouro 在 TRACE 八项上的混合与串行 InfLoRA 均分](figures/ouro-trace/mean-inflora.png)

InfLoRA 在 64k 和 256k 的即时均分分别为 57.39 和 52.94，最终均分分别为 57.60 和 51.05。这两档对应独立训练。256k 档内从即时到最终下降 1.90 分，差值使用未舍入均分。

### Inkling × CRG

![Inkling 在 CRG 十项上的混合与串行 InfLoRA 均分](figures/inkling-crg/mean-inflora.png)

### Inkling × TRACE

![Inkling 在 TRACE 八项上的混合与串行 InfLoRA 均分](figures/inkling-trace/mean-inflora.png)

## 固定每项暴露量，增加已学任务数

仅 Ouro × CRG。每个阶段的混合组只训练相同的前 $k$ 项，串行组学完第 $k$ 项后评测。两边实际累计暴露量相同。每个阶段只平均当时已见的任务，随着 $k$ 增大，参与平均的任务集合也会改变。

![每项 400、1600、6400 次暴露下的已见任务均分](figures/ouro-crg/prefix-extra.png)

![每项 12800、25600 次暴露下的已见任务均分](figures/ouro-crg/prefix.png)

例如十项总预算为 256k、已学五项时，实际暴露 128k。混合组前五项均分为 36.02。串行原始 LoRA 在每项刚学完时平均 34.69，学完第五项时这五项平均 12.81，学完全部十项时这五项平均 2.97。InfLoRA 的对应数值均为 36.02。

[逐阶段数据](prefix-tasks.csv)中，固定 `budget` 和 `position`，沿 `k` 读取 `*_current`，即可追踪同一项学完后的变化。`*_immediate` 和 `*_final` 分别指向该项刚学完以及第十项结束时的同一任务、同一检查点。每档共 $1+2+\cdots+10=55$ 个已见任务位置。五档的最后阶段同时出现在全任务表中。

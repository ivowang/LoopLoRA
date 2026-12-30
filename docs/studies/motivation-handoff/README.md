# Scaling Continual Learning on LoopLMs · 实验接手

[原实验曲线](archive/README.md) · [接收端复跑记录](#接收端复跑记录) · [本机复现命令](../../../experiments/motivation_handoff/README.md) · [固定报告](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation) · [源机交接](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/README.md) · [资料索引](../../README.md)

研究分两条线。第一条固定任务集合，比较相同监督样本暴露量下的批内混合与串行训练。第二条逐项增加已学习的任务，用相同任务前缀和相同累计暴露量的混合训练作对照。以下数据源自 `motivation` 的 `b861352`，训练种子 101，使用开发集、每个基准一种顺序。主分支此前的种子 11 测试集及其他 256k 研究另存。

## 数据入口

| 要查的内容 | 本页数据 | 原始材料 |
| --- | --- | --- |
| 固定完整任务集合，预算从 1k 到 256k 逐档翻倍 | [四组 × 九档均分](archive/exposure.csv) | [原始曲线与分数](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/exposure) |
| 同一任务刚学完与最后相比发生了什么 | [324 行逐任务数据](archive/tasks.csv)，其中 90 行另含串行原始 LoRA | [Ouro × CRG 逐题得失](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/tables/ouro-crg/changes.csv) |
| 已见任务数从 1 增至 10 | [Ouro × CRG 五档 × 十阶段](archive/task-count.csv) · [275 项已见任务成绩](archive/prefix-tasks.csv) | [阶段矩阵与逐项对照](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/task-count) |
| 数据顺序、方法、训练与计分 | [复现命令](../../../experiments/motivation_handoff/README.md) | [原实验方案](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/protocol.md) · [有效阶段](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/studies/inflora-scaling/active-stages.csv) |

`budget` 是完整序列的监督样本暴露量，重复计数。`examples` 是到当前阶段为止的实际累计量。CRG 十项各 1,600 条训练题，共 16,000 条，开发集 2,560 题。TRACE 使用 Order 1，八项按训练池大小分配，共 7,047 条训练题，开发集 1,683 题。各项用完一遍再洗牌。1k 代表所有任务合计 1,000 次监督暴露，标定另计。

- 每条全任务 Mixed LoRA 轨迹提供九个快照。两种串行方法在每档预算都从底座独立开始。Ouro × CRG 的 4k、16k、64k、128k、256k 另有任务数对照。前九阶段各用仅训练同一前缀的混合模型，最后阶段复用对应完整终点。一个五档终点会在两张表各出现一次，去重共 36 + 50 − 5 = 81 处。
- 设第 $k$ 项结束后在第 $i$ 项的分数为 $P_{k,i}$。`immediate` 取 $P_{i,i}$，`current` 取 $P_{k,i}$，`final` 取 $P_{T,i}$。任务数表三列均只平均 $i\le k$ 的任务。最后一项即时分与最终分来自同一份回答。混合模型没有串行的即时分。空单元格表示没有对应实验。
- Ouro 原生四轮，Inkling 原生三轮。末轮答案交叉熵，Q/V 适配。混合与串行原始 LoRA 共用一组连续更新的 rank 8 因子、学习率 0.0003。静态 InfLoRA 每项新建最多 rank 8 的分支，只训练输出因子，切换时重建优化器，学习率 0.0005。训练前与合并后各读取当前前缀至多 128 个不同样本标定。两种配方的累计容量、标定与优化过程有差异。
- CRG 使用 pass@1，TRACE 使用各项原指标。百分制任务等权宏平均。保留 TRACE 原始空白，[去空白复算](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/notes/trace.md)单列。报告采用原生贪心解码。

## 固定版本的 256k 终点

| 底座 × 基准 | 混合 LoRA | 串行 LoRA 即时 | 串行 LoRA 最终 | InfLoRA 即时 | InfLoRA 最终 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro × CRG | 55.20 | 54.77 | 25.94 | 55.00 | 54.88 |
| Ouro × TRACE | 57.30 | — | — | 52.94 | 51.05 |
| Inkling × CRG | 52.89 | — | — | 50.16 | 49.88 |
| Inkling × TRACE | 65.42 | — | — | 65.86 | 64.68 |

Ouro × CRG 前九项合计 2,304 题。比较刚学完与最终回答，串行原始 LoRA 有 770 题从对变错、32 题从错变对，静态 InfLoRA 对应为 26 和 23 题。即时分来自不同阶段，单看净变化会抵消两个方向的变化。

Ouro × TRACE 的 InfLoRA 最终分由 64k 的 57.60 降到 256k 的 51.05，256k 同一条训练的即时均分为 52.94。前一个差值跨独立训练预算，后一个差值追踪同一条训练。Inkling × TRACE 的混合组也从 64k 的 67.06 变为 256k 的 65.42。

## 本机验收范围

| 组合 | 现行训练轨迹¹ | 全任务混合 | 有效证据 | InfLoRA 配对位置 | 串行原始 LoRA 配对位置 | 即时与最终逐任务配对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro × CRG | 36 | 1 | 117 | 54 | 54 | 180 |
| Ouro × TRACE | 9 | 1 | 18 | 9 | 0 | 72 |
| Inkling × CRG | 9 | 1 | 18 | 9 | 0 | 90 |
| Inkling × TRACE | 9 | 1 | 18 | 9 | 0 | 72 |
| 合计 | 63 | 4 | 171 | 81 | 54 | 414 |

¹ 轨迹数按原始训练日志计。前缀混合训练的部分检查点来自同一轨迹。每份证据可覆盖多个阶段或多个任务。

已在接收端的新训练副本中重建[全部 67 条有效轨迹的排程](replication/plans.csv)。包括 36 条静态 InfLoRA、9 条串行原始 LoRA、18 条前缀混合与 4 条全任务混合。每步的样本顺序与分批摘要都与迁入日志一致。全任务混合只计到 256k。总计核对 314,754 步、5,019,000 次监督暴露，日志含 154,451,488 个监督 token。这是对所有轨迹求和的核验覆盖量，重复训练和重复暴露均计入。

1. **原件核验与离线重算已完成。** 校验切分、底座、无损缓存、恢复件、因子和逐题回答，重新计分主评与独立重放。四组全任务混合对照 CSV 与原提交相同。五档首任务原始 LoRA 与单任务对照的因子、合并投影和回答均一致。
2. **报告已重建。** 排程、有效范围、TRACE 格式诊断、报告页面及 31 张图的 PNG、SVG 和 PDF 在本机重建后，固定副本共 4,359 个文件与符号链接的内容与 Git 一致。保留原 ZIP，详见[其中四包的历史成员差异](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/runs.md)。当前范围不含此前暂停的 16 处配对，也不包含 512k。
3. **本机 GPU 验收单列。** 四个组合的 InfLoRA 和 LoRA 共八项预检均通过断点恢复与合并一致性检查。本机按原协议复跑 1k 并在 1k、256k 复用原权重重新生成。不同设备的新回答与训练日志独立存放，以上原始数字保持不变。

## 接收端复跑记录

[八份预检摘要](replication/preflight.csv) · [InfLoRA 首次标定](replication/first-calibration.csv) · [核验命令](../../../experiments/motivation_handoff/README.md)

在四组 1k InfLoRA 中，首任务第一次优化前的 144 个 Q/V 输入因子均与源机的对应张量有数值差异。用两组基的主夹角余弦平方的均值衡量子空间重叠，每组再对各投影等权平均，四组落在 0.99932–0.99998。该值对基向量换符号或在同一子空间内旋转不变。首批损失也有差异。这一检查定位了出现差异的时间，无法单独断定具体算子或各环节对终点的贡献。

### 1k 从底座重训

接收端使用 A800 40 GB。九条[完整训练日志的配对摘要](replication/training.csv)覆盖 556 次更新和 327,266 个监督 token。逐步核对训练批次、微批数、监督 token 数和切换位置。下表是接收端通过主评与独立重放逐题核对后的终点均分。Inkling × TRACE InfLoRA 的中间阶段即时评测另行核验。差值按未舍入成绩计算。

| 模型 × 基准 | 训练方式 | 原机 | 本机重训 | 重训减原机 |
| --- | --- | ---: | ---: | ---: |
| Ouro × CRG | 混合 LoRA | 18.438 | 18.164 | −0.273 |
| Ouro × CRG | 串行原始 LoRA | 16.094 | 14.336 | −1.758 |
| Ouro × CRG | InfLoRA | 15.273 | 15.742 | +0.469 |
| Ouro × TRACE | 混合 LoRA | 47.019 | 46.663 | −0.357 |
| Ouro × TRACE | InfLoRA | 36.994 | 42.387 | +5.393 |
| Inkling × CRG | 混合 LoRA | 20.391 | 19.844 | −0.547 |
| Inkling × CRG | InfLoRA | 14.219 | 14.688 | +0.469 |
| Inkling × TRACE | 混合 LoRA | 52.806 | 52.940 | +0.134 |
| Inkling × TRACE | InfLoRA | 26.390 | 26.375 | −0.015 |

两组 TRACE 各用第二张 A800 从头复跑一次 InfLoRA。各自 64 步的训练数据、损失、梯度范数和最终因子张量逐项相同，最终因子文件也逐字节相同。该复跑不额外生成答案。

### 原权重复评与逐题核查

Inkling × TRACE 256k InfLoRA 使用原机保存的同一份低秩因子在本机重新合并并生成，八项平均由 64.68 变为 64.88，1,683 题中有 640 题的生成 token 序列改变。两台机器合并后的 Q/V 摘要不同。接收端另用 CPU 从原始底座和因子独立重建 Q/V，摘要与本机 GPU 合并一致。这个比较包含重新合并和解码两个环节。没有重新训练 256k。

Ouro × TRACE 1k InfLoRA 的原权重在本机重新生成得到 36.83。两次推理的 Q/V 合并权重摘要相同，1,683 题中有 203 题生成 token 序列改变。改用本机重训模型，本机两组输出有 861 题的 token 序列不同。

[C-STANCE 分布复核](replication/choices.csv)是在检查分差时选取的个例。原机训练刚学完和最终均有 256 题答 B，原权重本机复评也有 256 题答 B，均为 23.83 分。本机独立重训在刚学完时有 131 题答 B、125 题答 C，得 31.64 分。最终 27 题答 B、229 题答 C，得 39.45 分。原始计分保持不变。

Inkling × TRACE 的 1k InfLoRA 在两台机器的终点评测均出现[源实验记录的空白现象](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/notes/trace.md)。ScienceQA 读取首字符，256 题的回答都以空白开头，因此命中数均为 0。只对同一批回答去掉开头空白后，原机命中 231 题，本机重训命中 229 题。混合 LoRA 两台机器在两种口径下均命中 232 题。表中保留原始计分。

首批串行复跑期间更新了外围 Bash 启动文件，导致已启动的进程在原打包命令结束后可能额外读取文件尾部。两条 Ouro 训练和 Inkling × CRG 在输出两份压缩包后因此返回非零状态。三条均已用独立进程重新核验训练记录、权重、双遍逐题核算和压缩包。后续启动使用独立导出的固定版本，保留原始进程日志。

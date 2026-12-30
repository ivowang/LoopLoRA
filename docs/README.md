# LoopLoRA 文档

以 main 分支上的论文草稿为写作入口。本页索引完整分数、方法定义、复现实验和运行日志。 [paper.md](../paper.md) · [表 1 及对照的 72 条记录](results.csv) · [两种 Fisher 基线及推导](studies/shared-fisher-lora/method.md) · [指标定义](../paper.md#43-指标与矩阵) · [归档标识](#实验名称与归档标识)

新的实验观察随复算脚本、数据和适用范围一起归档到远程 `main`，从本页链接到对应实验。论文中的结果和待验证的方案分开记录。

## Scaling Continual Learning on LoopLMs · 实证研究

[协议和数据入口](studies/motivation-handoff/README.md) · [原实验曲线](studies/motivation-handoff/archive/README.md) · [九档预算](studies/motivation-handoff/archive/exposure.csv) · [即时与最终逐项分数](studies/motivation-handoff/archive/tasks.csv) · [增加任务数](studies/motivation-handoff/archive/task-count.csv) · [逐阶段已见任务](studies/motivation-handoff/archive/prefix-tasks.csv) · [换机复现结果](studies/motivation-handoff/replication/README.md) · [复现命令](../experiments/motivation_handoff/README.md)

沿用 motivation 分支的种子 101 和开发集。训练预算按所有任务合计的监督样本暴露量计。以下此前的研究各自保留原协议。

## FFN 跨轮轨迹验证 · Ouro 256k

[论文 §4.22](../paper.md#422-同一-ffn-通道的跨轮读出) · [方法与推导](studies/ffn-trajectory/method.md) · [实验协议](../experiments/ffn_trajectory/README.md) · [为什么要同时测试习得和保留](studies/depth-reuse/beyond-mixed.md)

[生成结果与配对区间](../experiments/ffn_trajectory/report/README.md) · [CRG 任务矩阵](../experiments/ffn_trajectory/report/crg.md) · [TRACE 任务矩阵](../experiments/ffn_trajectory/report/trace.md) · [旧任务热图与逐题得失](../experiments/ffn_trajectory/report/old-answers.md) · [训练曲线](../experiments/ffn_trajectory/report/training.md)

每次从上一阶段 Multi-depth Fisher 出口独立训练。四轮读出减末轮读出的平均新任务增益差、旧任务变化差在 CRG 为 −2.778、−1.848 分，在 TRACE 为 +1.466、−0.336 分。移除 NumGLUE-cm 对应的行和列后，TRACE 两项差值为 −0.322、+0.715。各切换的 FFN 分支不串接。

[局部试步与图表](../experiments/ffn_trajectory/report/probe.md) · [逐旧任务的写入与漂移](../experiments/ffn_trajectory/report/old-cells.md) · [更小步长](../experiments/ffn_trajectory/report/local.md) · [读写交换与写入位置](../experiments/ffn_trajectory/report/diagnosis.md) · [原 Fisher 切换表](../experiments/ffn_trajectory/report/reference.md)

## 逐轮复用历史子空间 · Ouro 256k

[论文 §4.21](../paper.md#421-逐轮复用历史子空间) · [两基准对比图](../experiments/depth_reuse/report/comparison.png) · [分差 CSV](../experiments/depth_reuse/report/comparison.csv) · [完整组成绩与阶段矩阵](../experiments/depth_reuse/report/README.md) · [方法与局部最优性](studies/depth-reuse/method.md) · [实验协议与复算](../experiments/depth_reuse/README.md)

| 关注点 | 材料 |
| --- | --- |
| 超过普通 Mixed 两分需要哪些变化 | [即时成绩、可找回的题、密文任务与批次损失权重](studies/depth-reuse/beyond-mixed.md) |
| 进入下一任务时的预测和实测 | [原始 forecast](../experiments/depth_reuse/report/forecast/README.md) · [小步长、误差分解与配对比较](../experiments/depth_reuse/report/forecast/locality/README.md) |
| 从同一起点跟踪训练过程 | [CRG 第一次切换](../experiments/depth_reuse/report/crg/first-switch.md) · [TRACE 第一次切换](../experiments/depth_reuse/report/trace/first-switch.md) |
| 混合终点与顺序终点的差距 | [CRG 分解](../experiments/depth_reuse/report/crg/mixed-gaps.md) · [CRG 逐项图](../experiments/depth_reuse/report/crg/figures/mixed-gaps.pdf) · [TRACE 分解](../experiments/depth_reuse/report/trace/mixed-gaps.md) · [TRACE 逐项图](../experiments/depth_reuse/report/trace/figures/mixed-gaps.pdf) |
| 双方刚学完时都达到的成绩最终保留了多少 | [CRG 逐题交集](../experiments/depth_reuse/report/crg/overlap.md) · [CRG 分差图](../experiments/depth_reuse/report/crg/figures/overlap.pdf) · [TRACE 分数区间](../experiments/depth_reuse/report/trace/overlap.md) · [TRACE 分差图](../experiments/depth_reuse/report/trace/figures/overlap.pdf) |
| 计算路径与工程开销 | [训练与评测吞吐、GPU 采样](../experiments/depth_reuse/report/throughput.md) · [去补齐协议](../experiments/depth_reuse/README.md#trace-去补齐实验及原生计算复核) |
| CRG 十项训练 | [阶段矩阵](../experiments/depth_reuse/report/crg/matrices.md) · [开发目标差额](../experiments/depth_reuse/report/crg/README.md) · [错误类型](../experiments/depth_reuse/report/crg/errors.md) · [分支干预](../experiments/depth_reuse/report/crg/interventions.md) · [图](../experiments/depth_reuse/report/crg/figures/README.md) |
| TRACE 八项训练，去补齐 | [阶段矩阵](../experiments/depth_reuse/report/trace/matrices.md) · [开发目标差额](../experiments/depth_reuse/report/trace/README.md) · [生成长度与分差](../experiments/depth_reuse/report/trace/lengths.md) · [三条轨迹的开关与首步停止](../experiments/depth_reuse/report/trace/switches.md) · [分支干预](../experiments/depth_reuse/report/trace/interventions.md) · [图](../experiments/depth_reuse/report/trace/figures/README.md) |
| TRACE 原生补齐复核 | [四组成绩](../experiments/depth_reuse/report/trace-native/README.md) · [阶段矩阵](../experiments/depth_reuse/report/trace-native/matrices.md) · [逐任务得失](../experiments/depth_reuse/report/trace-native/tasks.md) · [图](../experiments/depth_reuse/report/trace-native/figures/README.md) |
| 逐轮开关与训练后方向 | [CRG 16 种开关](../experiments/depth_reuse/report/crg/depth-effects.md) · [TRACE 16 种开关](../experiments/depth_reuse/report/trace/depth-effects.md) · [CRG 提交方向](../experiments/depth_reuse/report/crg/alignment.md) · [TRACE 提交方向](../experiments/depth_reuse/report/trace/alignment.md) |
| 额外两维只在末轮生效 | [CRG 逐项比较与区间](../experiments/depth_reuse/report/crg/last-call.md) · [TRACE 逐项比较与区间](../experiments/depth_reuse/report/trace/last-call.md) |
| 额外两维移到补空间 | [CRG 逐项比较与区间](../experiments/depth_reuse/report/crg/orthogonal.md) · [TRACE 逐项比较与区间](../experiments/depth_reuse/report/trace/orthogonal.md) |
| 开发集结果已知后增加的补测 | [逐步约束](studies/depth-reuse/projected.md) · [补空间逐轮增量](studies/depth-reuse/orthogonal.md) · [仅末轮额外分支](studies/depth-reuse/last-call.md) · [训练后的方向](studies/depth-reuse/alignment.md) · [四轮边际作用](studies/depth-reuse/depth-effects.md) |

## 其他机制与既有实验

**256k 下的即时学习与保留**　[四组基线、逐题得失与不同任务起点](studies/long-training-retention/headroom.md) · [Ouro CRG 八条轨迹的逐题对错](studies/long-training-retention/ouro-crg-answers.csv.gz) · [各预算的分项与区间](../experiments/long_training_retention/report/learning-gaps/README.md)

**相邻阶段的逐轮 Q/V 混合 · Ouro × CRG 256k**　[论文 §4.20](../paper.md#420-相邻阶段的逐轮-qv-混合) · [19 组总表与完整阶段矩阵](../experiments/depth_mix/report/README.md) · [终点逐任务与历史失答](../experiments/depth_mix/report/terminal.md) · [六张图和复现入口](../experiments/depth_mix/README.md)

[轮次效应与配对区间](../experiments/depth_mix/report/placement.md) · [逐题得失](../experiments/depth_mix/report/answers.md) · [首个偏离与整题](../experiments/depth_mix/report/prefix.md) · [秩 8 对照](../experiments/depth_mix/report/rank/README.md) · [vLLM 复核](../experiments/depth_mix/report/audit.md) · [SwanLab](guides/swanlab.md#相邻阶段的逐轮混合) · [实验设计](superpowers/specs/2026-12-28-depth-mix-design.md) · [执行记录](superpowers/plans/2026-12-28-depth-mix.md)

**旧状态续算与失答 · Ouro × CRG 256k**　[论文 §4.19](../paper.md#419-旧状态续算与首次失答) · [主要发现](../experiments/loop_continuation/report/README.md) · [八张图](../experiments/loop_continuation/report/figures/README.md) · [开发集逐任务矩阵](../experiments/loop_continuation/report/tasks-dev.md) · [训练池逐任务矩阵](../experiments/loop_continuation/report/tasks-train.md) · [实验与复算](../experiments/loop_continuation/README.md)

[预警与匹配](../experiments/loop_continuation/report/prediction.md) · [逐轮换回旧权重](../experiments/loop_continuation/report/switches.md) · [梯度近似与精度](../experiments/loop_continuation/report/gradients.md) · [计算成本](../experiments/loop_continuation/report/compute.md) · [SwanLab](guides/swanlab.md#旧状态续算与失答) · [原假说与启动条件](superpowers/specs/2026-12-28-loop-continuation-design.md) · [执行记录](superpowers/plans/2026-12-28-loop-continuation.md)

**跨轮优化器实验 · Ouro × CRG 256k**　[论文 §4.18](../paper.md#418-ouro-在-crg-上的跨轮优化器) · [配对总表](../experiments/loop_adam/report/README.md) · [十张阶段矩阵](../experiments/loop_adam/report/matrices.md) · [实验图](../experiments/loop_adam/report/figures/README.md) · [SwanLab](guides/swanlab.md#跨轮优化器) · [从 Git 复算](../experiments/loop_adam/README.md#从-git-记录复算)

| 主题 | 文档与数据 |
|---|---|
| 方法与复现 | [实验协议](../experiments/loop_adam/README.md) · [跨轮梯度怎样调整 Adam 方向](superpowers/specs/2026-12-27-loop-optimizer-design.md) · [与基线的接入方式](superpowers/specs/2026-12-27-loop-optimizer-design.md#5-怎样接入现有方法) · [同机复跑与历史记录](../experiments/loop_adam/README.md#本机原生复跑与历史记录) |
| 方法间比较 | [各组相对 Adam](../experiments/loop_adam/report/adam.md) · [逐任务分数](../experiments/loop_adam/report/tasks.md) · [配对区间](../experiments/loop_adam/report/paired.md) · [各次切换的贡献](../experiments/loop_adam/report/path.md) · [共同答对题](../experiments/loop_adam/report/retention.md) |
| 历史响应与保留 | [累计偏移](../experiments/loop_adam/report/cumulative.md) · [与净保留逐项对照](../experiments/loop_adam/report/figures/cumulative.pdf) · [输入来源敏感性](../experiments/loop_adam/report/input-sources.md) · [InfLoRA 输入谱](../experiments/loop_adam/README.md#inflora-旧输入上的响应) |
| 固定状态换一步更新 | [损失与方向导数](../experiments/loop_adam/report/transfer.md) · [新旧题损失图](../experiments/loop_adam/report/figures/transfer.pdf) · [贪心生成](../experiments/loop_adam/report/transfer-generation.md) |
| 训练与更新方向 | [阶段均分曲线](../experiments/loop_adam/report/figures/stages.pdf) · [选向和训练开销](../experiments/loop_adam/report/training.md) · [位移与学习增益](../experiments/loop_adam/report/figures/motion.pdf) · [训练损失与即时分数](../experiments/loop_adam/report/motion.md) · [相邻更新](../experiments/loop_adam/report/adjacent.md) · [夹角图](../experiments/loop_adam/report/figures/adjacent.pdf) |
| 输出错误 | [四个任务的错误类型](../experiments/loop_adam/report/errors.md) · [矩阵任务曲线](../experiments/loop_adam/report/figures/matrices.pdf) · [倒水题给定首个符号](../experiments/loop_adam/report/jug-prefix.md) |

**其他实验与观察**

| 研究问题 | 训练预算 | 结果入口 |
|---|---|---|
| 固定 Adam 步长和一阶下降量后，更新方向能改变多少 | Ouro CRG 256k，第 8 → 9 项，1,600 步离线复算 | [几何观察与推导](../experiments/lgr/report/geometry.md) · [论文 §4.17](../paper.md#固定-adam-步长的跨轮更新几何) · [八项旧任务图](../experiments/lgr/report/figures/geometry.pdf) · [逐步结果](../experiments/lgr/report/geometry-steps.csv) · [留一项与分段对照](../experiments/lgr/report/geometry-response.csv) |
| 按调用重组梯度能否同时保留旧任务和学习新任务 | Ouro CRG，种子 101，训练 256k 题次，按开发集计分 | [方法 §2.4](../paper.md#24-跨轮梯度重组) · [实验 §4.17](../paper.md#417-ouro-在-crg-上的跨轮梯度重组) · [LGR 方法与配对实验](../experiments/lgr/README.md) · [同机复测及阶段矩阵](../experiments/lgr/report/README.md) · [实验图](../experiments/lgr/report/figures/README.md) · [旧题风险与生成失答](../experiments/lgr/report/protection.md) · [缓存内外对照](../experiments/lgr/report/coverage.md) |
| 一套共享因子能否借助轮次差异处理历史冲突 | 种子 101，64k 开发集，完成 Ouro TRACE、Ouro CRG 与 Inkling CRG，其他组已停止 | [方法 §2.3](../paper.md#23-历史冲突下的分轮校正) · [结果 §4.16](../paper.md#416-历史冲突下的分轮校正) · [推导和对照](studies/long-training-retention/research-plan.md) · [归档范围与复现步骤](../experiments/loop_correction/README.md) · [完整逐任务表和校正诊断](../experiments/loop_correction/report/README.md) · [交互图](../experiments/loop_correction/report/trajectories.html) |
| 暴露次数增加时，刚学完的分数和旧题保留怎样变化 | 种子 101，按整条任务流的样本暴露次数分档，开发集 | [论文 §4.13](../paper.md#413-训练暴露量与旧任务保留) · [按预算与任务拆分](studies/long-training-retention/README.md) · [静态 InfLoRA 高预算阶段表](../experiments/long_training_retention/report/inflora-budgets/README.md) |
| 同一训练量下，各方法的最终表现和期间变化 | 种子 11，TRACE 35.235k、CRG 48k，测试集 | [完整矩阵](#主结果与阶段矩阵) · [Multi-depth Fisher 的秩 8 与秩 32 对照](../experiments/trace-native-ce-seed11/report/rank-contrast.md) |

**即时学习与旧任务保留**　[同预算拆分与 10 页图](studies/long-training-retention/README.md#刚学完后来保住多少与混合差在哪里) · [按底座、基准和任务查看](../experiments/long_training_retention/report/learning-gaps/README.md) · [逐题分差与共同答对题](../experiments/long_training_retention/report/learning-gaps/paths.md) · [CRG 答对题交集与倒水题动作](../experiments/long_training_retention/report/learning-gaps/crg-histories.md) · [分轮校正的研究方案和待做的因果对照](studies/long-training-retention/research-plan.md)

**Ouro CRG 的混合参照**　[只混合已见任务与混合全部任务](studies/long-training-retention/README.md#全部任务混合与只混合已见任务的差别) · [五档十任务表](../experiments/long_training_retention/report/learning-gaps/prefix.md)

**共享跨轮 Q/V 适配（Lag）**　[论文 §4.15](../paper.md#415-同一-token-的跨轮-qv-适配) · [方法、控制组与解释范围](studies/cross-loop-operators/README.md) · [实验与复现](../experiments/shared_loop/README.md) · [SwanLab](guides/swanlab.md#共享跨轮-qv-适配)

| 查看内容 | 数据与图 |
|---|---|
| 同一 vLLM eager 模式下的 40 张矩阵 | [按分数打开矩阵](../experiments/shared_loop/report/overview.md) · [汇总 CSV](../experiments/shared_loop/report/scores.csv) · [全部 3,280 格](../experiments/shared_loop/report/matrices.csv) · [交互对比，下载后离线打开](../experiments/shared_loop/report/trajectories.html) |
| 旧题、末任务和配对区间 | [旧项即时与最终分](../experiments/shared_loop/report/old-task-retention.pdf) · [分差与区间图](../experiments/shared_loop/report/paired-effects.pdf) · [逐题配对](../experiments/shared_loop/report/paired.md) · [末次切换](../experiments/shared_loop/report/final-switch.md) · [TRACE 空白敏感性](../experiments/shared_loop/report/whitespace.md) · [计分对比图](../experiments/shared_loop/report/trace-whitespace.pdf) |
| CRG 两项矩阵题 | [同一批题的各阶段答对和失答类型](../experiments/shared_loop/report/matrix-retention.pdf) · [全部方法及逐阶段计数](../experiments/shared_loop/report/matrix-errors.md) |
| 开发集分支回退和关闭 | [实验范围与结果](studies/cross-loop-operators/rollback.md) · [末阶段关闭分支图](../experiments/shared_loop/report/rollback-dependence.pdf) · [各分支对新旧题的贡献](../experiments/shared_loop/report/rollback.md) · [逐任务得分](../experiments/shared_loop/report/rollback-tasks.csv) |
| 训练、推理和诊断 | [训练用量](../experiments/shared_loop/report/budget.csv) · [优化与梯度](../experiments/shared_loop/report/optimization.md) · [分支变化](../experiments/shared_loop/report/local-sources.md) · [SD-LoRA 逐次切换图](../experiments/shared_loop/report/sd-switches.pdf) · [调参片干预](../experiments/shared_loop/report/sd-interventions.md) · [vLLM 效率](studies/cross-loop-operators/throughput.md) |
| vLLM 队列改变了哪些输出 | [吞吐量、GPU 与判分变化](studies/cross-loop-operators/throughput.md#已完成的调度对照) · [12 组调度对比图](../experiments/shared_loop/report/queue-comparison.pdf) · [各任务的变化](../experiments/shared_loop/report/scheduling-tasks.csv) |

本节含 20 条新训练轨迹和 20 条复用训练权重的参照。表 1 和下方 72 条历史记录保留原有评测。Ouro 的两套评测使用不同的推理设置，比较 Lag 时请使用本节的同模式参照。

**跨轮工作记忆（表 1 的 Ours）**　[方法与投影推导](studies/working-memory/method.md) · [12 张矩阵与逐任务差异](../experiments/working_memory/report/overview.md) · [三组实验协议](studies/working-memory/README.md)

[联合训练分差与区间](../experiments/working_memory/report/joint-effects.pdf) · [即时与最终得分](../experiments/working_memory/report/immediate-final.pdf) · [逐任务交互对比](../experiments/working_memory/report/trajectories.html) · [旧任务与末任务](../experiments/working_memory/report/old-tasks.md) · [配对统计](../experiments/working_memory/report/paired.md) · [格式复核](../experiments/working_memory/report/format.md) · [论文 §4.14](../paper.md#414-跨轮工作记忆与适配器联合训练)

**长程训练中的遗忘**　[即时表现与净遗忘的分解](studies/long-training-retention/README.md) · [按模型、任务和预算查看全部表格与图](../experiments/long_training_retention/report/overview.md) · [离线复算与补推理](../experiments/long_training_retention/README.md) · [SwanLab](guides/swanlab.md#长程训练的旧任务保留)。这项研究使用种子 101 与固定开发集，单独记录在主实验之外。

**跨轮预测的冻结检查点诊断**　[32 次切换总览](../experiments/cross-loop-prediction-seed11/report/overview.md) · [18 页主图](../experiments/cross-loop-prediction-seed11/report/figures/mechanism.pdf) · [6 页补充图](../experiments/cross-loop-prediction-seed11/report/resolution/supplement.pdf) · [实验方案](studies/cross-loop-prediction/README.md) · [评测协议](studies/cross-loop-prediction/protocol.md)。主干预、拆批和近零复测均已完成。第二步训练尚未启动。

## 论文与数据索引

[可筛选的结果表](results.csv)每条训练轨迹一行。论文表 1 包含 32 条 `baseline`、4 条 `capacity`、4 条 `ours` 与 8 条 `combination` 顺序训练记录，以及 4 条离线混合训练记录。`readout_control` 和 `path_control` 分别是标定读出与梯度路径、保留目标的额外对照。`offline` 是离线混合训练。

`final` 和 `immediate` 按百分制记录，`acquisition`、`bwt`、`fwt` 的单位为百分点。末阶段预测漂移、细化漂移和末轮 KL 的单位均为 $10^{-3}$ nat。`matrix` 从仓库根目录定位到原矩阵。独立工作记忆和提示方法的 LoRA 秩留空。离线训练仅列最终分数。工作记忆三组未测量原先的预测和细化漂移，对应字段留空。各列保留六位小数，论文各表从未舍入的记录计算。

| 内容 | 直接查看 |
| --- | --- |
| 主结果与消融 | [跨底座主表](../paper.md#表-1-两个底座上的最终表现) · [同结构消融表](../paper.md#表-2-两个底座上秩-8-的-fisher-标定读出) · [Ouro](#ouro-秩-8-消融) · [Inkling](#inkling-秩-8-消融) |
| 循环梯度与细化保留消融 | [论文 §4.10](../paper.md#410-循环梯度与预测保留的消融) · [12 张阶段矩阵](#循环梯度与细化保留消融) · [按读出与路径配对](../experiments/fisher-paths-seed11/report/overview.md) · [末阶段复测](../experiments/fisher-paths-seed11/report/terminal.md) |
| 离线对照 | [LoRA 混合训练结果](#离线混合训练) · [训练预算和运行入口](../experiments/mixed-lora-seed11/README.md) · [四组在线记录](../experiments/mixed-lora-seed11/README.md#swanlab) |
| 工作记忆的指标和训练记录 | [三种配置与对照](../experiments/working_memory/report/overview.md) · [逐阶段成绩](../experiments/working_memory/report/cells.csv) · [每条轨迹的训练参数与预算](../experiments/working_memory/report/results.csv) |
| 基线的五项指标与训练资源 | [四套实验汇总](../experiments/trace-native-ce-seed11/report/comparison.md) · [参数量](../experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters) · [末阶段状态大小](../experiments/trace-native-ce-seed11/report/comparison.md#final-adapter-state-in-mib) · [精确指标与校验摘要](../experiments/trace-native-ce-seed11/report/comparison.json) |
| 方法定义 | [跨轮工作记忆](../paper.md#21-跨轮工作记忆) · [共享权重梯度与读出混合](../paper.md#32-共享权重的多读出-fisher) · [第三个任务的正则项](../paper.md#33-历史正则与合并) |
| 预测与细化的保留 | [联合 KL、Fisher 与循环展开](studies/shared-fisher-lora/method.md#预测与细化的保留) · [全词表漂移测量协议](../experiments/refinement-drift-seed11/README.md) · [首任务更新方向的交叉检验](../experiments/refinement-drift-seed11/report/directions.md) |
| 即时分数与后续变化 | [Fisher 基线的分差分解](../paper.md#47-fisher-基线的分差分解) · [逐阶段变化图](../experiments/trace-native-ce-seed11/report/stage-transfer.md) |
| 历史检查点的分布变化 | [漂移结果、图和矩阵](#预测与细化漂移) · [Multi-depth Fisher 两个秩与六基线的 48 组比较](../experiments/refinement-drift-seed11/report/baselines.md) |
| 冻结检查点干预 | [论文 §4.11](../paper.md#411-冻结检查点上的输入方向与循环干预) · [旧题变化与新题增益](../experiments/loop-interventions-seed11/report/overview.md) · [六种位移的比较](../experiments/loop-interventions-seed11/report/transfer-scores.md) · [跨轮效应](../experiments/loop-interventions-seed11/report/cross-calls.md) · [图集 PDF](../experiments/loop-interventions-seed11/report/figures/interventions.pdf) · [协议与复算](../experiments/loop-interventions-seed11/README.md) |
| 跨轮预测残差 | [论文 §4.12](../paper.md#412-同一-token-的跨轮预测残差) · [旧题和新题的表现](../experiments/cross-loop-prediction-seed11/report/overview.md) · [当前状态与跨轮梯度](../experiments/cross-loop-prediction-seed11/report/gradient.md) · [近零干预与路由检查](../experiments/cross-loop-prediction-seed11/report/resolution/overview.md) · [旧题分解](../experiments/cross-loop-prediction-seed11/report/resolution/22-tasks.png) · [补充协议](../experiments/cross-loop-prediction-seed11/resolution.md) |
| 计分与核验 | [TRACE 空白敏感性](../experiments/trace-native-ce-seed11/report/trace-whitespace.md) · [CRG 逐题比较](../experiments/trace-native-ce-seed11/report/crg-pairs.md) · [实验范围与重复计量](../paper.md#5-实验范围与重复计量) |

## 主结果与阶段矩阵

已核验 48 / 48 张主结果矩阵。**点击分数可查看完整的训练阶段 × 测试任务矩阵。** TRACE 报告严格计分的最终 OP，CRG 报告最终宏平均 pass@1，均为百分制。两套任务流都只在原生最后一轮监督，Ouro 为第 4 轮，Inkling 为第 3 轮。

每列包含八种持续学习基线、秩 32 容量对照、独立工作记忆及两项联合训练。Final Fisher 与 Multi-depth Fisher 按每任务秩 8 对齐，后者另列秩 32 的容量对照。读出集合只决定 Fisher 标定，两个基线都对截至各读出的所有调用求导。

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | [42.09](../experiments/trace-native-ce-seed11/report/ouro-trace/lora.md) | [26.775](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#lora) | [22.89](../experiments/trace-native-ce-seed11/report/inkling-trace/lora.md) | [30.625](../experiments/trace-native-ce-seed11/report/inkling-crg/lora.md) |
| O-LoRA | [52.23](../experiments/trace-native-ce-seed11/report/ouro-trace/o-lora.md) | [24.300](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#o-lora) | [60.42](../experiments/trace-native-ce-seed11/report/inkling-trace/o-lora.md) | [35.850](../experiments/trace-native-ce-seed11/report/inkling-crg/o-lora.md) |
| SD-LoRA | [20.82](../experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md) | [23.550](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#sd-lora) | [20.67](../experiments/trace-native-ce-seed11/report/inkling-trace/sd-lora.md) | [27.250](../experiments/trace-native-ce-seed11/report/inkling-crg/sd-lora.md) |
| InfLoRA | [56.03](../experiments/trace-native-ce-seed11/report/ouro-trace/inflora.md) | [43.600](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#inflora) | [64.24](../experiments/trace-native-ce-seed11/report/inkling-trace/inflora.md) | [47.925](../experiments/trace-native-ce-seed11/report/inkling-crg/inflora.md) |
| HiDe-Prompt | [49.99](../experiments/trace-native-ce-seed11/report/ouro-trace/hide-prompt.md) | [25.950](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#hide-prompt) | [52.63](../experiments/trace-native-ce-seed11/report/inkling-trace/hide-prompt.md) | [33.800](../experiments/trace-native-ce-seed11/report/inkling-crg/hide-prompt.md) |
| CODA-Prompt | [29.73](../experiments/trace-native-ce-seed11/report/ouro-trace/coda-prompt.md) | [10.175](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#coda-prompt) | [29.19](../experiments/trace-native-ce-seed11/report/inkling-trace/coda-prompt.md) | [9.075](../experiments/trace-native-ce-seed11/report/inkling-crg/coda-prompt.md) |
| Final Fisher，秩 8 | [56.85](../experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md) | [44.725](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#final-fisher) | [65.88](../experiments/inkling-fisher-ablation-seed11/report/trace/final-fisher.md) | [47.800](../experiments/inkling-fisher-ablation-seed11/report/crg/final-fisher.md) |
| Multi-depth Fisher，秩 8 | [56.73](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) | [48.300](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#multi-depth-fisher-rank-8) | [65.58](../experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) | [47.850](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) |
| Multi-depth Fisher，秩 32 | [57.91](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank32.md) | [50.000](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#multi-depth-fisher-rank-32) | [66.50](../experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank32.md) | [48.575](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank32.md) |
| Ours | [42.57](../experiments/working_memory/report/ouro-trace/wm.md) | [18.275](../experiments/working_memory/report/ouro-crg/wm.md) | [30.32](../experiments/working_memory/report/inkling-trace/wm.md) | [16.050](../experiments/working_memory/report/inkling-crg/wm.md) |
| Ours + LoRA | [36.16](../experiments/working_memory/report/ouro-trace/wm-lora.md) | [31.600](../experiments/working_memory/report/ouro-crg/wm-lora.md) | [25.85](../experiments/working_memory/report/inkling-trace/wm-lora.md) | [28.750](../experiments/working_memory/report/inkling-crg/wm-lora.md) |
| Ours + InfLoRA | [55.98](../experiments/working_memory/report/ouro-trace/wm-inflora.md) | [45.275](../experiments/working_memory/report/ouro-crg/wm-inflora.md) | [63.59](../experiments/working_memory/report/inkling-trace/wm-inflora.md) | [48.325](../experiments/working_memory/report/inkling-crg/wm-inflora.md) |

每张 TRACE 矩阵包含 8 个阶段和 8 项测试，每个阶段使用 7,794 个输入。CRG 矩阵包含 10 个阶段和 10 项测试，每阶段共 4,000 道题。顺序和样本在底座间固定，训练种子为 11。 [实验设置](../paper.md#41-实验设置) · [统一监督的复现入口](../experiments/trace-native-ce-seed11/README.md) · [SwanLab 工作记忆](guides/swanlab.md#跨轮工作记忆) · [SwanLab 基线](guides/swanlab.md#主实验)

## 离线混合训练

混合训练从第一步起就能访问基准内全部任务，使用一组秩 8 的 LoRA 因子。点击分数查看累计优化步数 × 测试任务矩阵。最终分数取自主评测流程在固定末步的首次全量生成，TRACE 为 2,220 步，CRG 为 3,000 步。四张离线矩阵独立于上方 48 张持续学习矩阵。

[按优化步数对齐的曲线](../experiments/mixed-lora-seed11/report/performance-by-step.svg) · [混合与顺序 LoRA、两种 Fisher 基线的逐任务分差](../experiments/mixed-lora-seed11/report/comparison.md) · [各任务监督量和损失权重](../experiments/mixed-lora-seed11/report/supervision.md) · [分批和核验](../experiments/mixed-lora-seed11/README.md) · [逐步日志](../experiments/mixed-lora-seed11/logs/) · [重复生成](../experiments/mixed-lora-seed11/README.md#最后一步的重复生成)

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA + mixed training（离线） | [57.12](../experiments/mixed-lora-seed11/report/ouro-trace.md) | [46.725](../experiments/mixed-lora-seed11/report/ouro-crg.md) | [64.07](../experiments/mixed-lora-seed11/report/inkling-trace.md) | [47.000](../experiments/mixed-lora-seed11/report/inkling-crg.md) |

## Ouro 秩 8 消融

每列复用主表中两种秩 8 Fisher 基线的检查点。Final Fisher 只在末轮标定，Multi-depth Fisher 在第 2、3、4 轮标定。其余两行为无 Fisher 和 Fisher(2,4)。无 Fisher 仍保留逐任务分支，顺序 LoRA 则持续改写同一组因子。

| 方法 | TRACE OP | CRG pass@1 |
| --- | ---: | ---: |
| Multi-depth Fisher（2,3,4） | [56.73](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) | [48.300](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#multi-depth-fisher-rank-8) |
| 无 Fisher | [28.47](../experiments/trace-native-ce-seed11/report/ouro-trace/without-fisher.md) | [29.175](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#no-fisher) |
| Final Fisher（4） | [56.85](../experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md) | [44.725](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#final-fisher) |
| Fisher(2,4) | [58.28](../experiments/trace-native-ce-seed11/report/ouro-trace/fisher24.md) | [48.950](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#fisher-24) |

[消融设计与指标](../paper.md#45-ouro-上秩-8-的机制消融) · [CRG 消融汇总](../experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic) · [CRG 消融矩阵](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

## Inkling 秩 8 消融

每列复用主表中的 Final Fisher（第 3 轮）和 Multi-depth Fisher（第 2、3 轮）。额外两组为无 Fisher 和 Fisher(2)。任务监督和生成均在第 3 轮。 [设计、训练预算与复现入口](../experiments/inkling-fisher-ablation-seed11/README.md) · [标定读出分配](../paper.md#inkling-秩-8-的机制消融)

<!-- inkling-links start -->

| 秩 8 的标定读出 | TRACE 最终 OP | TRACE BWT | CRG 最终 pass@1 | CRG BWT |
| --- | ---: | ---: | ---: | ---: |
| Multi-depth Fisher（2,3） | [65.58](../experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) | +0.16 | [47.850](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) | -0.361 |
| 无 Fisher | [37.50](../experiments/inkling-fisher-ablation-seed11/report/trace/without-fisher.md) | -32.73 | [32.475](../experiments/inkling-fisher-ablation-seed11/report/crg/without-fisher.md) | -13.639 |
| Final Fisher（3） | [65.88](../experiments/inkling-fisher-ablation-seed11/report/trace/final-fisher.md) | -0.30 | [47.800](../experiments/inkling-fisher-ablation-seed11/report/crg/final-fisher.md) | -0.056 |
| Fisher(2) | [65.15](../experiments/inkling-fisher-ablation-seed11/report/trace/fisher2.md) | -1.21 | [46.925](../experiments/inkling-fisher-ablation-seed11/report/crg/fisher2.md) | -0.444 |

<!-- inkling-links end -->

点击最终分数查看逐阶段矩阵。BWT 单位为百分点。Inkling 另存的六条训练日志含两条 Final Fisher 和四条额外对照，合计 54 个训练阶段、492 个评测单元和 307,056 条预测。 [五项指标与分差分解](../experiments/inkling-fisher-ablation-seed11/report/overview.md) · [TRACE 空白敏感性](../experiments/inkling-fisher-ablation-seed11/report/overview.md#trace-对答案格式的敏感性) · [六条训练与评测日志](../experiments/inkling-fisher-ablation-seed11/README.md#swanlab)

## 循环梯度与细化保留消融

[六组结果与三个核心对比](../experiments/fisher-paths-seed11/report/overview.md) · [标定预算和核验协议](../experiments/fisher-paths-seed11/README.md) · [SwanLab 实验索引](guides/swanlab.md#循环梯度与预测保留消融)

每列三条独立轨迹分别对应 Final Local、Multi-depth Local、Prediction-only。另复用无 Fisher 和两种秩 8 Fisher 基线作为参照。点击分数查看该轨迹的阶段 × 任务完整矩阵、分阶段标定统计和三张漂移矩阵。点击列标题查看六组的分差分解、逐题与提示聚类区间、首任务 Fisher 尺度与方向。TRACE 的分数为 OP，CRG 为 pass@1，均按百分制显示。

<!-- fisher-paths start -->
| 配置 | [Ouro TRACE](../experiments/fisher-paths-seed11/report/ouro-trace/overview.md) | [Ouro CRG](../experiments/fisher-paths-seed11/report/ouro-crg/overview.md) | [Inkling TRACE](../experiments/fisher-paths-seed11/report/inkling-trace/overview.md) | [Inkling CRG](../experiments/fisher-paths-seed11/report/inkling-crg/overview.md) |
| --- | ---: | ---: | ---: | ---: |
| Final Local | [57.15](../experiments/fisher-paths-seed11/report/ouro-trace/final-local.md) | [42.750](../experiments/fisher-paths-seed11/report/ouro-crg/final-local.md) | [65.99](../experiments/fisher-paths-seed11/report/inkling-trace/final-local.md) | [46.350](../experiments/fisher-paths-seed11/report/inkling-crg/final-local.md) |
| Multi-depth Local | [56.76](../experiments/fisher-paths-seed11/report/ouro-trace/multi-local.md) | [47.875](../experiments/fisher-paths-seed11/report/ouro-crg/multi-local.md) | [65.59](../experiments/fisher-paths-seed11/report/inkling-trace/multi-local.md) | [47.150](../experiments/fisher-paths-seed11/report/inkling-crg/multi-local.md) |
| Prediction-only | [57.59](../experiments/fisher-paths-seed11/report/ouro-trace/prediction-only.md) | [47.075](../experiments/fisher-paths-seed11/report/ouro-crg/prediction-only.md) | [65.86](../experiments/fisher-paths-seed11/report/inkling-trace/prediction-only.md) | [46.900](../experiments/fisher-paths-seed11/report/inkling-crg/prediction-only.md) |
<!-- fisher-paths end -->

## 预测与细化漂移

[论文 §4.9](../paper.md#49-旧任务上的预测漂移与细化漂移) · [Ouro 与 Inkling 首批记录](../experiments/refinement-drift-seed11/report/overview.md) · [Inkling 的 Final Fisher 和额外对照](../experiments/inkling-fisher-ablation-seed11/report/overview.md#旧任务的漂移) · [同题配对差](../experiments/refinement-drift-seed11/report/baselines.md) · [逐项剔除与对错变化](../experiments/refinement-drift-seed11/report/sensitivity.md) · [复现命令](../experiments/refinement-drift-seed11/README.md#从归档复现)

### 细化漂移主结果

[论文表 3](../paper.md#表-3-旧任务的细化漂移) 报告 $R$（refinement drift，单位 $10^{-3}$ nat）。从每种方法刚学完各旧任务的检查点到最终检查点，固定相同的参考答案前缀，测量同一候选 token 在各深度间相对支持度的变化。先平均答案内的位置，再平均每项任务的样本，最后平均 TRACE 的 7 个或 CRG 的 9 个旧任务。越小表示变化越小。 [逐单元数据（nat）](../experiments/refinement-drift-seed11/report/cells.csv) · [原始精度汇总](../experiments/refinement-drift-seed11/report/summary.json)

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 195.22 | 111.58 | 177.62 | 157.69 |
| O-LoRA | 144.44 | 134.62 | 61.52 | 51.24 |
| SD-LoRA | 210.76 | 144.53 | 317.85 | 128.98 |
| InfLoRA | 5.53 | 1.42 | 4.07 | 2.74 |
| HiDe-Prompt | 37.56 | 337.40 | 158.83 | 181.09 |
| CODA-Prompt | 351.98 | 243.70 | 158.47 | 215.39 |
| Final Fisher 秩 8 | 14.21 | 5.24 | 6.44 | 4.26 |
| Multi-depth Fisher 秩 8 | 23.94 | 3.56 | 7.07 | 3.05 |
| Multi-depth Fisher 秩 32 | 19.50 | 5.30 | 7.46 | 3.54 |

### 各阶段的漂移

每个矩阵记录同一方法从学完旧任务到各后续检查点的细化漂移。表中单位为 $10^{-3}$ nat。下表链接到四套完整矩阵及对应的预测漂移、逐深度 KL、配对区间、分数变化和提示路由统计。

| 底座 | TRACE 官方顺序 1 | CRG Algorithmic | 诊断读出 |
| --- | --- | --- | --- |
| Ouro | [主实验与读出消融](../experiments/refinement-drift-seed11/report/ouro-trace.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/ouro-trace/overview.md) | [主实验与读出消融](../experiments/refinement-drift-seed11/report/ouro-crg.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/ouro-crg/overview.md) | 2、3、4 |
| Inkling | [六种非 Fisher 基线与两档多读出](../experiments/refinement-drift-seed11/report/inkling-trace.md) · [Final Fisher 与读出对照](../experiments/inkling-fisher-ablation-seed11/report/drift-trace.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/inkling-trace/overview.md) | [六种非 Fisher 基线与两档多读出](../experiments/refinement-drift-seed11/report/inkling-crg.md) · [Final Fisher 与读出对照](../experiments/inkling-fisher-ablation-seed11/report/drift-crg.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/inkling-crg/overview.md) | 2、3 |

按训练轨迹去重后，四个底座与基准组合各有 14 条轨迹。共 2,044 个旧任务与后续阶段配对，包含 1,481,844 条逐题配对和 21,958,944 个参考答案位置，另有 1,308,370 个 EOS 位置单独计量。同一题跨方法和阶段重复计数。 [首批 38 条](../experiments/refinement-drift-seed11/report/summary.json) · [Inkling 另存的 6 条（含 Final Fisher）](../experiments/inkling-fisher-ablation-seed11/report/summary.json) · [两底座的循环梯度与预测保留消融 12 条](../experiments/fisher-paths-seed11/report/summary.json)

按分析问题可直接查看下列图。

- [完整与局部梯度、联合与边缘分布的分差和漂移差](../experiments/fisher-paths-seed11/report/paths.svg) · [各旧任务的贡献与逐项剔除结果](../experiments/fisher-paths-seed11/report/tasks.svg)。
- [三种漂移的绝对量](../experiments/refinement-drift-seed11/report/readouts.svg)与[漂移、即时分数和遗忘的关系](../experiments/refinement-drift-seed11/report/forgetting.svg)。
- Multi-depth Fisher [秩 8](../experiments/refinement-drift-seed11/report/baselines-r8.svg) 和[秩 32](../experiments/refinement-drift-seed11/report/baselines-r32.svg) 相对六个基线的逐任务细化漂移差。
- Inkling [标定深度的逐任务比较](../experiments/inkling-fisher-ablation-seed11/report/tasks.svg)与[相同首任务锚点的阶段轨迹](../experiments/inkling-fisher-ablation-seed11/report/first-task.svg)。
- Ouro [标定深度的逐任务比较](../experiments/refinement-drift-seed11/report/tasks.svg)与[相同首任务锚点的阶段轨迹](../experiments/refinement-drift-seed11/report/first-task.svg)。

## 计分与核验

[results.csv](results.csv) 的 72 条历史记录中，按训练轨迹去重后的顺序训练共 68 张矩阵。§4.15 的 20 条新增轨迹[单独列出](../experiments/shared_loop/report/overview.md)。两种秩 8 Fisher 基线在读出和梯度路径对照中重复展示，每条轨迹只计一次。下表排除冻结底座的阶段 0、离线混合训练和独立生成复测。

| 范围 | 每套配置 | 阶段矩阵 | 训练阶段 | 阶段 × 测试任务 | 生成记录 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 八种顺序基线与秩 32 容量对照 | 9 | 36 | 324 | 2,952 | 1,842,336 |
| 跨轮工作记忆及两项联合训练 | 3 | 12 | 108 | 984 | 614,112 |
| 无 Fisher 和额外读出对照 | 2 | 8 | 72 | 656 | 409,408 |
| 梯度路径与保留目标对照 | 3 | 12 | 108 | 984 | 614,112 |
| 合计 | 17 | 68 | 612 | 5,576 | 3,479,968 |

四条离线混合训练轨迹另计，共 36 个训练检查点、328 个检查点与任务组合、204,704 条生成记录。Ouro 单独复测了原始 LoRA 与 InfLoRA 的 36 个检查点，额外生成 204,704 条预测，未增加训练轨迹。

| 在仓库根目录执行的 CPU 命令 | 核验范围 |
| --- | --- |
| `python -m experiments.working_memory.archive` | [跨轮工作记忆的 12 张矩阵](../experiments/working_memory/report/overview.md) · [Ouro 四张复测矩阵](../experiments/working_memory/report/ouro-eager/README.md) · [8 组同模式分差](../experiments/working_memory/report/matched.csv) |
| `python -m experiments.result_index --check` | [72 条去重记录及已测量的末阶段漂移](results.csv) · [生成与核验代码](../experiments/result_index.py) |
| `python -m experiments.trace-crg-shared-fisher-seed11.publication --check` | [Ouro 两套任务流的原始归档页](../experiments/trace-crg-shared-fisher-seed11/README.md) |
| `python -m experiments.trace-native-ce-seed11.comparison --check-published` | [基线、容量对照与两底座的读出对照](../experiments/trace-native-ce-seed11/report/comparison.md) |
| `python -m experiments.inkling-fisher-ablation-seed11.results verify` | [Inkling 另存的六条轨迹](../experiments/inkling-fisher-ablation-seed11/report/overview.md) |
| `python -m experiments.fisher-paths-seed11.report --manuscript --check` | [循环梯度与预测保留消融](../experiments/fisher-paths-seed11/report/overview.md)及[两轮复测](../experiments/fisher-paths-seed11/report/terminal.md) |

- [两种底座的循环梯度与预测保留消融](../experiments/fisher-paths-seed11/report/terminal.md)列出全部 24 个末阶段检查点在主评、正序复测和逆序复测中的分数、同轮方法分差及逐题变化。
- [Inkling 首阶段参数与生成](../experiments/inkling-fisher-ablation-seed11/report/overview.md#首阶段生成复核)及[末阶段固定权重复测](../experiments/inkling-fisher-ablation-seed11/report/overview.md#末阶段固定权重复测)，包含正式分数、两次复测值和逐题差异。
- [Ouro 首阶段参数与生成记录](../paper.md#5-实验范围与重复计量) 汇总两套任务流四组秩 8 配置的首阶段分数、因子和投影摘要、独立解码的文本差异数。 [逐任务数据](../experiments/trace-native-ce-seed11/report/first-stage.json)
- [逐阶段 BWT 分解](../experiments/trace-native-ce-seed11/report/stage-transfer.md) 将旧任务分数变化定位到每次训练。 [TRACE 图](../experiments/trace-native-ce-seed11/report/trace-stage-transfer.svg) · [CRG 图](../experiments/trace-native-ce-seed11/report/crg-stage-transfer.svg)
- [TRACE 输出空白敏感性](../experiments/trace-native-ce-seed11/report/trace-whitespace.md) 比较严格计分与去除首尾空白后的最终分数、即时分数、净习得、BWT 和 FWT，并列出 C-STANCE 和 FOMC 各阶段的合法选项输出率。
- [CRG 逐题比较](../experiments/trace-native-ce-seed11/report/crg-pairs.md) 统计各方法与 InfLoRA 在最后阶段分别单独答对的题数，并将旧任务的 BWT 拆成对转错与错转对。
- [SD-LoRA 训练核验](studies/spectral-looplora/sd-lora-audit.md#两个底座的历史增量) 记录两个底座全部 36 个检查点的共享幅度、历史方向与末阶段前后的增量范数。
- [Ouro CRG 原归档与实验预算](../experiments/trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [Ouro CRG 与旧版 TRACE 的原始归档](../experiments/trace-crg-shared-fisher-seed11/report/summary.json)
- [两套 TRACE 真权重预检](../experiments/trace-native-ce-seed11/README.md#真权重预检) · [Inkling CRG 真权重预检](../experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json)
- [训练与 vLLM 评测耗时](../experiments/trace-native-ce-seed11/report/efficiency.md) 汇总运行时间、GPU 利用率与逐条一致性对照。

## 方法、复现与日志

| 内容 | 入口 |
| --- | --- |
| 两种 Fisher 基线 | [标定读出、完整反传与历史正则](studies/shared-fisher-lora/method.md) · [论文 §3](../paper.md#3-两种-fisher-基线) |
| 六种非 Fisher 顺序基线 | [论文说明](../paper.md#42-对比基线) · [末轮监督与评测](../experiments/trace-native-ce-seed11/README.md) · [提示方法移植](../experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro) |
| 数据与计分 | [主实验设置](../paper.md#41-实验设置) · [TRACE 数据](studies/spectral-looplora/protocol.md) · [CRG 划分](../experiments/crg-algorithmic-seed11/README.md) |
| 原始日志与复现 | [两套 TRACE 与 Inkling CRG](../experiments/trace-native-ce-seed11/README.md) · [Ouro CRG 复现](../experiments/trace-crg-shared-fisher-seed11/README.md#复现) · [历史审查与旧配方](archive.md) |
| 评测后端与实验追踪 | [Ouro vLLM](guides/ouro-vllm.md) · [顺序训练与混合训练的 SwanLab 记录](guides/swanlab.md) |

## 实验名称与归档标识

当前 Ours、Ours + LoRA、Ours + InfLoRA 对应工作记忆目录下的 `wm`、`wm-lora`、`wm-inflora`。下表仅映射原生末轮监督、各轮共享普通 LoRA 的 Fisher 实验。保留已有的文件名、运行目录、SwanLab ID 和原始检查点摘要。早期谱分段研究中的同名键按其归档解释。

| 主表名称 | 归档键 | Ouro 标定轮次 | Inkling 标定轮次 |
| --- | --- | --- | --- |
| Final Fisher，秩 8 | `final-fisher` | 4 | 3 |
| Multi-depth Fisher，秩 8 | `ours-rank8` | 2、3、4 | 2、3 |
| Multi-depth Fisher，秩 32 | `ours-rank32` | 2、3、4 | 2、3 |

Final Fisher 的四张矩阵分别来自 [Ouro TRACE](../experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md)、[Ouro CRG](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#final-fisher)、[Inkling TRACE](../experiments/inkling-fisher-ablation-seed11/report/trace/final-fisher.md) 和 [Inkling CRG](../experiments/inkling-fisher-ablation-seed11/report/crg/final-fisher.md)。[汇总程序](../experiments/trace-native-ce-seed11/comparison.py)按配置、任务顺序、数据划分和记录摘要合并不同目录的实验。

## 补充实验与历史记录

[历史研究线、配方和结果](archive.md)

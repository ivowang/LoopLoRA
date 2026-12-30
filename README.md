# LoopLoRA

[论文草稿](paper.md) · [写作与结果索引](docs/README.md) · [表 1 及对照的 72 条记录](docs/results.csv) · [两种 Fisher 基线及推导](docs/studies/shared-fisher-lora/method.md)

本仓库研究循环语言模型的持续学习。写作以 main 分支为准。当前考察监督暴露量和任务数变化时，批内混合与串行训练的即时学习和旧任务保留。历史方法、基线、容量和机制对照以及离线混合训练分别归档。[原始运行标识](docs/README.md#实验名称与归档标识)可用于查找检查点和日志。

**Scaling Continual Learning on LoopLMs · 实证研究**　[研究范围与数据入口](docs/studies/motivation-handoff/README.md) · [原实验曲线](docs/studies/motivation-handoff/archive/README.md) · [九档训练量](docs/studies/motivation-handoff/archive/exposure.csv) · [逐任务](docs/studies/motivation-handoff/archive/tasks.csv) · [五档任务数对照](docs/studies/motivation-handoff/archive/task-count.csv) · [换机复现结果](docs/studies/motivation-handoff/replication/README.md) · [复现命令](experiments/motivation_handoff/README.md)

**FFN 跨轮轨迹 · Ouro 256k 的 16 次独立切换**　[两基准结果](experiments/ffn_trajectory/report/README.md) · [CRG 逐任务](experiments/ffn_trajectory/report/crg.md) · [TRACE 逐任务](experiments/ffn_trajectory/report/trace.md) · [旧任务热图](experiments/ffn_trajectory/report/old-answers.png) · [实验与复算](experiments/ffn_trajectory/README.md) · [方法](docs/studies/ffn-trajectory/method.md)

**逐轮复用历史子空间 · Ouro × CRG 和 TRACE 各 256k**　[论文 §4.21](paper.md#421-逐轮复用历史子空间) · [方法](docs/studies/depth-reuse/method.md) · [完整实验协议](experiments/depth_reuse/README.md) · [已核验成绩与完整矩阵](experiments/depth_reuse/report/README.md) · [两基准分差图](experiments/depth_reuse/report/comparison.png) · [Forecast](experiments/depth_reuse/report/forecast/README.md) · [小步长复核](experiments/depth_reuse/report/forecast/locality/README.md)

**相邻阶段的逐轮 Q/V 混合 · Ouro × CRG 256k**　[论文 §4.20](paper.md#420-相邻阶段的逐轮-qv-混合) · [19 组总表与完整阶段矩阵](experiments/depth_mix/report/README.md) · [终点逐任务与历史失答](experiments/depth_mix/report/terminal.md) · [七张图和复现入口](experiments/depth_mix/README.md)

**旧状态续算与失答 · Ouro × CRG 256k**　[论文 §4.19](paper.md#419-旧状态续算与首次失答) · [主要发现](experiments/loop_continuation/report/README.md) · [八张图](experiments/loop_continuation/report/figures/README.md) · [开发集逐任务矩阵](experiments/loop_continuation/report/tasks-dev.md) · [训练池逐任务矩阵](experiments/loop_continuation/report/tasks-train.md) · [实验与复算](experiments/loop_continuation/README.md)

**Ouro × CRG 256k 优化器实验**　[论文 §2.5](paper.md#25-固定步长与一阶下降量的跨轮优化器) · [实验 §4.18](paper.md#418-ouro-在-crg-上的跨轮优化器) · [顺序 LoRA 与 InfLoRA 配对结果](experiments/loop_adam/report/README.md) · [各组相对 Adam](experiments/loop_adam/report/adam.md) · [阶段矩阵](experiments/loop_adam/report/matrices.md) · [阶段曲线](experiments/loop_adam/report/figures/stages.png) · [分差来源](experiments/loop_adam/report/path.md) · [实验图](experiments/loop_adam/report/figures/README.md) · [从 Git 复算](experiments/loop_adam/README.md#从-git-记录复算) · [推导](docs/superpowers/specs/2026-12-27-loop-optimizer-design.md)

**优化器几何观察**　[固定 Adam 步长后，四轮梯度还能怎样调整](experiments/lgr/report/geometry.md) · [论文 §4.17](paper.md#固定-adam-步长的跨轮更新几何) · [图与八项对照](experiments/lgr/report/figures/geometry.pdf) · [1,600 步数据](experiments/lgr/report/geometry-steps.csv)

**Ouro × CRG 256k 跨轮梯度重组**　[论文 §2.4](paper.md#24-跨轮梯度重组) · [实验 §4.17](paper.md#417-ouro-在-crg-上的跨轮梯度重组) · [方法和复现](experiments/lgr/README.md) · [已核验结果](experiments/lgr/report/README.md) · [逐任务矩阵](experiments/lgr/report/matrices.md) · [实验图](experiments/lgr/report/figures/README.md) · [旧题风险与生成失答](experiments/lgr/report/protection.md) · [缓存内外对照](experiments/lgr/report/coverage.md)

**历史冲突下的分轮校正**　[论文 §2.3](paper.md#23-历史冲突下的分轮校正) · [局部推导与验证问题](docs/studies/long-training-retention/research-plan.md) · [训练、生成与离线核验](experiments/loop_correction/README.md) · [完整逐任务表和校正诊断](experiments/loop_correction/report/README.md) · [交互图](experiments/loop_correction/report/trajectories.html)

**共享跨轮 Q/V 适配（Lag）**　[论文 §4.15](paper.md#415-同一-token-的跨轮-qv-适配) · [五种新配置与五种参照的 40 张矩阵](experiments/shared_loop/report/overview.md) · [逐任务交互对比](experiments/shared_loop/report/trajectories.html) · [配对区间](experiments/shared_loop/report/paired.md) · [TRACE 格式敏感性](experiments/shared_loop/report/whitespace.md)

[方法与实验](docs/studies/cross-loop-operators/README.md) · [训练与推理复现](experiments/shared_loop/README.md) · [旧任务保留图](experiments/shared_loop/report/old-task-retention.pdf) · [配对分差图](experiments/shared_loop/report/paired-effects.pdf) · [SD-LoRA 逐次切换图](experiments/shared_loop/report/sd-switches.pdf) · [vLLM 计时与调度](docs/studies/cross-loop-operators/throughput.md)

**跨轮工作记忆（表 1 的 Ours）**　[方法定义](docs/studies/working-memory/method.md) · [三组实验设置](docs/studies/working-memory/README.md) · [12 张完整矩阵与逐任务对照](experiments/working_memory/report/overview.md) · [复现代码与预检](experiments/working_memory/README.md)

**长程训练的即时表现与净遗忘**　[论文 §4.13](paper.md#413-训练暴露量与旧任务保留) · [预算、阶段表与 11 张图](experiments/long_training_retention/report/overview.md) · [同题失答与留出选峰](docs/studies/long-training-retention/README.md) · [原机终点曲线](experiments/long_training_retention/report/archived.csv) · [离线复算与补评](experiments/long_training_retention/README.md)

**跨轮预测机制验证**　[32 次相邻切换](experiments/cross-loop-prediction-seed11/report/overview.md) · [18 页主图](experiments/cross-loop-prediction-seed11/report/figures/mechanism.pdf) · [Inkling 近零干预与专家选择](experiments/cross-loop-prediction-seed11/report/resolution/overview.md) · [6 页补充图](experiments/cross-loop-prediction-seed11/report/resolution/supplement.pdf) · [方法与实验协议](docs/studies/cross-loop-prediction/README.md)。此项在冻结检查点上进行，独立于 72 条训练记录。

## 表 1 与既有对照

在 Ouro-1.4B 和 Inkling 2 Mini Base 上分别评测 TRACE 和 CRG Algorithmic。八种持续学习基线包括 LoRA、O-LoRA、SD-LoRA、InfLoRA、HiDe-Prompt、CODA-Prompt、Final Fisher 与 Multi-depth Fisher。两种 Fisher 基线均采用每任务秩 8，后者另列秩 32 的容量对照。每套实验单列离线混合 LoRA。所有配置仅在原生末轮计算任务交叉熵，Ouro 为第 4 轮，Inkling 为第 3 轮。顺序训练每学完一项任务用 vLLM 评测全部测试任务，混合训练在相同累计步数评测。训练种子为 11，持续学习实验在各基准上固定一个任务顺序。

| 内容 | 入口 |
| --- | --- |
| 跨轮工作记忆 | [论文 §4.14](paper.md#414-跨轮工作记忆与适配器联合训练) · [分差与区间图](experiments/working_memory/report/joint-effects.pdf) · [任务轨迹交互对比](experiments/working_memory/report/trajectories.html) · [旧任务与末任务](experiments/working_memory/report/old-tasks.md) · [格式敏感性](experiments/working_memory/report/format.md) |
| 主结果与标定读出消融 | [论文表 1 和表 2](paper.md#实验结果汇总) · [48 张主结果矩阵](docs/README.md#主结果与阶段矩阵) · [Ouro 标定读出对照](docs/README.md#ouro-秩-8-消融) · [Inkling 标定读出对照](docs/README.md#inkling-秩-8-消融) |
| 循环梯度与预测保留 | [论文 §4.10](paper.md#410-循环梯度与预测保留的消融) · [12 张新增消融矩阵](docs/README.md#循环梯度与细化保留消融) · [配对比较](experiments/fisher-paths-seed11/report/overview.md) · [两轮独立复测](experiments/fisher-paths-seed11/report/terminal.md) |
| 冻结检查点干预 | [论文 §4.11](paper.md#411-冻结检查点上的输入方向与循环干预) · [旧题变化与新题增益](experiments/loop-interventions-seed11/report/overview.md) · [六种位移的比较](experiments/loop-interventions-seed11/report/transfer-scores.md) · [跨轮效应](experiments/loop-interventions-seed11/report/cross-calls.md) · [图集 PDF](experiments/loop-interventions-seed11/report/figures/interventions.pdf) · [协议与复算](experiments/loop-interventions-seed11/README.md) |
| 离线混合 LoRA | [4 张混合训练矩阵](docs/README.md#离线混合训练) · [同等步数对比图](experiments/mixed-lora-seed11/report/performance-by-step.svg) · [逐任务分差](experiments/mixed-lora-seed11/report/comparison.md) · [配方和日志](experiments/mixed-lora-seed11/README.md) |
| 基线指标与资源 | [最终分数、即时分数、净习得、BWT、FWT、参数量与状态大小](experiments/trace-native-ce-seed11/report/comparison.md) · [精确数据](experiments/trace-native-ce-seed11/report/comparison.json) |
| 核验 | [计分与检查点](docs/README.md#计分与核验) · [训练与评测日志](docs/guides/swanlab.md) |
| 预测与细化漂移 | [联合分布与 Fisher 分解](paper.md#32-共享权重的多读出-fisher) · [细化漂移主表](paper.md#表-3-旧任务的细化漂移) · [56 条轨迹的矩阵](docs/README.md#各阶段的漂移) · [六个基线的逐项比较](experiments/refinement-drift-seed11/report/baselines.md) |

只需 Python 即可从仓库根目录运行 `python -m experiments.working_memory.archive` 复算工作记忆及两个同模式适配器对照的结果。

在安装项目依赖的 CPU 环境中运行 `python -m experiments.trace-native-ce-seed11.comparison --check-published` 复核 36 张基线与容量对照矩阵和 8 张额外读出对照矩阵，运行 `python -m experiments.inkling-fisher-ablation-seed11.report --manuscript --check` 复核 Inkling 标定读出消融，运行 `python -m experiments.fisher-paths-seed11.report --manuscript --check` 复核两底座的循环梯度、预测保留与末阶段复测，运行 `python -m experiments.mixed-lora-seed11.report` 复核四张离线混合训练矩阵和预算。逐条生成文本和检查点保留在实验数据盘。

## 复现与归档

- [两种底座的末轮监督与复算](experiments/trace-native-ce-seed11/README.md) · [Ouro CRG 的训练入口](experiments/trace-crg-shared-fisher-seed11/README.md)
- [Inkling 2 Mini Base 的三轮配方、预检与运行记录](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg)
- [Inkling 秩 8 的 Fisher 对照、漂移测量与生成复测](experiments/inkling-fisher-ablation-seed11/README.md)
- [两底座上的循环梯度与预测保留消融](experiments/fisher-paths-seed11/README.md) · [标定实现](experiments/fisher-paths-seed11/estimators.py)
- [六种非 Fisher 顺序基线的配方与核验](experiments/trace-crg-seven-methods-seed11/README.md)
- [Ouro 的 vLLM 后端](docs/guides/ouro-vllm.md) · [SwanLab 日志指南](docs/guides/swanlab.md)
- [早期谱分段及补充实验](docs/README.md#补充实验与历史记录)

训练和推理在 [looplora/](looplora/)，核验在 [tests/](tests/)，配方、结果与日志在 [experiments/](experiments/)。

# Scaling Continual Learning on Looped Transformers

在 `empirical_study` 分支维护[论文与结果](../paper.md)。原实验使用开发集、seed 101 和原生循环深度。下表中的原机数据与换机复现结果分别统计。

| 要查的内容 | 入口 |
| --- | --- |
| 实证研究的问题、图和评测口径 | [按问题查证据](empirical_study/README.md) |
| 研究范围、任务顺序与训练配方 | [原实验索引](motivation/README.md) · [协议](motivation/protocol.md) · [训练代码](../experiments/inflora_scaling/) |
| 训练量变化与每项任务的表现 | [九档曲线](motivation/exposure/README.md) · [即时与最终分](motivation/README.md#按训练量查逐任务分数) · [指标表](motivation/tables/README.md) |
| 串行减混合的均分差与逐任务差异 | [45 组终点分解](empirical_study/serial-vs-mixed.md) |
| 训练量增加后，哪些题从对变错 | [同题比较、逐项剔除和中途恢复](empirical_study/exposure-dynamics/README.md) · [三图八表复算](../experiments/exposure_dynamics/README.md) |
| 不同训练顺序与更新频率 | [第二阶段设计](empirical_study/order-scale/protocol.md) · [训练信号](empirical_study/order-scale/training-signals.md) · [实验复现](empirical_study/order-scale/runbook.md) |
| 选择题的内容、槽位与字母效应 | [由实际改选得到的下界](empirical_study/loop-readout/label-bound.md) · [逐轮读出与交叉替换](empirical_study/loop-readout/protocol.md) |
| 同一更新在哪一轮改变旧题表现 | [给定前缀的分数](empirical_study/recurrent-switch/protocol.md) · [自由生成](empirical_study/recurrent-switch/generation-protocol.md) |
| SFT 与 RLVR 文献、训练数据和能力评测 | [外部证据与 Dolci 统计核查](empirical_study/post-training-evidence.md) |
| Ouro 三领域持续后训练 | [实验协议](empirical_study/ouro-pilot.md) · [结果总览](empirical_study/ouro-pilot/results.md) · [训练阶段矩阵](empirical_study/ouro-pilot/stages.md) · [外部评测](empirical_study/ouro-pilot/external.md) · [逐项观察](empirical_study/ouro-pilot/observations.md) · [数据表](empirical_study/ouro-pilot/tables/README.md) |
| 后训练的测量与复现 | [公开图表复算与代码](../experiments/posttraining/README.md) · [解码设置](empirical_study/ouro-pilot/fixed-decode.md) · [指令组合](empirical_study/ouro-pilot/rules.md) · [ARC 选项](empirical_study/ouro-pilot/arc-check.md) · [MMLU-Pro 选项](empirical_study/ouro-pilot/mmlu-check.md) |
| 每增加一项任务，旧任务的表现怎样变化 | [逐阶段矩阵](motivation/task-count/README.md) · [前缀比较](motivation/notes/task-count.md) |
| 历史数据与换机复现 | [归档 CSV](studies/motivation-handoff/archive/README.md) · [复评和重训](studies/motivation-handoff/replication/README.md) · [本机命令](../experiments/motivation_handoff/README.md) · [源机交接](motivation/handoff/README.md) |
| 接手后的实验文件 | [本机保留的权重、恢复点和清理范围](empirical_study/local-artifacts.md) |
| 其他历史实验 | [全参微调深度对照](motivation/archive/depth/extension/README.md) · [其他配方](motivation/archive/README.md) |

<details>
<summary>历史资料 · LoopLoRA 方法实验、指标与复现</summary>

[历史论文内容](../paper.md#实验结果汇总) · [共享 LoRA 与多深度 Fisher](studies/shared-fisher-lora/method.md) · [指标定义](../paper.md#43-指标与矩阵)

## 论文与数据索引

| 内容 | 直接查看 |
| --- | --- |
| 主结果与消融 | [跨底座主表](../paper.md#表-1-两个底座上的最终表现) · [同结构消融表](../paper.md#表-2-ouro-秩-8-的-fisher-标定读出) |
| 离线对照 | [LoRA 混合训练结果](#离线混合训练) · [训练预算和运行入口](../experiments/mixed-lora-seed11/README.md) · [四组在线记录](../experiments/mixed-lora-seed11/README.md#swanlab) |
| 五项指标与训练资源 | [四套实验汇总](../experiments/trace-native-ce-seed11/report/comparison.md) · [参数量](../experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters) · [末阶段状态大小](../experiments/trace-native-ce-seed11/report/comparison.md#final-adapter-state-in-mib) · [精确指标与校验摘要](../experiments/trace-native-ce-seed11/report/comparison.json) |
| 方法定义 | [共享权重梯度与读出混合](../paper.md#32-共享权重的多读出-fisher) · [第三个任务的正则项](../paper.md#33-历史正则与合并) |
| 即时分数与后续变化 | [同秩分差分解](../paper.md#47-同秩的-looplora-与-inflora) · [逐阶段变化图](../experiments/trace-native-ce-seed11/report/stage-transfer.md) |
| **[动机实验总入口](motivation/README.md)** | [增加数据量](motivation/exposure/README.md) · [增加任务数](motivation/task-count/README.md) · [按方法和训练量查分](motivation/README.md#按训练量查逐任务分数) · [历史实验](motivation/archive/README.md) |
| 计分与核验 | [TRACE 空白敏感性](../experiments/trace-native-ce-seed11/report/trace-whitespace.md) · [CRG 逐题比较](../experiments/trace-native-ce-seed11/report/crg-pairs.md) · [实验范围与重复计量](../paper.md#5-实验范围与重复计量) |

## 主结果与阶段矩阵

已核验 32 / 32 张主结果矩阵。**点击分数可查看完整的训练阶段 × 测试任务矩阵。** TRACE 报告严格计分的最终 OP，CRG 报告最终宏平均 pass@1，均为百分制。两套任务流都只在原生最后一轮监督，Ouro 为第 4 轮，Inkling 为第 3 轮。

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | [42.09](../experiments/trace-native-ce-seed11/report/ouro-trace/lora.md) | [26.775](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#lora) | [22.89](../experiments/trace-native-ce-seed11/report/inkling-trace/lora.md) | [30.625](../experiments/trace-native-ce-seed11/report/inkling-crg/lora.md) |
| O-LoRA | [52.23](../experiments/trace-native-ce-seed11/report/ouro-trace/o-lora.md) | [24.300](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#o-lora) | [60.42](../experiments/trace-native-ce-seed11/report/inkling-trace/o-lora.md) | [35.850](../experiments/trace-native-ce-seed11/report/inkling-crg/o-lora.md) |
| SD-LoRA | [20.82](../experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md) | [23.550](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#sd-lora) | [20.67](../experiments/trace-native-ce-seed11/report/inkling-trace/sd-lora.md) | [27.250](../experiments/trace-native-ce-seed11/report/inkling-crg/sd-lora.md) |
| InfLoRA | [56.03](../experiments/trace-native-ce-seed11/report/ouro-trace/inflora.md) | [43.600](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#inflora) | [64.24](../experiments/trace-native-ce-seed11/report/inkling-trace/inflora.md) | [47.925](../experiments/trace-native-ce-seed11/report/inkling-crg/inflora.md) |
| HiDe-Prompt | [49.99](../experiments/trace-native-ce-seed11/report/ouro-trace/hide-prompt.md) | [25.950](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#hide-prompt) | [52.63](../experiments/trace-native-ce-seed11/report/inkling-trace/hide-prompt.md) | [33.800](../experiments/trace-native-ce-seed11/report/inkling-crg/hide-prompt.md) |
| CODA-Prompt | [29.73](../experiments/trace-native-ce-seed11/report/ouro-trace/coda-prompt.md) | [10.175](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#coda-prompt) | [29.19](../experiments/trace-native-ce-seed11/report/inkling-trace/coda-prompt.md) | [9.075](../experiments/trace-native-ce-seed11/report/inkling-crg/coda-prompt.md) |
| Ours，秩 8 | [56.73](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) | [48.300](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-8) | [65.58](../experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) | [47.850](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) |
| Ours，秩 32 | [57.91](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank32.md) | [50.000](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-32) | [66.50](../experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank32.md) | [48.575](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank32.md) |

每张 TRACE 矩阵包含 8 个阶段和 8 项测试，每个阶段使用 7,794 个输入。CRG 矩阵包含 10 个阶段和 10 项测试，每阶段共 4,000 道题。顺序和样本在底座间固定，种子为 11。 [实验设置](../paper.md#41-实验设置) · [统一监督的复现入口](../experiments/trace-native-ce-seed11/README.md) · [按方法打开 SwanLab](guides/swanlab.md#主实验)

## 离线混合训练

混合训练从第一步起就能访问基准内全部任务，使用一组秩 8 的 LoRA 因子。点击分数查看累计优化步数 × 测试任务矩阵。最终分数取自主评测流程在固定末步的首次全量生成，TRACE 为 2,220 步，CRG 为 3,000 步。四张离线矩阵独立于上方 32 张持续学习矩阵。

[按优化步数对齐的曲线](../experiments/mixed-lora-seed11/report/performance-by-step.svg) · [混合与顺序 LoRA、两档 Ours 的逐任务分差](../experiments/mixed-lora-seed11/report/comparison.md) · [各任务监督量和损失权重](../experiments/mixed-lora-seed11/report/supervision.md) · [分批和核验](../experiments/mixed-lora-seed11/README.md) · [逐步日志](../experiments/mixed-lora-seed11/logs/) · [重复生成](../experiments/mixed-lora-seed11/README.md#最后一步的重复生成)

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA + mixed training（离线） | [57.12](../experiments/mixed-lora-seed11/report/ouro-trace.md) | [46.725](../experiments/mixed-lora-seed11/report/ouro-crg.md) | [64.07](../experiments/mixed-lora-seed11/report/inkling-trace.md) | [47.000](../experiments/mixed-lora-seed11/report/inkling-crg.md) |

## Ouro 秩 8 消融

每列的首行复用主实验秩 8，其余三行是独立训练的消融。无 Fisher 保留逐任务分支，顺序 LoRA 持续改写同一组因子。Fisher(4) 只使用末轮读出。

| 方法 | TRACE OP | CRG pass@1 |
| --- | ---: | ---: |
| Ours，Fisher(2,3,4) | [56.73](../experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) | [48.300](../experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md#ours-rank-8) |
| 无 Fisher | [28.47](../experiments/trace-native-ce-seed11/report/ouro-trace/without-fisher.md) | [29.175](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#no-fisher) |
| Fisher(4) | [56.85](../experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md) | [44.725](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#fisher-4) |
| Fisher(2,4) | [58.28](../experiments/trace-native-ce-seed11/report/ouro-trace/fisher24.md) | [48.950](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md#fisher-24) |

[消融设计与指标](../paper.md#45-ouro-上秩-8-的机制消融) · [CRG 消融汇总](../experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic) · [CRG 消融矩阵](../experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

## 计分与核验

32 张主结果矩阵和 6 张消融矩阵共覆盖 342 个训练阶段、3,116 个阶段与任务组合、1,944,688 条生成记录。以上计数排除冻结底座的阶段 0。可在仓库根目录用 CPU 运行 `python -m experiments.trace-native-ce-seed11.comparison --check-published`，从归档的逐阶段分数复算[汇总表](../experiments/trace-native-ce-seed11/report/comparison.md)。

- [Ouro 首阶段参数与生成记录](../paper.md#5-实验范围与重复计量) 汇总两套任务流四组秩 8 配置的首阶段分数、因子和投影摘要、独立解码的文本差异数。 [逐任务数据](../experiments/trace-native-ce-seed11/report/first-stage.json)
- [逐阶段 BWT 分解](../experiments/trace-native-ce-seed11/report/stage-transfer.md) 将旧任务分数变化定位到每次训练。 [TRACE 图](../experiments/trace-native-ce-seed11/report/trace-stage-transfer.svg) · [CRG 图](../experiments/trace-native-ce-seed11/report/crg-stage-transfer.svg)
- [TRACE 输出空白敏感性](../experiments/trace-native-ce-seed11/report/trace-whitespace.md) 比较严格计分与去除首尾空白后的最终分数、即时分数、净习得、BWT 和 FWT，并列出 C-STANCE 和 FOMC 各阶段的合法选项输出率。
- [CRG 逐题比较](../experiments/trace-native-ce-seed11/report/crg-pairs.md) 统计各方法与 InfLoRA 在最后阶段分别单独答对的题数，并将旧任务的 BWT 拆成对转错与错转对。
- [SD-LoRA 训练核验](studies/spectral-looplora/sd-lora-audit.md#两个底座的历史增量) 记录两个底座全部 36 个检查点的共享幅度、历史方向与末阶段前后的增量范数。
- [Ouro CRG 主表与实验预算](../experiments/trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [Ouro CRG 与旧版 TRACE 的原始归档](../experiments/trace-crg-shared-fisher-seed11/report/summary.json)
- [两套 TRACE 真权重预检](../experiments/trace-native-ce-seed11/README.md#真权重预检) · [Inkling CRG 真权重预检](../experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json)
- [训练与 vLLM 评测耗时](../experiments/trace-native-ce-seed11/report/efficiency.md) 汇总运行时间、GPU 利用率与逐条一致性对照。

## 方法、复现与日志

| 内容 | 入口 |
| --- | --- |
| 六个顺序训练基线 | [论文说明](../paper.md#42-对比基线) · [末轮监督与评测](../experiments/trace-native-ce-seed11/README.md) · [提示方法移植](../experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro) |
| 数据与计分 | [主实验设置](../paper.md#41-实验设置) · [TRACE 数据](studies/spectral-looplora/protocol.md) · [CRG 划分](../experiments/crg-algorithmic-seed11/README.md) |
| 原始日志与复现 | [两套 TRACE 与 Inkling CRG](../experiments/trace-native-ce-seed11/README.md) · [Ouro CRG 复现](../experiments/trace-crg-shared-fisher-seed11/README.md#复现) · [历史审查与旧配方](archive.md) |
| 评测后端与实验追踪 | [Ouro vLLM](guides/ouro-vllm.md) · [顺序训练与混合训练的 SwanLab 记录](guides/swanlab.md) |

## 补充实验与历史记录

[历史研究线、配方和结果](archive.md)

</details>

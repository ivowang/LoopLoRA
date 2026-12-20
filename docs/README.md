# LoopLoRA 文档

以 main 分支上的论文草稿为写作入口。本页索引完整分数、方法定义、复现实验和运行日志。 [paper.md](../paper.md) · [共享 LoRA 与多深度 Fisher](studies/shared-fisher-lora/method.md) · [指标定义](../paper.md#43-指标与矩阵)

## 论文与数据索引

| 内容 | 直接查看 |
| --- | --- |
| 主结果与消融 | [跨底座主表](../paper.md#表-1-两个底座上的最终表现) · [同结构消融表](../paper.md#表-2-两个底座上秩-8-的-fisher-标定读出) · [Ouro](#ouro-秩-8-消融) · [Inkling](#inkling-秩-8-消融) |
| 循环梯度与细化保留消融 | [论文 §4.10](../paper.md#410-循环梯度与预测保留的消融) · [12 张阶段矩阵](#循环梯度与细化保留消融) · [按读出与路径配对](../experiments/fisher-paths-seed11/report/overview.md) · [末阶段复测](../experiments/fisher-paths-seed11/report/terminal.md) |
| 离线对照 | [LoRA 混合训练结果](#离线混合训练) · [训练预算和运行入口](../experiments/mixed-lora-seed11/README.md) · [四组在线记录](../experiments/mixed-lora-seed11/README.md#swanlab) |
| 五项指标与训练资源 | [四套实验汇总](../experiments/trace-native-ce-seed11/report/comparison.md) · [参数量](../experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters) · [末阶段状态大小](../experiments/trace-native-ce-seed11/report/comparison.md#final-adapter-state-in-mib) · [精确指标与校验摘要](../experiments/trace-native-ce-seed11/report/comparison.json) |
| 方法定义 | [共享权重梯度与读出混合](../paper.md#32-共享权重的多读出-fisher) · [第三个任务的正则项](../paper.md#33-历史正则与合并) |
| 预测与细化的保留 | [联合 KL、Fisher 与循环展开](studies/shared-fisher-lora/method.md#预测与细化的保留) · [全词表漂移测量协议](../experiments/refinement-drift-seed11/README.md) · [首任务更新方向的交叉检验](../experiments/refinement-drift-seed11/report/directions.md) |
| 即时分数与后续变化 | [两个秩与六个基线的分差分解](../paper.md#47-looplora-与六个顺序基线的分差分解) · [逐阶段变化图](../experiments/trace-native-ce-seed11/report/stage-transfer.md) |
| 历史检查点的分布变化 | [漂移结果、图和矩阵](#预测与细化漂移) · [两个秩与六基线的 48 组比较](../experiments/refinement-drift-seed11/report/baselines.md) |
| 冻结检查点干预 | [论文 §4.11](../paper.md#411-冻结检查点上的输入方向与循环干预) · [旧题变化与新题增益](../experiments/loop-interventions-seed11/report/overview.md) · [六种位移的比较](../experiments/loop-interventions-seed11/report/transfer-scores.md) · [跨轮效应](../experiments/loop-interventions-seed11/report/cross-calls.md) · [图集 PDF](../experiments/loop-interventions-seed11/report/figures/interventions.pdf) · [协议与复算](../experiments/loop-interventions-seed11/README.md) |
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

每张 TRACE 矩阵包含 8 个阶段和 8 项测试，每个阶段使用 7,794 个输入。CRG 矩阵包含 10 个阶段和 10 项测试，每阶段共 4,000 道题。顺序和样本在底座间固定，训练种子为 11。 [实验设置](../paper.md#41-实验设置) · [统一监督的复现入口](../experiments/trace-native-ce-seed11/README.md) · [按方法打开 SwanLab](guides/swanlab.md#主实验)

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

## Inkling 秩 8 消融

Inkling 主方法在第 2、3 轮标定。新增的三组对照采用无 Fisher、仅第 3 轮和仅第 2 轮标定，任务监督和生成保持在第 3 轮。 [设计、训练预算与复现入口](../experiments/inkling-fisher-ablation-seed11/README.md) · [标定读出分配](../paper.md#inkling-秩-8-的机制消融)

<!-- inkling-links start -->

| 秩 8 的标定读出 | TRACE 最终 OP | TRACE BWT | CRG 最终 pass@1 | CRG BWT |
| --- | ---: | ---: | ---: | ---: |
| Ours，Fisher(2,3) | [65.58](../experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) | +0.16 | [47.850](../experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) | -0.361 |
| 无 Fisher | [37.50](../experiments/inkling-fisher-ablation-seed11/report/trace/without-fisher.md) | -32.73 | [32.475](../experiments/inkling-fisher-ablation-seed11/report/crg/without-fisher.md) | -13.639 |
| Fisher(3) | [65.88](../experiments/inkling-fisher-ablation-seed11/report/trace/final-fisher.md) | -0.30 | [47.800](../experiments/inkling-fisher-ablation-seed11/report/crg/final-fisher.md) | -0.056 |
| Fisher(2) | [65.15](../experiments/inkling-fisher-ablation-seed11/report/trace/fisher2.md) | -1.21 | [46.925](../experiments/inkling-fisher-ablation-seed11/report/crg/fisher2.md) | -0.444 |

<!-- inkling-links end -->

点击最终分数查看逐阶段矩阵。第一行沿用秩 8 主实验，其余六张矩阵独立训练，覆盖 54 个训练阶段、492 个评测单元和 307,056 条预测。BWT 单位为百分点。 [五项指标与分差分解](../experiments/inkling-fisher-ablation-seed11/report/overview.md) · [TRACE 空白敏感性](../experiments/inkling-fisher-ablation-seed11/report/overview.md#trace-对答案格式的敏感性) · [六条训练与评测日志](../experiments/inkling-fisher-ablation-seed11/README.md#swanlab)

## 循环梯度与细化保留消融

[六组结果与三个核心对比](../experiments/fisher-paths-seed11/report/overview.md) · [标定预算和核验协议](../experiments/fisher-paths-seed11/README.md) · [SwanLab 实验索引](guides/swanlab.md#循环梯度与预测保留消融)

点击分数查看该轨迹的阶段 × 任务完整矩阵、分阶段标定统计和三张漂移矩阵。点击列标题查看六组的分差分解、逐题与提示聚类区间、首任务 Fisher 尺度与方向。TRACE 的分数为 OP，CRG 为 pass@1，均按百分制显示。

<!-- fisher-paths start -->
| 配置 | [Ouro TRACE](../experiments/fisher-paths-seed11/report/ouro-trace/overview.md) | [Ouro CRG](../experiments/fisher-paths-seed11/report/ouro-crg/overview.md) | [Inkling TRACE](../experiments/fisher-paths-seed11/report/inkling-trace/overview.md) | [Inkling CRG](../experiments/fisher-paths-seed11/report/inkling-crg/overview.md) |
| --- | ---: | ---: | ---: | ---: |
| Final Local | [57.15](../experiments/fisher-paths-seed11/report/ouro-trace/final-local.md) | [42.750](../experiments/fisher-paths-seed11/report/ouro-crg/final-local.md) | [65.99](../experiments/fisher-paths-seed11/report/inkling-trace/final-local.md) | [46.350](../experiments/fisher-paths-seed11/report/inkling-crg/final-local.md) |
| Multi-depth Local | [56.76](../experiments/fisher-paths-seed11/report/ouro-trace/multi-local.md) | [47.875](../experiments/fisher-paths-seed11/report/ouro-crg/multi-local.md) | [65.59](../experiments/fisher-paths-seed11/report/inkling-trace/multi-local.md) | [47.150](../experiments/fisher-paths-seed11/report/inkling-crg/multi-local.md) |
| Prediction-only | [57.59](../experiments/fisher-paths-seed11/report/ouro-trace/prediction-only.md) | [47.075](../experiments/fisher-paths-seed11/report/ouro-crg/prediction-only.md) | [65.86](../experiments/fisher-paths-seed11/report/inkling-trace/prediction-only.md) | [46.900](../experiments/fisher-paths-seed11/report/inkling-crg/prediction-only.md) |
<!-- fisher-paths end -->

## 预测与细化漂移

[论文 §4.9](../paper.md#49-旧任务上的预测漂移与细化漂移) · [主实验与 Ouro 消融](../experiments/refinement-drift-seed11/report/overview.md) · [Inkling 消融](../experiments/inkling-fisher-ablation-seed11/report/overview.md#旧任务的漂移) · [同题配对差](../experiments/refinement-drift-seed11/report/baselines.md) · [逐项剔除与对错变化](../experiments/refinement-drift-seed11/report/sensitivity.md) · [复现命令](../experiments/refinement-drift-seed11/README.md#从归档复现)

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
| LoopLoRA 秩 8 | 23.94 | 3.56 | 7.07 | 3.05 |
| LoopLoRA 秩 32 | 19.50 | 5.30 | 7.46 | 3.54 |

### 各阶段的漂移

每个矩阵记录同一方法从学完旧任务到各后续检查点的细化漂移。表中单位为 $10^{-3}$ nat。下表链接到四套完整矩阵及对应的预测漂移、逐深度 KL、配对区间、分数变化和提示路由统计。

| 底座 | TRACE 官方顺序 1 | CRG Algorithmic | 诊断读出 |
| --- | --- | --- | --- |
| Ouro | [主实验与读出消融](../experiments/refinement-drift-seed11/report/ouro-trace.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/ouro-trace/overview.md) | [主实验与读出消融](../experiments/refinement-drift-seed11/report/ouro-crg.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/ouro-crg/overview.md) | 2、3、4 |
| Inkling | [主实验](../experiments/refinement-drift-seed11/report/inkling-trace.md) · [读出消融](../experiments/inkling-fisher-ablation-seed11/report/drift-trace.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/inkling-trace/overview.md) | [主实验](../experiments/refinement-drift-seed11/report/inkling-crg.md) · [读出消融](../experiments/inkling-fisher-ablation-seed11/report/drift-crg.md) · [循环梯度与预测保留](../experiments/fisher-paths-seed11/report/inkling-crg/overview.md) | 2、3 |

按训练轨迹去重后，四个底座与基准组合各有 14 条轨迹。共 2,044 个旧任务与后续阶段配对，包含 1,481,844 条逐题配对和 21,958,944 个参考答案位置，另有 1,308,370 个 EOS 位置单独计量。同一题跨方法和阶段重复计数。 [主实验及 Ouro 读出消融 38 条](../experiments/refinement-drift-seed11/report/summary.json) · [Inkling 读出消融 6 条](../experiments/inkling-fisher-ablation-seed11/report/summary.json) · [两底座的循环梯度与预测保留消融 12 条](../experiments/fisher-paths-seed11/report/summary.json)

按分析问题可直接查看下列图。

- [完整与局部梯度、联合与边缘分布的分差和漂移差](../experiments/fisher-paths-seed11/report/paths.svg) · [各旧任务的贡献与逐项剔除结果](../experiments/fisher-paths-seed11/report/tasks.svg)。
- [三种漂移的绝对量](../experiments/refinement-drift-seed11/report/readouts.svg)与[漂移、即时分数和遗忘的关系](../experiments/refinement-drift-seed11/report/forgetting.svg)。
- LoopLoRA [秩 8](../experiments/refinement-drift-seed11/report/baselines-r8.svg) 和[秩 32](../experiments/refinement-drift-seed11/report/baselines-r32.svg) 相对六个基线的逐任务细化漂移差。
- Inkling [标定深度的逐任务比较](../experiments/inkling-fisher-ablation-seed11/report/tasks.svg)与[相同首任务锚点的阶段轨迹](../experiments/inkling-fisher-ablation-seed11/report/first-task.svg)。
- Ouro [标定深度的逐任务比较](../experiments/refinement-drift-seed11/report/tasks.svg)与[相同首任务锚点的阶段轨迹](../experiments/refinement-drift-seed11/report/first-task.svg)。

## 计分与核验

32 张主结果矩阵和 24 张消融矩阵共覆盖 504 个训练阶段、4,592 个阶段与任务组合、2,865,856 条生成记录。以上计数不含冻结底座的阶段 0、离线混合训练和独立生成复测。

| 在仓库根目录执行的 CPU 命令 | 核验范围 |
| --- | --- |
| `python -m experiments.trace-native-ce-seed11.comparison --check-published` | [主实验与 Ouro 读出消融](../experiments/trace-native-ce-seed11/report/comparison.md) |
| `python -m experiments.inkling-fisher-ablation-seed11.results verify` | [Inkling 读出消融](../experiments/inkling-fisher-ablation-seed11/report/overview.md) |
| `python -m experiments.fisher-paths-seed11.report --manuscript --check` | [循环梯度与预测保留消融](../experiments/fisher-paths-seed11/report/overview.md)及[两轮复测](../experiments/fisher-paths-seed11/report/terminal.md) |

- [两种底座的循环梯度与预测保留消融](../experiments/fisher-paths-seed11/report/terminal.md)列出全部 24 个末阶段检查点在主评、正序复测和逆序复测中的分数、同轮方法分差及逐题变化。
- [Inkling 首阶段参数与生成](../experiments/inkling-fisher-ablation-seed11/report/overview.md#首阶段生成复核)及[末阶段固定权重复测](../experiments/inkling-fisher-ablation-seed11/report/overview.md#末阶段固定权重复测)，包含正式分数、两次复测值和逐题差异。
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

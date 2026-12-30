# 循环语言模型持续学习中的跨轮适配

> **当前实证研究**　[研究范围与协议](docs/studies/motivation-handoff/README.md) · [训练量与任务数对照](docs/studies/motivation-handoff/archive/README.md) · [逐任务分数](docs/studies/motivation-handoff/archive/tasks.csv) · [逐阶段分数](docs/studies/motivation-handoff/archive/prefix-tasks.csv) · [换机复现记录](docs/studies/motivation-handoff/replication/README.md)
>
> 实证研究采用种子 101、原生深度和开发集。下文为此前的方法稿，含种子 11 的测试集实验及单独的长程训练实验。各组数据分别报告。

## 摘要

本文研究循环语言模型中同一 token 在多轮计算之间的状态传递。跨轮 Q/V 适配（Lag）在循环核的每个 Q、V 投影上各学习一套跨轮、跨任务共享的低秩因子，当前轮读入同一位置、同一物理投影的上一轮压缩表示。任务之间累计两轮输入的二阶统计，在后续训练中约束两路总映射相对阶段入口的变化。独立版与联合版均不向前向过程提供任务编号。

Lag 单独训练在 Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 上的最终分数依次为 46.06、20.850、56.11、30.950。与原生 SD-LoRA 相比，Lag + SD-LoRA 在四组设置上的最终分差依次为 +23.79、−2.600、+34.50、+4.050 个百分点。与只约束原生 SD-LoRA 当前映射的对照相比，四组分差依次为 −0.57、+3.275、−3.72、+4.400 个百分点。在四组同模式评测中，五种新增配置的最终均分均低于该组的 InfLoRA 和两种秩 8 Fisher 基线。

另一组实验使用提示条件化的跨轮工作记忆（Working Memory）。冻结的首轮提示表示生成每个输入的控制向量。在同一 token 的多轮计算中，模型累积通道状态，并把记忆读出加回下一轮的输入。任务切换时保留控制向量在历史提示上的二阶统计量，每次参数更新后约束累计输出漂移。工作记忆单独使用或与 LoRA、InfLoRA 联合训练。

本文在两个循环语言模型上比较八种持续学习基线。六种基线为 LoRA、O-LoRA、SD-LoRA、InfLoRA、HiDe-Prompt 和 CODA-Prompt。另两种基线 Final Fisher 和 Multi-depth Fisher 在冻结循环核的 Q/V 投影上逐任务增加 LoRA 分支，各轮复用同一组权重。两者分别用末轮和多个读出估计共享权重的输入侧 Fisher，约束后续任务相对历史检查点的累计权重位移。对多读出配置，读出深度与下一 token 的联合分布相对熵可分为平均预测的变化和候选 token 在各深度间相对支持度的变化。

实验使用 Ouro-1.4B 和 Inkling 2 Mini Base，在 TRACE 官方顺序 1 与 CRG Algorithmic 发布顺序上分别训练和评测。训练种子为 11。各方法仅在原生末轮计算任务交叉熵，并在末轮贪心解码。两种 Fisher 基线均采用每任务秩 8，Multi-depth Fisher 另列每任务秩 32 的容量对照。每个底座和基准另有两组标定读出对照、三组梯度路径与保留目标对照及一组离线混合 LoRA。

按 Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 排列，独立工作记忆的最终分数依次为 42.57、18.275、30.32、16.050。与 LoRA 联合训练时为 36.16、31.600、25.85、28.750，与 InfLoRA 联合训练时为 55.98、45.275、63.59、48.325。TRACE 报告 OP，CRG 报告平均 pass@1，两者均为百分制。

在 Ouro-1.4B 的 CRG 长程训练实验中，跨轮梯度重组（LGR）将末轮损失的梯度按四次调用拆开，在历史题预测距离的局部约束下组合更新。以种子 101 训练 256k 题次，LGR、合并方向、按样本分组和输出回放的开发集终点平均 pass@1 分别为 45.82、46.99、43.95 和 51.64，同一训练量下 InfLoRA 与 Multi-depth Fisher 分别为 54.92 和 54.22。

在同样的 256k 题次下，另一组实验用四次调用的梯度贡献调整同一宿主的 Adam 更新方向。顺序 LoRA 采用本轮原生 Adam 和跨轮优化器时，终点平均 pass@1 分别为 28.32 和 26.91。InfLoRA 的两项分数分别为 50.94 和 51.29。两组均使用种子 101，同机重新训练原生对照。

## 实验结果汇总

| 测量 | 每次训练的总监督样本暴露量 | 评测 |
|---|---|---|
| [§4.21 逐轮复用历史子空间](#421-逐轮复用历史子空间) | Ouro CRG、TRACE 各 256k。每次切换另用各 128 题估计历史输入二阶矩和当前梯度 | 种子 101，末轮 CE，原生四轮，开发集 |
| [§4.20 相邻阶段的逐轮 Q/V 混合](#420-相邻阶段的逐轮-qv-混合) | 复用 §4.18 顺序 LoRA + AdamW 的 256k 轨迹，无新增训练或标定 | 种子 101，开发集，19 种安排及 1 组补测 |
| [§4.19 旧状态续算与首次失答](#419-旧状态续算与首次失答) | 复用 §4.18 四条 256k 轨迹。每条另做 14.4k 题次离线标定 | 种子 101，训练池和开发集分列 |
| [§4.18 跨轮优化器](#418-ouro-在-crg-上的跨轮优化器) | Ouro CRG 每组完整流 256k，使用历史响应的组另有 14.4k 无梯度标定 | 种子 101，开发集 |
| [§4.17 跨轮梯度重组](#417-ouro-在-crg-上的跨轮梯度重组) | Ouro CRG 完整流 256k，另从同一第八阶段模型训练第九项 25.6k | 种子 101，开发集 |
| [§4.16 历史冲突下的分轮校正](#416-历史冲突下的分轮校正) | 64k，Ouro TRACE、Ouro CRG、Inkling CRG | 种子 101，开发集 |
| [§4.13 训练量与旧任务保留](#413-训练暴露量与旧任务保留) | 整条任务流从 1k 开始分档，最高档随方法与底座而变 | 种子 101，开发集 |
| 表 1、表 2、工作记忆与 [§4.15 跨轮 Q/V 适配](#415-同一-token-的跨轮-qv-适配) | TRACE 35.235k，CRG 48k，各一档 | 种子 11，测试集 |

1k 为 1,000 次样本暴露。每次重复均计入，Fisher 标定和旧题回放单列。表 1、表 2 的固定预算在分档实验的 32k 和 64k 之间。开发集和测试集分别报告。

[相邻检查点的 19 张矩阵](experiments/depth_mix/report/README.md) · [逐轮效应与配对区间](experiments/depth_mix/report/placement.md) · [终点逐任务与失答](experiments/depth_mix/report/terminal.md) · [逐题变化](experiments/depth_mix/report/answers.md) · [秩 8 对照](experiments/depth_mix/report/rank/README.md) · [实验图](experiments/depth_mix/README.md#七张图)

[跨轮优化器的定义](#25-固定步长与一阶下降量的跨轮优化器) · [同机配对总表](experiments/loop_adam/report/README.md) · [顺序 LoRA 和 InfLoRA 逐阶段矩阵](experiments/loop_adam/report/matrices.md) · [逐任务和逐阶段分差](experiments/loop_adam/report/path.md) · [实验图](experiments/loop_adam/report/figures/README.md)

[跨轮梯度重组的定义](#24-跨轮梯度重组) · [256k 逐阶段矩阵](experiments/lgr/report/matrices.md) · [逐项习得和遗忘](experiments/lgr/report/tasks.md) · [共同答对题的保留](experiments/lgr/report/retention.md) · [缓存内外对照](experiments/lgr/report/coverage.md) · [实验图](experiments/lgr/report/figures/README.md)

[跨轮 Q/V 适配的定义](#22-共享的跨轮-qv-适配) · [§4.15 固定配方的结果与干预](#415-同一-token-的跨轮-qv-适配) · [40 张同模式矩阵](experiments/shared_loop/report/overview.md) · [逐题配对区间](experiments/shared_loop/report/paired.md) · [逐任务交互对比](experiments/shared_loop/report/trajectories.html) · [复现与日志](experiments/shared_loop/README.md)

[跨轮工作记忆的定义](#21-跨轮工作记忆) · [工作记忆的三组实验设置](docs/studies/working-memory/README.md) · [12 张工作记忆矩阵](experiments/working_memory/report/overview.md) · [表 1 持续学习配置的逐阶段矩阵](docs/README.md#主结果与阶段矩阵)

### 表 1 两个底座上的最终表现

表 1 保留各原始运行的评测设置。Lag 与五个参照的同模式结果列于 [§4.15](#415-同一-token-的跨轮-qv-适配)，其中 Ouro 的参照统一用 vLLM eager 复测。

TRACE 报告 8 项任务的平均分 OP，CRG 报告 10 项任务的平均 pass@1，均以百分制表示。顺序训练包括八种基线、一个容量对照、工作记忆及两种联合训练，共 12 种配置。Ours 表示只训练跨轮工作记忆，Ours + LoRA 和 Ours + InfLoRA 分别联合训练控制器和对应的适配器。每个数都来自固定训练预算最后一步的全量评测。离线混合训练从一开始就可以使用全部任务的训练样本。 [表 1 及对照的 72 条记录](docs/results.csv) · [混合训练矩阵](docs/README.md#离线混合训练) · [逐阶段矩阵与实验日志](docs/README.md#主结果与阶段矩阵) · [基线的五项指标与训练资源](experiments/trace-native-ce-seed11/report/comparison.md)

<!-- results overview -->

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 42.09 | 26.775 | 22.89 | 30.625 |
| O-LoRA | 52.23 | 24.300 | 60.42 | 35.850 |
| SD-LoRA | 20.82 | 23.550 | 20.67 | 27.250 |
| InfLoRA | 56.03 | 43.600 | 64.24 | 47.925 |
| HiDe-Prompt | 49.99 | 25.950 | 52.63 | 33.800 |
| CODA-Prompt | 29.73 | 10.175 | 29.19 | 9.075 |
| Final Fisher，秩 8 | 56.85 | 44.725 | 65.88 | 47.800 |
| Multi-depth Fisher，秩 8 | 56.73 | 48.300 | 65.58 | 47.850 |
| Multi-depth Fisher，秩 32 | 57.91 | 50.000 | 66.50 | 48.575 |
| Ours | 42.57 | 18.275 | 30.32 | 16.050 |
| Ours + LoRA | 36.16 | 31.600 | 25.85 | 28.750 |
| Ours + InfLoRA | 55.98 | 45.275 | 63.59 | 48.325 |
| LoRA + mixed training（离线） | 57.12 | 46.725 | 64.07 | 47.000 |

### 表 2 两个底座上秩 8 的 Fisher 标定读出

括号内数字表示标定读出轮次。下文将两种秩 8 基线简记为 Fisher(4) 和 Fisher(2,3,4)（Ouro）、Fisher(3) 和 Fisher(2,3)（Inkling）。每个底座另有两组独立对照。四组配置使用相同的逐任务秩 8 LoRA、训练样本和末轮监督。无 Fisher 组保留各任务分支，跳过标定与历史正则。启用 Fisher 时每个标定批次共使用六次探针观测。BWT 为旧任务最终分数减即时分数的平均值，单位为百分点。

#### Ouro-1.4B

[消融设置与逐阶段结果](#45-ouro-上秩-8-的机制消融)

<!-- results ouro-ablations -->

| 秩 8 的标定读出 | TRACE 最终 OP | TRACE BWT | CRG 最终 pass@1 | CRG BWT |
| --- | ---: | ---: | ---: | ---: |
| Multi-depth Fisher（2,3,4） | 56.73 | +0.29 | 48.300 | +0.056 |
| 无 Fisher | 28.47 | -34.22 | 29.175 | -19.306 |
| Final Fisher（4） | 56.85 | -1.16 | 44.725 | -1.278 |
| Fisher(2,4) | 58.28 | +0.20 | 48.950 | +0.111 |

#### Inkling 2 Mini Base

[消融设置与逐阶段结果](#inkling-秩-8-的机制消融)

<!-- inkling-scores start -->

| 秩 8 的标定读出 | TRACE 最终 OP | TRACE BWT | CRG 最终 pass@1 | CRG BWT |
| --- | ---: | ---: | ---: | ---: |
| Multi-depth Fisher（2,3） | 65.58 | +0.16 | 47.850 | -0.361 |
| 无 Fisher | 37.50 | -32.73 | 32.475 | -13.639 |
| Final Fisher（3） | 65.88 | -0.30 | 47.800 | -0.056 |
| Fisher(2) | 65.15 | -1.21 | 46.925 | -0.444 |

<!-- inkling-scores end -->

不同标定读出下的漂移见 [§4.9](#49-旧任务上的预测漂移与细化漂移)。固定读出集合、改变循环求导路径，以及仅约束边缘预测分布的结果见 [§4.10](#410-循环梯度与预测保留的消融)。另见[冻结检查点上的方向干预和跨轮测量](#411-冻结检查点上的输入方向与循环干预)。

### 表 3 旧任务的细化漂移

细化漂移 $R$（refinement drift，单位 $10^{-3}$ nat）度量各读出深度对同一候选 token 的相对支持度发生了多大变化。每种方法以刚学完旧任务时的自身检查点为参照，与学完全部任务时的检查点比较。在相同的参考答案前缀上做全词表计算，先在每条答案内平均，再在任务内平均，最后对 TRACE 的 7 个或 CRG 的 9 个旧任务等权平均。漂移的测量深度对所有方法相同。Ouro 使用第 2、3、4 轮，Inkling 使用第 2、3 轮。数值越小表示相对支持度变化越小。 [定义与预测漂移](#49-旧任务上的预测漂移与细化漂移) · [逐阶段矩阵](docs/README.md#预测与细化漂移)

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

## 1. 任务定义

令 $D$ 为底座的原生循环轮数，$K$ 为任务数。模型依次学习 $K$ 项任务。第 $k$ 阶段以当前任务为训练目标。各方法可保留各自的历史状态。两种 Fisher 基线保留前 $k-1$ 项任务的低秩增量和 Fisher 摘要。循环核在 $D$ 轮计算中复用相同的参数。 [Ouro](https://arxiv.org/abs/2510.25741)

每个阶段训练结束后，在全部任务的固定测试集上用第 $D$ 轮读出进行贪心解码。两种 Fisher 基线评测时使用全部已训练分支的增量之和，输入中不提供任务编号。

## 2. 方法与基准来源

LoRA 冻结底座并以低秩因子学习矩阵增量。O-LoRA 正则化新旧任务输入因子间的重叠。InfLoRA 用 DualGPM 保存历史输入空间，并从其正交补选择当前任务的输入方向。SD-LoRA 冻结历史低秩方向并继续学习共享幅度。 [LoRA](https://arxiv.org/abs/2106.09685) · [O-LoRA](https://arxiv.org/abs/2310.14152) · [InfLoRA](https://arxiv.org/abs/2404.00228) · [SD-LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/92f43b1d33fae4aa1958f75317f0cec1-Paper-Conference.pdf)

EWC 用 Fisher 信息度量对历史任务敏感的参数变化。本文将采用逐任务 LoRA 和输入侧 Fisher 摘要的两种配置分别记为 Final Fisher 与 Multi-depth Fisher。HiDe-Prompt 和 CODA-Prompt 则通过可扩展的输入提示适配任务。实验使用 TRACE 的生成式持续学习任务流与 CRG Algorithmic 的逐题可验证算法任务。 [EWC](https://doi.org/10.1073/pnas.1611835114) · [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [TRACE](https://arxiv.org/abs/2310.06762) · [CRG Algorithmic](https://arxiv.org/html/2608.18574v3#A1)

### 2.1 跨轮工作记忆

**提示条件。** 设 $P$ 为实际送入模型的提示序列，$h$ 为隐藏维度。用冻结底座单独运行首轮循环，得到各位置的出口状态 $u_t$。令 $s(u)=\max(10^{-6},\|u\|_2/\sqrt h)$。将归一化的提示状态逐元素变换、平均，通过固定的高斯随机矩阵 $G\in\mathbb R^{p\times h}$ 投影，并将其归一化至单位长度。

$$
k(P)=\operatorname{normalize}_2\left(G\frac1{|P|}\sum_{t\in P}\tanh\frac{u_t}{s(u_t)}\right),\qquad
[b\,;a\,;\ell]=M k(P),\qquad \rho=\sigma(\ell).
$$

$M\in\mathbb R^{3h\times p}$ 从零初始化，沿整条任务流更新。$b,a,\rho$ 分别给出加性偏置、记忆读出系数与逐通道保留率。同一提示在生成期间复用这三个量，无需任务编号。提取 $k(P)$ 时关闭所有适配器，仅用提示 token。组合配置在预测路径的每一轮应用相应的 Q/V 适配器。

**跨轮状态。** 在提示最后一个位置及其之后，对每个 token 独立初始化 $r_{0,t}=0$。令 $h_{d,t}$ 为第 $d$ 轮的传递状态。对 $d=1,\ldots,D-1$，计算

$$
r_{d,t}=\rho\odot r_{d-1,t}+(1-\rho)\odot\frac{h_{d,t}}{s(h_{d,t})},\qquad
\tilde h_{d,t}=h_{d,t}+s(h_{d,t})(b+a\odot r_{d,t}).
$$

在 $\tilde h_{d,t}$ 的加性项中，第 $i$ 轮归一化状态在通道 $j$ 上的系数为 $a_j(1-\rho_j)\rho_j^{d-i}$，整体再乘以 $s(h_{d,t})$。Ouro 使用循环出口归一化后的隐藏状态，将 $\tilde h_{d,t}$ 送入下一轮。Inkling 使用循环核最后一个部分块的出口，将更新后的向量与其他原生块向量一起供下一轮 12 层读取。每个位置在 Ouro 和 Inkling 中分别写入 3 次和 2 次，均只在末轮读出计算任务交叉熵。

**历史控制量的约束。** 设 $M_i$ 为完成任务 $i$ 时的控制器，$C_i=\mathbb E_{P\in i}[k(P)k(P)^\top]$，期望对该任务的训练提示取样本均值。阶段 $t$ 的每次 AdamW 更新得到候选控制器 $Y$，再对控制器作欧氏投影

$$
M^+=\arg\min_M\|M-Y\|_F^2,\quad
\text{s.t.}\quad R_t(M)=\frac1{3h}\sum_{i<t}\mathbb E_{P\in i}\|(M-M_i)k(P)\|_2^2\leq \epsilon^2.
$$

以 $C=\sum_{i<t}C_i$、$S=\sum_{i<t}M_iC_i$ 和 $c=\sum_{i<t}\operatorname{tr}(M_iC_iM_i^\top)$ 表示历史，则 $3h R_t(M)=\operatorname{tr}(MCM^\top)-2\langle M,S\rangle_F+c$。可行候选保持原值。对超出预算的候选，$M^+=(Y+\tau S)(I+\tau C)^{-1}$，其中 $\tau>0$ 由 $R_t(M^+)=\epsilon^2$ 确定。完成当前任务后累加三项统计量，所需存储量与历史任务数无关。投影仅限制控制器在历史提示上的平均输出变化，组合方案的 Q/V 更新沿用原方法。 [投影推导](docs/studies/working-memory/method.md)

**训练配置。** 单独使用工作记忆时仅训练 $M$，另两组分别联合训练秩 8 LoRA 或 InfLoRA。Ouro 取 $p=256$，Inkling 取 $p=120$，对应 1,572,864 和 829,440 个控制器参数。控制器学习率为 $3\times10^{-4}$，累计均方根预算为 $\epsilon=0.02$。所有任务共享这一固定预算。LoRA 与 InfLoRA 分别使用原基线学习率和阶段更新规则。三组均需一次独立的冻结提示前向，特征可按输入缓存。 [实验协议](docs/studies/working-memory/README.md) · [复现与验证](experiments/working_memory/README.md)

### 2.2 共享的跨轮 Q/V 适配

**同一位置上的跨轮计算。** 对每个循环核 Q、V 投影分别学习 $A\in\mathbb{R}^{q\times h}$ 和 $B_0,B_1\in\mathbb{R}^{o\times q}$。$h,o$ 为该投影的输入与输出宽度。设 $x_d$ 为同一 token 在第 $d$ 轮实际送入该投影的输入，$H$ 表示联合训练的原方法的完整增量。独立使用时 $H=0$。省略层号与 token 位置，有

$$
z_d=Ax_d,\qquad z_0=0,\qquad
y_d=(W_{\rm base}+H)x_d+B_0z_d+B_1z_{d-1}.
$$

所有轮次和任务共享同一套 $A,B_0,B_1$。第一轮仅读当前输入，此后每轮读出同一物理投影的上一轮 $z$，并用当前轮 $z$ 覆盖。每次原生末轮结束后释放该状态。训练时保留跨轮反向路径。所有请求都使用相同的映射，无任务专属选择器。

**历史输出变化。** 记 $T_0=H+B_0A$、$T_1=B_1A$，$J_a=T_a-T_a^-$ 为相对本阶段入口的变化。取 $x^{(0)}=x_d$、$x^{(1)}=x_{d-1}$，$x_0=0$。固定历史输入时，单投影的输出变化为

$$
\mathbb E\Vert J_0x^{(0)}+J_1x^{(1)}\Vert_2^2
=\sum_{a,b=0}^1\operatorname{tr}(J_a\Sigma_{ab}J_b^\top),
\qquad\Sigma_{ab}=\mathbb E[x^{(a)}x^{(b)\top}].
$$

每段训练结束后，以本段标定数据估计 $\Gamma_{ab}=\operatorname{tr}(\Sigma_{ab})/h$。轮次、样本等权，样本内有效 token 等权。对历次标定的 $\Gamma$ 作按阶段等权的在线平均，每个物理投影保留三个标量。用 $\Gamma_{ab}I_h$ 近似 $\Sigma_{ab}$，相当于逐块最小化 $\|\Sigma_{ab}-cI_h\|_F^2$。该近似保留平均能量与跨轮内积，舍弃输入方向之间的差异。

**优化目标。** 取 $G=\Gamma+0.0005\operatorname{tr}(\Gamma)I_2$。对分母为正的投影集合 $\mathcal P$，每次有效更新使用

$$
\mathcal L=\mathrm{CE}_D+\frac{\lambda}{|\mathcal P|}
\sum_{\ell\in\mathcal P}
\frac{G_{00}\|J_0\|_F^2+G_{11}\|J_1\|_F^2+2G_{01}\langle J_0,J_1\rangle_F}
{G_{00}\|T_0^-\|_F^2+G_{11}\|T_1^-\|_F^2}.
$$

分式中的量均对应投影 $\ell$。首段无历史项。该目标约束单段内在固定输入上的近似变化。独立版外，组合组分别与原生 LoRA、SD-LoRA、InfLoRA 一起更新。原方法保留自己的方向选择、冻结和提交规则。另设只给 SD-LoRA 增加历史项的对照，取 $T_0=H,T_1=0$，上式分式简化为 $\|H-H^-\|_F^2/\|H^-\|_F^2$。

**固定配方。** 每个新增模块取 $q=5$，初始两路输出因子为零，学习率 $3\times10^{-4}$，缩放为 1，$\lambda=1$。Ouro 和 Inkling 分别新增 1,474,560 和 768,000 个可训练参数，组合组另计原方法的参数。训练分界用于更新历史统计和重建优化器，组合组还执行原方法的分界操作。只在原生末轮监督答案及 EOS。[方法与推导](docs/studies/cross-loop-operators/method.md) · [原有方法的训练规则](docs/studies/cross-loop-operators/cooperation.md) · [实现与运行记录](experiments/shared_loop/README.md)

### 2.3 历史冲突下的分轮校正

§4.16 使用一套跨任务共享的秩 8 因子 $\theta=\{A_\ell,B_\ell\}$。循环核第 $d$ 次调用的 Q 或 V 投影 $\ell$ 取

$$
W_{\ell,d}=W^0_\ell+B_\ell\operatorname{diag}(1+c_{\ell,d})A_\ell,\qquad
\sum_{d=1}^D c_{\ell,d}=0.
$$

各轮增量的平均为 $B_\ell A_\ell$。每个分量有 $D-1$ 个独立的校正系数，Ouro 和 Inkling 分别增加 1,152 和 384 个自由度。$c$ 从零开始，初始任务只更新共享因子。训练器可以看到任务边界。推理时将各轮增量合并到对应投影，所有输入使用同一组权重，不输入任务编号。

**退出任务时记录的统计。** 在每个非末任务训练结束时，取该阶段最先出现的 128 个不同训练样本，每 32 个样本一组。对每道题，在参考前缀下保留末轮读出中目标 token 严格领先的位置，包含 EOS。计算目标 logit 减去最高非目标 logit 的间隔，先在每题的保留位置上平均，再在有覆盖的题上平均。每个有效组形成一个标量 $m_j$。记 $G_j=\nabla_\theta m_j$，$H_j=\Pi\nabla_c m_j$，其中 $\Pi$ 对每个投影的每个分量沿轮次去均值。两组梯度在退出时计算并固定。由所有历史组得到 $G,H$。新行的余量 $b_j$ 初始化为零，此后按每步实际写入的位移 $v,z$ 累加 $G_jv+H_jz$。

**遇到冲突时的更新。** 当前任务只计算原生末轮的交叉熵，记其梯度为 $g_\theta,g_c$。共享因子用 AdamW 产生提议 $u$，只更新一次优化器状态。令 $R=\|u\|_2$、$\tilde b=\max(b,0)$，冲突行集合为 $\mathcal I=\{j:\tilde b_j+G_j u<0\}$。若集合为空，则使用 $(u,0)$。有冲突时先求共享解

$$
v_0\in\arg\min_{\|v\|_2\le R,\;Gv\ge-\tilde b}g_\theta^\top v .
$$

随后将轮次位移限制在 $\mathcal Z=\operatorname{span}\{H_j^\top:j\in\mathcal I\}$，求解

$$
\begin{aligned}
\min_{v,z}\quad & g_\theta^\top v+g_c^\top z\\
\text{s.t.}\quad & Gv+Hz\ge\min(0,Gv_0),\\
& \|v\|_2^2+\rho\|z\|_2^2\le R^2,\qquad z\in\mathcal Z.
\end{aligned}
$$

两个问题均约束所有历史行，不等式和最小值逐行计算。首次标定时固定 $\rho=\max\{\operatorname{median}_j(\|H_j\|_2^2/\|G_j\|_2^2),\eta^2p/(0.1^2 q)\}$，其中 $p$ 为共享参数量，$q$ 为实际存储的轮次系数个数，$\eta$ 为共享因子学习率。$c$ 只在第二个问题中更新。由于 $(v_0,0)$ 可行，第二个问题的最优一阶目标不高于第一个。该关系只涉及本步和固定的梯度摘要。各阶段的实际间隔及自由生成分数另行测量。

[约束与单行闭式推导](docs/studies/long-training-retention/research-plan.md#44-哪些冲突能从循环结构中受益) · [训练及求解器](experiments/loop_correction/README.md)

### 2.4 跨轮梯度重组

本节的跨轮梯度重组（Loop Gradient Recomposition，LGR）在一次更新中区分循环核各次调用对损失的贡献。第 $k$ 个任务训练一组新秩 8 因子，冻结此前所有增量。每个 Q/V 投影在四次调用中共享

$$
W_\ell=W^0_\ell+\sum_{s=1}^k B_{\ell,s}A_{\ell,s}.
$$

每阶段有 1,572,864 个可训练参数，累计增量秩上界为 $8k$。部署时将增量合并到基座，推理无需额外状态、任务编号或路由。

**当前任务。** 记当前因子为 $\theta$，在计算图中区分四次使用同一组因子的节点 $\theta^{(d)}$，记 $g_d=\partial\mathrm{CE}_4/\partial\theta^{(d)}$。各项保留通过后续调用的梯度，$g=\sum_d g_d$。用同一裁剪系数缩放各项，对每项分别维护 Adam 一阶矩，使用裁剪后梯度和的逐元素平方更新共享二阶矩。令 $u_d$ 为相应的预条件下降步。固定梯度历史时，$\sum_d u_d$ 在精确算术下等于一次普通 Adam 步。将四列与一个降低旧题平均预测距离的方向合成矩阵 $U$，实际写入共享因子的更新为 $Ua$。带符号的系数 $a$ 每步求解一次，用后丢弃。

**历史任务。** 训练时维护总量不超过 256 题的缓存，按已学任务均分。每步每项旧任务抽取一道训练题。在参考答案前缀下，取该题退出任务时的末轮分布 $q_i$，保留每个位置概率最大的 32 个词及尾部总质量。按同一分桶读取当前分布 $p_i$。记 $L_i$ 为含 EOS 的答案长度，将各位置的 $2(\sqrt{p_i}-\sqrt{q_i})/\sqrt{L_i}$ 拼接成残差 $r_i$，令 $R_i=\|r_i\|^2$。以 $T_{ij}$ 表示残差对第 $j$ 次调用中当前因子的导数。每题抽取一组独立随机正负号 $\xi_i$，该题各轮共用，令 $z_{ij}=\xi_i^\top T_{ij} U$。

$$
h_i=U^\top\nabla_\theta R_i,\qquad
Q_i=\left(\sum_j z_{ij}\right)^\top\!\left(\sum_j z_{ij}\right).
$$

对独立于 $\xi_i$ 的固定方向 $Ua$，$\mathbb E[a^\top Q_i a]=\|(\sum_j T_{ij})Ua\|^2$。逐轮平方和对照将 $Q_i$ 换成 $\sum_j z_{ij}^\top z_{ij}$，线性项保持不变。两者的差为不同调用响应间的交叉项。

**选择更新。** 每步在以下约束下最大化新任务损失的一阶下降量。

$$
\max_{a}\ -g^\top U a,\qquad \|Ua\|_2\leq\left\|\sum_d u_d\right\|_2,\qquad
h_i^\top a+a^\top Q_i a\leq \max\{0,0.01-R_i\}\quad(\forall i).
$$

合并方向对照以 $\sum_d u_d$ 替代四个 $u_d$，保留历史修复方向。在同一参数状态与同一历史约束下，合并方向的可行解也属于逐轮搜索空间。该包含关系只涉及局部目标。每阶段首步、每 16 步及末步在抽中的旧题上重算实际风险，按 $1,1/2,1/4,1/8,0$ 依次缩放更新，直至所有重算值不超过 $\max(R_i,0.01)+10^{-6}$。抽样、随机投影和间隔复核均不提供整个历史数据集的风险上界。

[训练实现、对照与预算](experiments/lgr/README.md)

### 2.5 固定步长与一阶下降量的跨轮优化器

每批只计算末轮任务交叉熵。将共享参数 $\theta$ 的四次使用视为数值相同的四个变量，记通过完整循环反传得到的贡献为 $g_d$，总梯度为 $g=\sum_d g_d$。原生 AdamW 使用裁剪后的总梯度，产生更新 $s_A$。另用同一裁剪系数分别累积四份一阶矩，结合总梯度的二阶矩得到

$$
u_d=-\eta\frac{\hat m_d}{\sqrt{\hat v}+\epsilon},\qquad
\mathcal N=\operatorname{span}\{u_1,\ldots,u_4\}\cap g^\perp.
$$

取 $\mathcal N$ 的正交列基 $E$，令 $p=E^\top s_A$。在 $\|z\|=\|p\|$ 上选取 $s=s_A+E(z-p)$。由于 $g^\top E=0$，两步对当前损失的一阶变化相等。沿 $\mathcal N$ 的分量由 $Ep$ 替换为等长的 $Ez$，其正交补不变，因此 $\|s\|=\|s_A\|$。等式以同一训练状态下的可训练因子为坐标。原生一阶矩和二阶矩不因重组而改写。

每项 $i$ 结束时，记各投影 $\ell$ 的有效适配增量为 $M_{i\ell}$，投影输入的未中心化二阶矩为 $C_{i\ell}$。每道训练题与每次调用等权，在题内对非填充位置取平均。第 $k$ 项的历史响应误差为

$$
\mathcal R(M)=\frac{1}{k-1}\sum_{i<k,\ell}
\left\|(M_\ell-M_{i\ell})C_{i\ell}^{1/2}\right\|_F^2.
$$

保存各投影的 $C_{i\ell}$、$M_{i\ell}C_{i\ell}$ 和 $\operatorname{tr}(M_{i\ell}C_{i\ell}M_{i\ell}^\top)$ 的历史均值即可计算该量。在 $\theta+s_A$ 处线性化适配增量，求解球面上的二次最小化，再以实际写入精度的因子乘积复核。只有原生步和候选步对当前任务均为一阶下降方向、候选相对同一状态下的原生 Adam 提议严格降低 $\mathcal R$、且两项等式通过误差检查时，才采用候选。其他情况沿用原生步。第一项无历史约束。

顺序 LoRA 在同一对输入与输出因子上连续更新。InfLoRA 的输入基按任务确定，优化器只调整当前可训练输出因子的更新。两者均在推理前将增量合入 Q/V。训练中额外保存的历史统计和分轮动量不参与推理。

[完整推导与局部迁移判据](docs/superpowers/specs/2026-12-27-loop-optimizer-design.md) · [预算、对照与复现](experiments/loop_adam/README.md)

### 2.6 逐轮复用历史子空间

[定义与推导](docs/studies/depth-reuse/method.md) · [训练与评测协议](experiments/depth_reuse/README.md)

在任务 $k$ 开始时，对每个物理 Q/V 投影，记 $U$ 为 InfLoRA 的历史保护子空间的一组标准正交基，$A$ 为从补空间中选取的输入方向，$AU=0$。第 $d$ 轮调用同一物理层时，当前任务对投影的增量为

$$
\Delta W_d=BA+CR_dU^\top.
$$

$B,C$ 在各轮共享，宽度分别至多为 8 和 2，均从零开始训练。$A$ 和 $R_dU^\top$ 在本任务内固定。首任务只有 $BA$。任务边界提交各轮的增量并重置优化器。训练与推理均使用同一套逐轮权重，无需输入任务编号。

对每个已完成任务，在提交后的模型上以非填充 token 为单位计算每轮投影输入的二阶矩，按任务等权在线更新 $\bar C_d$。当前任务在入口模型上计算末轮监督损失对各次调用的梯度 $G_d$，保留后续循环对该次调用的反向传播。定义 $H_d=G_dU$，$K_d=U^\top\bar C_dU+\lambda I$。$\lambda$ 取四轮受保护方向平均方差的 1%，下限为 $10^{-10}$。

以 $X_dU^\top$ 表示受保护子空间内的候选增量，考虑同一历史响应预算下的局部问题

$$
\max_{\{X_d\}}-\sum_d\langle H_d,X_d\rangle
\quad\text{s.t.}\quad
\sum_d\operatorname{tr}(X_dK_dX_d^\top)\le1,\qquad
\operatorname{rank}[X_1,\dots,X_D]\le2.
$$

取 $K_d=L_dL_d^\top$，拼接 $Z=[H_1L_1^{-\top},\dots,H_DL_D^{-\top}]$，记 $Z_2$ 为最佳秩二近似。令 $Y_d=X_d L_d$，约束变为拼接矩阵的 Frobenius 范数不超过 1，联合秩保持不变。由奇异值迹不等式，最大一阶下降量为 $\lVert Z_2\rVert_F$。当该值非零时，取 $[Y_1,\dots,Y_D]=-Z_2/\lVert Z_2\rVert_F$。按轮拆分右奇异向量并乘 $L_d^{-1}$，得到输入方向 $R_d$，再将每行的跨轮均方范数归一为 1。测量候选步时对输出列做逆缩放。

约束 $X_1=\dots=X_D$ 得到共享方向对照，其可行集合包含于上述逐轮问题。合并二阶矩对照保留各轮梯度，并用所有轮的平均二阶矩构造方向。三者的离线候选步用同一组分轮 $K_d$ 度量。正式任务训练只沿用输入方向，输出因子由 AdamW 学习，后续更新没有上述单位响应约束。

## 3. 两种 Fisher 基线

两种秩 8 配置使用相同的逐任务 LoRA、标定样本、探针观测总数、摘要秩和历史正则。区别在于估计 Fisher 时使用哪些读出以及如何分配六次观测。

| 秩 8 基线 | 读出集合 $\mathcal D$ | Ouro 每批观测 | Inkling 每批观测 |
| --- | --- | --- | --- |
| Final Fisher | $\{D\}$ | 第 4 轮 6 次 | 第 3 轮 6 次 |
| Multi-depth Fisher | $\{2,\ldots,D\}$ | 第 2、3、4 轮各 2 次 | 第 2、3 轮各 3 次 |

每个读出都沿截至该轮的所有循环调用反向传播。Final Fisher 仅在末轮读出，仍包含前面各轮的梯度贡献。仅保留末次调用梯度的配置记为 Final Local，见 [§4.10](#410-循环梯度与预测保留的消融)。

### 3.1 逐任务共享 LoRA

在阶段 $k$，循环核每轮对投影 $\ell$ 使用同一个有效权重

$$
W_{k,\ell}=W_{0,\ell}+\sum_{j=1}^{k} B_{j,\ell}A_{j,\ell}.
$$

$W_{0,\ell}$ 是冻结投影。每项任务使用一组秩 $r$ 的普通因子，取 $\alpha=r$。$A_{k,\ell}$ 用 Kaiming-uniform 初始化，$B_{k,\ell}$ 置零。每个阶段只更新当前分支，旧分支冻结。各轮对相同因子求导，输入状态和影响输出的路径随循环深度变化。

### 3.2 共享权重的多读出 Fisher

#### 保留预测与深度间的相对变化

固定指令和答案前缀 $x$，省略下文的条件 $x$。以 $p_{\theta,d}(y)$ 表示第 $d$ 轮对下一 token 的分布。给定读出集合 $\mathcal D$ 与固定权重 $\pi_d=1/|\mathcal D|$，定义

$$
q_\theta(d,y)=\pi_d p_{\theta,d}(y),\qquad
m_\theta(y)=\sum_d q_\theta(d,y),\qquad
\rho_\theta(d\mid y)=\frac{q_\theta(d,y)}{m_\theta(y)}.
$$

该联合分布记录一次读出的深度和一个候选 token。$m$ 是对深度取边缘的预测，$\rho$ 则在给定候选词后描述各深度对它的相对支持。对任意 $d,e$，有

$$
\log\frac{\rho_\theta(e\mid y)}{\rho_\theta(d\mid y)}
=\log\frac{\pi_e}{\pi_d}+\log p_{\theta,e}(y)-\log p_{\theta,d}(y).
$$

**命题 1（Prediction and Refinement Preservation）。** 以刚学完任务 $i$ 的模型为锚点，与阶段 $k>i$ 的模型比较。分别按深度和 token 展开 KL 链式法则，得到

$$
\begin{aligned}
J_{i,k}
&=\mathrm{KL}(q_i\Vert q_k)
=\sum_d\pi_d\,\mathrm{KL}(p_{i,d}\Vert p_{k,d})\\
&=\underbrace{\mathrm{KL}(m_i\Vert m_k)}_{M_{i,k}\ \text{(prediction drift)}}
+\underbrace{\mathbb E_{y\sim m_i}\mathrm{KL}\!\left(\rho_i(\cdot\mid y)\Vert\rho_k(\cdot\mid y)\right)}_{R_{i,k}\ \text{(refinement drift)}} .
\end{aligned}
$$

$M$ 衡量平均预测的变化。$R$ 衡量旧预测分布加权的跨深度相对支持度变化。例如两个阶段在第 2、3、4 轮对某个二元事件的概率分别为 $(0.2,0.8,0.9)$ 与 $(0.8,0.2,0.9)$。末轮预测和平均预测均相同，但 $R=0.5545$ nat。这里的 refinement 指不同读出之间的预测变化，无需假设每次循环都提高正确率。

#### 联合分布的局部度量

**命题 2（Fisher 分解）。** 在锚点 $\theta_i$ 处记 $g_d(y)=\nabla_\theta\log p_{i,d}(y)$，$\bar g(y)=\sum_d\rho_i(d\mid y)g_d(y)=\nabla_\theta\log m_i(y)$，并令 $Z_{de}(y)=g_e(y)-g_d(y)$。联合 KL 的二阶展开为 $\frac12\delta^\top F_i^q\delta+o(\|\delta\|^2)$。对固定前缀，按 $y$ 对分数向量的二阶矩作条件分解，有

$$
F_i^q=\sum_d\pi_d F_i^{(d)}
=\underbrace{\mathbb E_{m_i}[\bar g\bar g^\top]}_{F_i^{\mathrm{pred}}}
+\underbrace{\mathbb E_{m_i}\!\left[\sum_{d<e}
\rho_i(d\mid y)\rho_i(e\mid y) Z_{de} Z_{de}^\top\right]}_{F_i^{\mathrm{ref}}}.
$$

其中 $F_i^{(d)}=\mathbb E_{p_{i,d}}[g_d g_d^\top]$。第二项是条件协方差的期望，$Z_{de}$ 是跨深度对数概率比的梯度。仅对边缘预测 $m_i$ 计算 Fisher 得到第一项。对各深度的 Fisher 等权求和并归一化则包含两项。只选一个读出时，相对支持度项为零。

#### 循环核的权重共享

将循环核临时展开为参数独立的 $D$ 份副本，以 $\phi(W)=(W,\ldots,W)$ 表示参数绑定。由链式法则，共享参数上的 Fisher 为 $F_{\mathrm{shared}}=J_\phi^\top F_{\mathrm{unrolled}}J_\phi$，其中 $J_\phi$ 为绑定映射的雅可比。对第 $d$ 轮预测，只有前 $d$ 次调用贡献梯度。

任务 $i$ 训练完毕后，在标定样本的有效答案位置使用真实 token 前缀。对每个标定读出 $d$，从该读出的预测分布抽样 $\tilde y$。记模型分数关于投影的共享权重梯度为 $G_{i,\ell}^{(d)}=\nabla_{W_{i,\ell}}\log p_i^{(d)}(\tilde y\mid x)$。若临时以 $W_{i,\ell,t}$ 记第 $t$ 轮的权重副本，则

$$
G_{i,\ell}^{(d)}
=\left.\sum_{t=1}^{d}\nabla_{W_{i,\ell,t}}\log p_i^{(d)}(\tilde y\mid x)
  \right|_{W_{i,\ell,t}=W_{i,\ell}}.
$$

同一读出内，各轮的梯度先相加，所以单个末轮读出的二阶矩已包含跨轮项。多个读出之间则分别计算二阶矩，再等权混合。对固定的任务和投影，省略下标 $i,\ell$，用 $\mathcal D$ 表示标定读出的集合。输入侧 Fisher 的目标矩阵为

$$
F_{\mathrm{in}}=\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D}
\mathbb E_{x}\,\mathbb E_{\tilde y\sim p^{(d)}(\cdot\mid x)}
\left[(G^{(d)})^\top G^{(d)}\right].
$$

这里 $x$ 取自标定集的有效答案位置。每个批次在各读出上使用相同的位置与相等的观测次数。一次观测 $o$ 选定读出 $d_o$，在该批次的 $N_o$ 个位置独立抽样。设投影有 $m$ 个输出维和 $n$ 个输入维。在所有循环轮次的同一投影上加入探针 $H_o M_o$，其中 $H_o\in\{-1,+1\}^{m\times p}$ 的元素独立等概率取值，$M_o\in\mathbb R^{p\times n}$ 初始化为零。对抽样 token 的对数概率之和关于 $M_o$ 求导，得到

$$
S_o=H_o^\top\sum_{z=1}^{N_o}G^{(d_o)}(z),\qquad
C_{i,\ell}C_{i,\ell}^\top\ \approx\
\frac{\sum_o S_o^\top S_o}{p\sum_o N_o}.
$$

式中 $G^{(d_o)}(z)$ 是位置 $z$ 的共享权重梯度。实现按批次拼接 $S_o$ 的行，累积到至少 $2q$ 行时压缩为前 $q$ 个主方向，保留对应的奇异值尺度。最后一次压缩与归一化得到至多 $q$ 列的摘要 $C_{i,\ell}$。命题 2 的两项分解也适用于压缩前的输入侧二阶矩。逐投影近似、输出维求和及截秩会损失完整 Fisher 的信息。该正则没有对有限次更新后的 $M$ 或 $R$ 给出上界。 [推导与证明](docs/studies/shared-fisher-lora/method.md) · [探针与标定](looplora/shared_fisher.py) · [行压缩](looplora/fisher.py)

### 3.3 历史正则与合并

到阶段 $k$ 时，历史模型 $i$ 的权重位移由 $i$ 之后的增量组成。使用以下训练目标

$$
\mathcal L_k
=\mathrm{CE}_{D}
+\frac{\lambda}{k-1}
 \sum_{i<k}\sum_\ell
 \left\|\left(\sum_{i<j\le k} B_{j,\ell}A_{j,\ell}\right)C_{i,\ell}\right\|_F^2.
$$

首阶段仅优化 $\mathrm{CE}_{D}$，上式用于 $k>1$。例如学习第三项任务时，相对第一项任务的位移包含第二、三项增量，相对第二项任务的位移只包含第三项增量。第二项增量已冻结，仍参与前一个惩罚项的计算。

每个投影和历史任务分别存储 $r(m_\ell+n_\ell)$ 个 LoRA 系数与至多 $qn_\ell$ 个摘要系数，其中 $m_\ell,n_\ell$ 是输出与输入维度。正则可直接由低秩因子计算，无需显式构建稠密位移。推理时将已学分支的乘积之和合并到原始 Q/V 投影。vLLM 按底座的原生轮数运行，循环核的各轮复用合并后的权重。

## 4. TRACE 与 CRG 主实验

### 4.1 实验设置

每个基准固定样本划分，训练种子均为 11。持续学习实验使用固定的任务顺序。设底座的原生轮数为 $D$。所有方法均在原生最后一轮计算任务监督交叉熵，并在同一底座上对齐训练样本、主监督训练步数、目标 token 数、测试样本及逐任务生成上限。方法各自的标定与回放计算另计。有效训练批量为 16，文本上限为 2,048 个 token。评测始终在该底座的第 $D$ 轮做贪心生成，逐阶段覆盖该任务流的全部固定测试样本。

| Benchmark | 任务流 | 每阶段监督训练 | 损失读出 | 每阶段测试 |
| --- | --- | --- | --- | --- |
| TRACE | 官方顺序 1，8 项任务 | 至多 1,000 条，5 个 epoch | $\mathrm{CE}_D$ | 全部 7,794 条 |
| CRG Algorithmic | 发布顺序，10 项任务 | 1,600 条，3 个 epoch | $\mathrm{CE}_D$ | 每任务 400 条，共 4,000 条 |

TRACE 每遍 7,047 条，六项各 1,000 条，NumGLUE-cm 和 NumGLUE-ds 分别为 154 和 893 条。五遍合计 35,235 次暴露、2,220 步。CRG 每遍 16,000 条，三遍合计 48,000 次暴露、3,000 步。Ouro 在两套基准分别监督 2,199,155 和 865,647 个 token，Inkling 分别为 2,049,440 和 859,530 个 token。监督量只计答案及结束标记。[逐任务预算](experiments/mixed-lora-seed11/report/supervision.md)

低秩方法只在冻结底座的循环核 Q/V 投影上加适配器。两种 Fisher 基线均使用每任务秩 8，Multi-depth Fisher 另设秩 32，每任务的 LoRA 参数量为秩 8 的四倍。三种配置均使用学习率 $3\times10^{-4}$、历史强度 $\lambda=0.1$、摘要秩上限 $q=24$ 和探针宽度 $p=8$。Fisher 每任务标定至多 128 条样本，每批做六次探针观测。中间读出用于 Fisher 标定，任务监督统一在最终读出。TRACE 的标定样本从训练源单独留出，CRG 的标定样本来自当前任务训练集。CRG 沿用原研究的算法任务顺序，按[数据生成种子 20261212](experiments/crg-algorithmic-seed11/data-manifest.json)固定 Reasoning Gym 的训练和评测实例。 [TRACE 数据](docs/studies/spectral-looplora/protocol.md) · [CRG 划分与校验器](experiments/crg-algorithmic-seed11/README.md)

| 底座 | 原生轮数 $D$ | 循环核 Q/V 投影数 | Final Fisher 读出 | Multi-depth Fisher 读出 | 评测后端 |
| --- | ---: | ---: | --- | --- | --- |
| Ouro-1.4B | 4 | 48 | 第 4 轮 | 第 2、3、4 轮 | vLLM 0.18.0 |
| Inkling 2 Mini Base | 3 | 24 | 第 3 轮 | 第 2、3 轮 | vLLM 0.35.0 |

#### Multi-depth Fisher 的每任务秩

在上表的原始评测设置中，每阶段可训练参数从秩 8 的 1,572,864（Ouro）和 835,584（Inkling）提高到秩 32 的 6,291,456 和 3,342,336。训练配置除秩与目录外相同。下表分差为秩 32 减秩 8，单位为百分点。BWT 为前面各项最终分减即时分的均值。每项任务内按截断后的提示 token 分簇，配对重抽 2,000 次。方括号为固定训练轨迹的 95% 分位区间。

| 设置 | 最终分差 | 即时分差 | BWT 分差 |
|---|---:|---:|---:|
| Ouro TRACE | +1.181 [−0.110, +2.576] | +1.824 | −0.735 |
| Ouro CRG | +1.700 [+0.875, +2.575] | +2.000 | −0.333 |
| Inkling TRACE | +0.920 [−0.070, +1.996] | +0.892 | +0.031 |
| Inkling CRG | +0.725 [−0.125, +1.575] | +0.150 | +0.639 |

在 TRACE 的 81 道 NumGLUE-cm 测试题上，秩 32 比秩 8 在两底座分别净多答对 8 题和 5 题。保持训练过程不变，排除这一项后其余七项的平均最终分差为 −0.061 和 +0.169。该项为查看结果后选取。[秩对照、开销与分支谱统计](experiments/trace-native-ce-seed11/report/rank-contrast.md) · [逐任务分差](experiments/trace-native-ce-seed11/report/rank-tasks.csv)

### 4.2 对比基线

Final Fisher 和 Multi-depth Fisher 的训练与标定见 [§3](#3-两种-fisher-基线)。以下列出其余六种顺序基线和离线对照。

顺序 LoRA 在每个 Q/V 投影上维护一组秩 8 的因子，第一次以 Kaiming-uniform 初始化输入因子，输出因子置零。取 $\alpha=r$，每轮使用同一个 $BA$ 增量。各阶段从上一阶段的适配器权重开始，在当前任务上继续更新同一组因子。 [LoRA](https://arxiv.org/abs/2106.09685) · [顺序训练设置](docs/studies/spectral-looplora/baselines.md#顺序-lora)

**LoRA + mixed training** 使用与顺序 LoRA 相同的秩 8 因子、初始化和学习率。在各基准内将全部任务的训练样本分层混合，每轮无放回采样。TRACE 每轮 7,047 条，5 轮共 35,235 次样本使用、2,220 个优化步。每轮 444 个有效批中，290 批覆盖七项任务，154 批覆盖全部八项任务。CRG 每轮 16,000 条，3 轮共 48,000 次样本使用、3,000 个优化步，每批均覆盖十项任务。两套底座共享样本分组。先混合任务构造有效批，再按长度拆成微批累积梯度。单个微批可只含一项任务。每步按有效批内全部答案 token 数归一化交叉熵。离线混合训练始终保留 AdamW 状态，顺序 LoRA 在切换任务时重建优化器。 [分批与预算](experiments/mixed-lora-seed11/README.md)

O-LoRA 保存每个任务的输入、输出因子，训练当前任务时冻结已归档分支。每个投影在所有轮次使用各分支之和 $\sum_{i\le k}(32/8)B_{i,\ell}A_{i,\ell}$。采用发布实现的输入 dropout 0.1，并对新旧输入因子的交叉积加入逐元素 L1 损失，系数为 0.5。历史损失按旧任务与投影求和。发布版使用 L1，论文 Eq. 8 写为平方形式。 [O-LoRA 论文](https://arxiv.org/abs/2310.14152) · [发布版损失](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/uie_trainer_lora.py#L90-L109)

SD-LoRA 采用论文式（4）的自回归移植。对每个任务 $i$ 和投影 $\ell$ 学习单位 Frobenius 范数的方向 $\widehat Z_{i,\ell}=B_{i,\ell}A_{i,\ell}/\|B_{i,\ell}A_{i,\ell}\|_F$。配置为每任务每投影秩 8。在阶段 $k$，每个投影的增量为 $\sum_{i=1}^{k}\alpha_i \widehat Z_{i,\ell}$，在所有轮次复用。每任务用一个跨全部 Q/V 投影共享的实数幅度 $\alpha_i$。当前方向以非零因子初始化，新增幅度初始化为零，阶段起点保持既有函数。训练更新当前方向和全部已见任务的幅度，历史方向固定。方向和幅度的学习率分别为 $10^{-3}$ 和 $8\times10^{-3}$。监督目标使用共同的冻结词表头。静态增量在推理前合并至底座投影。作者发布的视觉版采用不同的方向归一化、初始化与训练设置。 [SD-LoRA 原文](https://arxiv.org/html/2501.13198v3#S3.SS2) · [移植与核验](docs/studies/spectral-looplora/sd-lora-audit.md)

InfLoRA 在阶段开始时采集当前任务标定样本在各原生轮次的非 padding 投影输入。对输入 Gram 矩阵 $C$ 计算 $PCP$，其中 $P$ 投影到 DualGPM 未保护的空间。取主特征方向构成冻结的输入因子，只优化零初始化的输出因子。阶段结束后合并增量，再以当前阶段模型重估标定激活及历史空间。采用论文的激活迹能量定义，阈值为 $0.95+0.05(i-1)/K$。 [InfLoRA 论文](https://arxiv.org/html/2404.00228v3#S3.SS2.SSS2) · [移植细节](docs/studies/spectral-looplora/baselines.md)

六种顺序训练的低秩基线和离线混合 LoRA 均列出名义秩 8 的结果。顺序 LoRA、混合 LoRA 和 O-LoRA 使用 $3\times10^{-4}$ 的学习率，InfLoRA 使用 $5\times10^{-4}$。InfLoRA 只训练 $B$，在 Ouro 上每阶段训练参数数目是任一秩 8 Fisher 基线的一半。 [各方法参数量](experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters) · [末轮监督实验配置](experiments/trace-native-ce-seed11/README.md)

两个提示基线各使用 32 个连续输入位置，保留原始文本和解码预算。路由查询取冻结底座原生最终读出在最后一个有效指令位置的状态。评测路由只依赖待解指令。两个移植版本均采用自回归输入和词表预测。 [提示方法移植说明](experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro)

CODA-Prompt 对各已引入分量计算 $w_i=\cos(q\odot A_i,K_i)$ 并组合 $\sum_iw_iP_i$。TRACE 和 CRG 每项任务分别新增 12 和 10 个分量。新分量相对历史空间正交初始化，正交惩罚系数为 0.1。历史分量冻结，仍参与组合。每个阶段以 $2\times10^{-3}$ 的学习率起步，逐步按余弦退火。 [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [监督训练](looplora/prompt_train.py)

HiDe-Prompt 首阶段直接训练新提示。后续阶段用上一个提示初始化新提示，按固定权重 0.9 和 0.1 组合可训练的新提示和冻结的历史提示均值。主监督训练采用因果交叉熵和源位置对比正则。提示学习率在 TRACE 和 CRG 上分别为 $2\times10^{-3}$ 和 $10^{-2}$，秩 8 词表残差的学习率为 $3\times10^{-4}$。

从第二个阶段起，HiDe-Prompt 在主监督训练结束后从冻结查询的高斯分布回放特征，拟合任务路由器（TII）。每个阶段还按目标 token 回放带提示的隐状态，校准共享词表残差（TAP）。两项学习率分别为 $10^{-2}$ 和 $10^{-3}$。每个底座在 TRACE 上额外执行 448 步 TII 和 576 步 TAP，在 CRG 上额外执行 576 步 TII 和 880 步 TAP。 [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [校准步数与实现](experiments/trace-native-ce-seed11/README.md#hide-prompt-校准更新)

### 4.3 指标与矩阵

在持续学习实验中，每学完一项任务，用该阶段的检查点评测全部任务，包括序列中尚未训练的任务。矩阵的第 $k$ 行对应训练完第 $k$ 项任务的检查点，第 $i$ 列对应第 $i$ 项任务的固定测试集。阶段 0 是同一底座、同一任务流各方法共享的冻结参照。

离线混合训练在相同累计优化步数保存检查点，逐次评测全部测试任务。各任务从训练开始即可访问，因此离线混合训练只报告各检查点的逐任务分数和宏平均，不计算即时表现、净习得、BWT 和 FWT。

TRACE 每项任务沿用其相应指标并缩放至 0–100，等权平均得到总体分数 OP。主结果在 C-STANCE、FOMC、NumGLUE-cm 和 NumGLUE-ds 上采用 TRACE 发布的严格字符串匹配。对这四项任务另报告去首尾空白后的敏感性分析。CRG 用固定的格式与答案校验器判定单个生成，在任务内求 pass@1，再对任务取宏平均。 [TRACE 空白敏感性分析](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

令 $P_{k,i}$ 为阶段 $k$ 在底座原生最终读出下对任务 $i$ 的分数，$K$ 为任务流长度。最终分数 $A$、即时分数 $I$、净习得 $G$ 及前后向迁移定义为

$$
\begin{aligned}
A &= \frac{1}{K}\sum_{i=1}^K P_{K,i},\qquad
I = \frac{1}{K}\sum_{i=1}^K P_{i,i},\\
G &= \frac{1}{K}\sum_{i=1}^K (P_{i,i}-P_{i-1,i}),\\
\operatorname{BWT} &= \frac{1}{K-1}\sum_{i=1}^{K-1}(P_{K,i}-P_{i,i}),\\
\operatorname{FWT} &= \frac{1}{K-1}\sum_{i=2}^{K}(P_{i-1,i}-P_{0,i}).
\end{aligned}
$$

净习得、BWT 与 FWT 均以百分点计。分析最终分差时，$A=I+(K-1)\operatorname{BWT}/K$ 将即时分数与后续变化的贡献对应到同一量纲。结果中的差值由未四舍五入的分数计算。 [任务评分](looplora/scoring.py) · [CRG 校验器](looplora/crg_scoring.py) · [阶段指标](looplora/metrics.py)

为定位旧任务表现发生变化的阶段，我们将 BWT 写为各阶段贡献 $C_k=\sum_{i<k}(P_{k,i}-P_{k-1,i})/(K-1)$ 之和。图中分别累计各旧任务在相邻阶段的正、负分数变化。 [两底座的逐阶段分解图](experiments/trace-native-ce-seed11/report/stage-transfer.md)

### 4.4 Ouro-1.4B 主结果

两套基准都只在第 4 轮计算任务交叉熵。Ouro 在每套基准上各有 12 条持续学习主实验轨迹。TRACE 在 96 个阶段检查点上合计评测 748,224 条输入。CRG 在 120 个阶段检查点上合计评测 480,000 条输入。 [八种基线及秩 32 对照的指标与资源](experiments/trace-native-ce-seed11/report/comparison.md) · [TRACE 末轮监督的复现设置](experiments/trace-native-ce-seed11/README.md)

#### TRACE 官方顺序 1

可从[结果索引](docs/README.md#主结果与阶段矩阵)逐项查阅每个训练阶段在全部任务上的得分。

<!-- results ouro-trace -->

| 方法 | 最终 OP | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 42.09 | 57.80 | +34.27 | -17.95 | +15.61 |
| O-LoRA | 52.23 | 56.74 | +33.91 | -5.15 | +14.81 |
| SD-LoRA | 20.82 | 57.71 | +35.66 | -42.16 | +13.92 |
| InfLoRA | 56.03 | 56.06 | +40.28 | -0.03 | +6.76 |
| HiDe-Prompt | 49.99 | 50.72 | +29.57 | -0.83 | +12.89 |
| CODA-Prompt | 29.73 | 48.64 | +34.27 | -21.62 | +5.15 |
| Final Fisher，秩 8 | 56.85 | 57.86 | +33.55 | -1.16 | +16.51 |
| Multi-depth Fisher，秩 8 | 56.73 | 56.48 | +34.46 | +0.29 | +13.88 |
| Multi-depth Fisher，秩 32 | 57.91 | 58.30 | +36.20 | -0.45 | +13.98 |
| Ours | 42.57 | 43.36 | +31.02 | -0.90 | +2.82 |
| Ours + LoRA | 36.16 | 58.26 | +34.35 | -25.26 | +16.04 |
| Ours + InfLoRA | 55.98 | 56.42 | +35.59 | -0.50 | +12.53 |
| LoRA + mixed training（离线） | 57.12 | — | — | — | — |

在这一顺序与种子上，秩 8 Multi-depth Fisher 的最终 OP 比 InfLoRA 高 0.70 个百分点。即时分差和后续阶段的任务保持分别贡献 0.42 和 0.28 个百分点。 [Multi-depth Fisher 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) · [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/inflora.md)

秩 32 Multi-depth Fisher 比秩 8 的最终 OP 高 1.18 个百分点，即时分数高 1.82 个百分点，BWT 低 0.73 个百分点。 [秩 32 Multi-depth Fisher 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank32.md)

顺序 LoRA 在四项整串匹配任务上去除预测与参考的首尾空白后，最终 OP 为 46.24，BWT 为 -13.21 个百分点。 [LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/lora.md)

严格计分下，O-LoRA 的即时分数比顺序 LoRA 低 1.05 个百分点，BWT 提高 12.80 个百分点。两种计分下，O-LoRA 的最终 OP 均为 52.23，BWT 均为 -5.15 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/o-lora.md)

SD-LoRA 学完 20Minuten 后，前七项任务的均分由 52.78 降至 18.14。去除首尾空白后，八项任务的最终 OP 为 30.31，BWT 为 -31.31 个百分点。同一阶段中，七个历史方向逐位一致，合计历史增量的 Frobenius 范数由 11.47 降至 4.37。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md) · [训练检查点核验](docs/studies/spectral-looplora/sd-lora-audit.md#原生第四轮监督重跑)

HiDe-Prompt 在最后阶段为 7,794 条测试样本中的 7,764 条选中了对应任务的提示，样本准确率为 99.62%。与 HiDe-Prompt 相比，秩 8 Multi-depth Fisher 的最终 OP 高 6.74 个百分点，其中即时分数相差 5.76 个百分点，后续变化贡献 0.98 个百分点。 [HiDe-Prompt 完整矩阵与任务路由](experiments/trace-native-ce-seed11/report/ouro-trace/hide-prompt.md)

CODA-Prompt 学完第三项任务 MeetingBank 后，C-STANCE 上输出单个合法选项的比例从 99.65% 降至 0.10%，FOMC 从 100% 降至 0.81%。这里先去掉首尾空白，再检查输出是否恰为 A、B 或 C。末阶段这两项任务的严格得分均为零，去掉首尾空白后的得分分别为 0 和 10.28。八项任务的最终 OP 从 29.73 变为 31.17，BWT 从 -21.62 变为 -19.97 个百分点。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/coda-prompt.md) · [输出格式复算](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

#### CRG Algorithmic

<!-- results ouro-crg -->

| 方法 | 最终 pass@1 | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 26.775 | 45.500 | +39.400 | -20.806 | +6.778 |
| O-LoRA | 24.300 | 46.225 | +40.125 | -24.361 | +6.778 |
| SD-LoRA | 23.550 | 39.525 | +33.250 | -17.750 | +6.972 |
| InfLoRA | 43.600 | 43.925 | +35.975 | -0.361 | +8.833 |
| HiDe-Prompt | 25.950 | 26.850 | +26.850 | -1.000 | +0.000 |
| CODA-Prompt | 10.175 | 27.200 | +20.425 | -18.917 | +7.528 |
| Final Fisher，秩 8 | 44.725 | 45.875 | +37.450 | -1.278 | +9.361 |
| Multi-depth Fisher，秩 8 | 48.300 | 48.250 | +39.425 | +0.056 | +9.806 |
| Multi-depth Fisher，秩 32 | 50.000 | 50.250 | +41.825 | -0.278 | +9.361 |
| Ours | 18.275 | 18.600 | +18.175 | -0.361 | +0.472 |
| Ours + LoRA | 31.600 | 49.900 | +43.250 | -20.333 | +7.389 |
| Ours + InfLoRA | 45.275 | 44.925 | +39.175 | +0.389 | +6.389 |
| LoRA + mixed training（离线） | 46.725 | — | — | — | — |

CRG 上，秩 8 和秩 32 Multi-depth Fisher 与 InfLoRA 的最终 pass@1 分差分别为 +4.700 和 +6.400 个百分点，即时分差分别为 +4.325 和 +6.325 个百分点。秩 8 Multi-depth Fisher 在 `ab` 和 `binary_alternation` 上相对 InfLoRA 的分差分别为 +35.50 和 +15.25 个百分点。 [12 种配置的阶段矩阵](docs/README.md#主结果与阶段矩阵)

前九个任务共 3,600 道题。秩 8 Multi-depth Fisher 即时答对 1,581 道，其中 52 道在最终阶段答错，另有 54 道从错变对。InfLoRA 即时答对 1,550 道，其中 29 道在最终阶段答错，另有 16 道从错变对。 [CRG 逐题比较](experiments/trace-native-ce-seed11/report/crg-pairs.md)

### 4.5 Ouro 上秩 8 的机制消融

四组配置均在第 4 轮计算任务交叉熵，每项任务单独增加一个秩 8 分支。启用正则时，当前任务的 Fisher 在该任务训练结束后标定，从下一项任务起参与历史约束。表中列出每个标定批次的探针观测次数。 两种秩 8 基线沿用表 1 的检查点，另两组为无 Fisher 和 Fisher(2,4)。

| 配置 | $\lambda$ | 第 2 轮 | 第 3 轮 | 第 4 轮 | 每批累计循环次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-depth Fisher（2,3,4） | 0.1 | 2 | 2 | 2 | 18 |
| 无 Fisher | 0 | 0 | 0 | 0 | 0 |
| Final Fisher（4） | 0.1 | 0 | 0 | 6 | 24 |
| Fisher(2,4) | 0.1 | 3 | 0 | 3 | 18 |

[表 2](#表-2-两个底座上秩-8-的-fisher-标定读出)列出四组配置的最终分数与 BWT。

在 TRACE 上，Fisher(2,3,4) 减去 Fisher(4) 的即时分差为 −1.383 个百分点，后续变化项为 +1.264 个百分点，最终 OP 分差为 −0.118 个百分点。NumGLUE-cm 共 81 题，Fisher(4) 的即时和最终答对数分别为 45 和 39，Fisher(2,3,4) 均为 37。 [末轮 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md)

在 TRACE 上，Fisher(2,4) 减去 Fisher(2,3,4) 的最终 OP 分差为 +1.545 个百分点。NumGLUE-cm 上，两个配置的最终答对数分别为 50 / 81 和 37 / 81。按八项任务等权计算，NumGLUE-cm 对应的分差为 +2.006 个百分点，另七项合计 −0.461 个百分点。 [两读出 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/fisher24.md)

在 TRACE 上，三读出 Multi-depth Fisher 与无 Fisher 的首阶段 LoRA 参数和 7,794 条测试生成完全一致。加入 Fisher 后，平均即时分数低 1.94 个百分点，旧任务后续变化的贡献高 30.20 个百分点，最终 OP 高 28.26 个百分点。 [无 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/without-fisher.md)

学完 20Minuten 后，无 Fisher 在四项整串匹配任务上以换行结尾的预测从 0 条增至 2,297 条，共 2,902 条。去掉预测与参考的首尾空白后，无 Fisher 的最终 OP 从 28.47 变为 49.35，BWT 从 −34.22 变为 −10.37 个百分点。三读出版本的两项分数均未变化，去除首尾空白后的最终分差为 7.38 个百分点。 [计分敏感性](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

秩 8 下，三读出 Multi-depth Fisher 相对无 Fisher 在 CRG 上的最终分差为 19.13 个百分点。按第 4.3 节的分解，后续阶段的分数变化贡献 17.43 个百分点。以 CRG 的 binary_matrix 为例，无 Fisher 从学完该任务时的 96.75% 降至最后阶段的 16.75%，Multi-depth Fisher 从 94.00% 变为 91.25%。

在 CRG 上，Fisher(2,4) 的最终分数比 Fisher(4) 高 4.225 个百分点，比 Fisher(2,3,4) 高 0.650 个百分点。 [CRG 消融指标与耗时](experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic) · [CRG 对照矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

### 4.6 Inkling 2 Mini Base 跨底座比较

Inkling 2 Mini Base 在第 6 至 17 层之间执行原生三轮循环，层号从 0 开始。前六层和末六层各执行一次。两种 Fisher 基线、其余四个顺序低秩基线和离线混合 LoRA 均适配循环核的 24 个 Q/V 投影，两个提示基线使用 32 个连续输入位置。Final Fisher 在第 3 轮做六次探针观测。Multi-depth Fisher 等权标定第 2、3 轮，每批各三组探针观测，摘要秩、探针宽度和历史强度沿用 Ouro 配方。每个读出经过底座的末六层和词表头。 [模型配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/blob/b733a3f3232b24bf3f8015d80ca16705d972d40a/config.json)

本节的 24 条持续学习主实验轨迹、4 条额外的秩 8 标定读出对照轨迹和两条离线混合训练轨迹采用同一冻结 Inkling 快照作为起点，使用第 4.1 节的样本划分、训练种子 11、有效训练批量 16 和逐任务生成上限。监督 token 由各底座的原生 tokenizer 编码，并在同一底座的各方法之间对齐。Inkling 训练采用官方专家权重的 BF16 反量化值，评测加载发布时的 NVFP4 与 MXFP8 打包权重。所有方法在 vLLM 中按输入长度稳定排序，每批至多提交 64 条请求。 [末轮监督配方](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg) · [冻结权重和训练一致性检查](experiments/trace-native-ce-seed11/inkling-storage.md)

本节两个基准合计 252 个持续学习阶段，其中 216 个属于主实验，36 个属于额外的标定读出对照。§4.10 另有 54 个 Inkling 训练阶段。两组实验均只在末轮监督。TRACE 上 12 种主实验配置各完成 2,220 次主监督更新，监督 2,049,440 个目标 token。CRG 上各完成 3,000 次主监督更新，监督 859,530 个目标 token。三种 Fisher 主表配置均使用 TRACE 独立标定集上的 53,038 个目标位置和 CRG 训练集上的 23,192 个目标位置来估计 Fisher。12 种主实验配置在 TRACE 和 CRG 上分别生成并核验了 748,224 和 480,000 条阶段预测。 [统一监督的复现设置](experiments/trace-native-ce-seed11/README.md) · [CRG 真权重预检](experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json) · [TRACE 分阶段训练统计](experiments/trace-native-ce-seed11/report/efficiency.md#inkling-trace-的两种秩与训练耗时)

#### Inkling 在 TRACE 官方顺序 1 上的结果

<!-- results inkling-trace -->

| 方法 | 最终 OP | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 22.89 | 65.32 | +39.19 | -48.50 | +17.92 |
| O-LoRA | 60.42 | 64.86 | +43.37 | -5.08 | +12.61 |
| SD-LoRA | 20.67 | 63.61 | +47.62 | -49.08 | +6.34 |
| InfLoRA | 64.24 | 64.00 | +47.22 | +0.28 | +7.23 |
| HiDe-Prompt | 52.63 | 57.57 | +30.15 | -5.65 | +19.39 |
| CODA-Prompt | 29.19 | 62.40 | +45.61 | -37.96 | +7.25 |
| Final Fisher，秩 8 | 65.88 | 66.14 | +48.50 | -0.30 | +8.22 |
| Multi-depth Fisher，秩 8 | 65.58 | 65.44 | +48.93 | +0.16 | +6.93 |
| Multi-depth Fisher，秩 32 | 66.50 | 66.34 | +49.13 | +0.19 | +7.71 |
| Ours | 30.32 | 30.73 | +19.97 | -0.47 | +0.34 |
| Ours + LoRA | 25.85 | 65.38 | +36.80 | -45.18 | +20.72 |
| Ours + InfLoRA | 63.59 | 63.47 | +47.24 | +0.13 | +6.60 |
| LoRA + mixed training（离线） | 64.07 | — | — | — | — |

顺序 LoRA 在严格匹配下的最终 OP 为 22.89，BWT 为 -48.50 个百分点。学完最后一个任务 20Minuten 后，四个整串匹配任务中有 2,850 / 2,902 条生成以换行结尾，前一阶段为 0 条。去除这四项任务预测与参考的首尾空白后，最终 OP 为 53.90，BWT 为 -13.06 个百分点。 [完整阶段矩阵和逐任务计数](experiments/trace-native-ce-seed11/report/inkling-trace/lora.md)

秩 8 Multi-depth Fisher 的最终 OP 在两种计分下均为 65.58，BWT 均为 +0.16 个百分点。去除首尾空白后，它比顺序 LoRA 的即时分数高 0.12 个百分点，最终分数高 11.68 个百分点。其中 11.56 个百分点来自旧任务在后续训练中的分数变化。 [秩 8 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) · [计分敏感性分析](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

O-LoRA 与秩 8 Multi-depth Fisher 都为每项任务增加可训练的输入和输出因子，各更新 835,584 个参数。Multi-depth Fisher 的最终分数高 5.16 个百分点，即时分差贡献 0.58，后续训练中的变化贡献 4.58。O-LoRA 在 Py150 和 MeetingBank 上从即时到最终分别下降 12.85 和 11.21 个百分点，Multi-depth Fisher 分别上升 0.27 和 0.03 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/o-lora.md)

SD-LoRA 学完 20Minuten 后，ScienceQA 的得分从 88.45 变为 0，NumGLUE-cm 从 69.14 变为 8.64，NumGLUE-ds 从 66.46 变为 0.31。去掉四项整串匹配任务预测与参考的首尾空白后，最终 OP 从 20.67 变为 26.74，BWT 从 −49.08 变为 −42.14 个百分点。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/sd-lora.md) · [两种计分的复算](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

HiDe-Prompt 在末阶段为 7,794 个样本中的 7,751 个选中对应任务的提示，按样本计算的准确率为 99.45%，按任务等权为 98.38%。43 次任务选择错误中有 37 次来自 NumGLUE-ds。ScienceQA 的 2,000 个样本在末阶段均选中对应提示，该任务的即时分数和最终分数分别为 81.70 和 54.95。 [HiDe-Prompt 完整矩阵与路由统计](experiments/trace-native-ce-seed11/report/inkling-trace/hide-prompt.md)

CODA-Prompt 学完第 4 项任务 Py150 后，C-STANCE 上仅输出单个合法选项的比例从 99.90% 变为 8.35%，FOMC 从 92.54% 变为 0.60%。最后阶段这两个比例分别为 52.90% 和 5.04%。去掉四项整串匹配任务预测与参考的首尾空白后，最终 OP 从 29.19 变为 29.47。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/coda-prompt.md) · [逐阶段的合法选项输出率](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

相比同秩 InfLoRA，秩 8 Multi-depth Fisher 在八个任务中有七个最终分数更高，Py150 低 0.10 个百分点。最终 OP 高 1.34 个百分点，其中即时分数贡献 +1.45 个百分点，旧任务的后续变化贡献 −0.11 个百分点。NumGLUE-cm、C-STANCE 和 NumGLUE-ds 的即时分差分别为 +4.94、+2.95 和 +2.46 个百分点。两种方法的最终 OP 与 BWT 均不受去除首尾空白影响。 [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/inflora.md) · [逐阶段变化](experiments/trace-native-ce-seed11/report/stage-transfer.md#trace)

将 Multi-depth Fisher 的秩从 8 提升到 32，最终 OP 从 65.58 升至 66.50，即时分数提高 0.89 个百分点。最终分数在四项任务上升、四项下降。NumGLUE-cm 有 81 个样本，两个版本分别答对 60 和 65 题。由于 OP 对任务等权，这五题的差距对总体分数贡献了 0.77 个百分点。 [秩 32 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank32.md)

学完 C-STANCE、尚未学习 FOMC 时，秩 8 Multi-depth Fisher 和 InfLoRA 各自的 496 条 FOMC 输出均以空格开头，严格得分均为 0。去除首尾空白后分别答对 277 和 311 题。学完 FOMC 后，两者的输出均不再以空格开头，分别答对 340 和 337 题。 [两种计分下的即时分数、净习得和 FWT](experiments/trace-native-ce-seed11/report/trace-whitespace.md#学习前的输出格式影响净习得和前向迁移)

#### Inkling 在 CRG Algorithmic 上的结果

每种方法合计执行 3,000 次主监督更新，监督 859,530 个目标 token。最终 pass@1 每变化 0.025 个百分点，对应 4,000 道题中答对题数相差一道。

<!-- results inkling-crg -->

| 方法 | 最终 pass@1 | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 30.625 | 48.275 | +37.900 | -19.611 | +11.528 |
| O-LoRA | 35.850 | 44.150 | +34.925 | -9.222 | +10.250 |
| SD-LoRA | 27.250 | 41.275 | +35.600 | -15.583 | +6.306 |
| InfLoRA | 47.925 | 48.050 | +39.275 | -0.139 | +9.750 |
| HiDe-Prompt | 33.800 | 34.950 | +27.225 | -1.278 | +8.583 |
| CODA-Prompt | 9.075 | 21.375 | +14.875 | -13.667 | +7.222 |
| Final Fisher，秩 8 | 47.800 | 47.850 | +38.850 | -0.056 | +10.000 |
| Multi-depth Fisher，秩 8 | 47.850 | 48.175 | +38.175 | -0.361 | +11.111 |
| Multi-depth Fisher，秩 32 | 48.575 | 48.325 | +38.500 | +0.278 | +10.917 |
| Ours | 16.050 | 16.150 | +8.775 | -0.111 | +8.194 |
| Ours + LoRA | 28.750 | 46.950 | +37.050 | -20.222 | +11.000 |
| Ours + InfLoRA | 48.325 | 48.225 | +38.275 | +0.111 | +11.056 |
| LoRA + mixed training（离线） | 47.000 | — | — | — | — |

顺序 LoRA 和秩 8 Multi-depth Fisher 的即时分数分别为 48.275 和 48.175。两者最终分数分别为 30.625 和 47.850。在前九项任务中，顺序 LoRA 有 849 道题从对变错，143 道从错变对。在 `binary_matrix` 的 400 道题中，它刚学完时答对 375 道，最后答对 30 道。 [顺序 LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/lora.md)

O-LoRA 和秩 8 Multi-depth Fisher 每阶段各训练 835,584 个参数。Multi-depth Fisher 减去 O-LoRA 的即时分差为 +4.025 个百分点，旧任务后续变化项为 +7.975 个百分点，最终分差为 +12.000 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/o-lora.md)

SD-LoRA 在前九项任务的 3,600 道题中，有 650 道从学完该任务时答对变为最终答错，89 道从错变对。学习 `ab` 前后，前九项任务的方向保持不变，合计历史增量的 Frobenius 范数从 6.78 变为 5.94。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/sd-lora.md) · [两个底座的历史增量核验](docs/studies/spectral-looplora/sd-lora-audit.md#两个底座的历史增量)

HiDe-Prompt 在末阶段选对任务提示的样本数为 3,950 / 4,000，答对题数为 1,352 / 4,000。最后一项任务 `ab` 共 400 道题，其中 351 道选中对应提示，55 道答对。 [HiDe-Prompt 完整矩阵与路由统计](experiments/trace-native-ce-seed11/report/inkling-crg/hide-prompt.md)

CODA-Prompt 在前九项任务中有 637 道题从对变错，145 道从错变对。`rotate_matrix` 的即时分数和最终分数分别为 53.50 和 12.75，`string_manipulation` 分别为 41.00 和 0.25。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/coda-prompt.md) · [逐题计数](experiments/trace-native-ce-seed11/report/crg-pairs.md)

与同秩 InfLoRA 相比，秩 8 Multi-depth Fisher 的即时分数高 0.125 个百分点，最终分数低 0.075 个百分点，对应 4,000 道题中少答对 3 道。Multi-depth Fisher 在 `ab` 上高 12.25 个百分点，InfLoRA 在 `binary_alternation`、`binary_matrix` 和 `jugs` 上分别高 5.75、3.00 和 3.00 个百分点。 [Multi-depth Fisher 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) · [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/inflora.md)

秩 8 Multi-depth Fisher 与 InfLoRA 在 341 道题上的对错不同，其中 169 道仅 Multi-depth Fisher 答对，172 道仅 InfLoRA 答对。前九个任务从学完该任务到最终阶段，Multi-depth Fisher 有 50 道题从对变错、37 道从错变对，InfLoRA 分别为 26 道和 21 道。 [逐题计数与复算](experiments/trace-native-ce-seed11/report/crg-pairs.md)

秩 32 Multi-depth Fisher 的最终 pass@1 为 48.575%，比秩 8 Multi-depth Fisher 高 0.725 个百分点，比秩 8 InfLoRA 高 0.650 个百分点。相对 InfLoRA，最后一项任务 `ab` 多答对 58 道，前九项任务合计少答对 32 道。秩 32 Multi-depth Fisher 在前九项任务上有 39 道题从对变错、49 道从错变对，因而 BWT 为 +0.278 个百分点。 [秩 32 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank32.md) · [逐任务配对](experiments/trace-native-ce-seed11/report/crg-pairs.json)

#### Inkling 秩 8 的机制消融

Inkling 的原生末轮为第 3 轮。消融覆盖 $\{2,3\}$ 的四个子集。保留每任务新增秩 8 分支和第 3 轮交叉熵，改变历史正则的标定读出。启用 Fisher 时，每个标定批次共做六次观测。Fisher(2,3) 每轮各三次，Fisher(3) 或 Fisher(2) 将六次观测分配给单一读出。三组每批分别累计执行 15、18、12 轮循环。无 Fisher 组跳过标定，历史强度设为零。 [实验协议](experiments/inkling-fisher-ablation-seed11/README.md)

[表 2](#表-2-两个底座上秩-8-的-fisher-标定读出)中，Multi-depth Fisher 和 Final Fisher 复用表 1 的秩 8 检查点。归档时，Final Fisher、无 Fisher 与 Fisher(2) 在两套任务流上各自训练，六条轨迹中两条计入主表，四条计作额外对照。六条轨迹合计 54 个阶段、15,660 次主监督更新、492 个阶段与任务组合和 307,056 条测试生成。每条轨迹的主监督更新次数和目标 token 数与该任务流的主实验一致。四组秩 8 配置均沿用评测配置中的 `eval_seed=3417`，解码方式为贪心。 [逐阶段矩阵](docs/README.md#inkling-秩-8-消融)

TRACE 上，Fisher(2,3) 相对 Fisher(3) 的即时分数差为 −0.699 个百分点，BWT 差为 +0.452 个百分点，最终 OP 差为 −0.304 个百分点。相对 Fisher(2)，三项分差依次为 −0.762、+1.365 和 +0.432 个百分点。

TRACE 无 Fisher 组学完最后一项 20Minuten 后，四项整串匹配任务共 2,902 条预测，以换行结尾的数量从 0 增至 2,584。只在这四项任务上去掉预测与参考答案的首尾空白，额外匹配 1,360 条，最终 OP 从 37.50 变为 57.98，BWT 从 −32.73 变为 −9.32 个百分点。Fisher(2,3) 的最终 OP 在两种计分下均为 65.58。主表使用严格计分。 [各阶段的格式与计分记录](experiments/inkling-fisher-ablation-seed11/report/trace-whitespace.json)

CRG 上，Fisher(2,3)、Fisher(3)、Fisher(2) 和无 Fisher 在末阶段分别答对 1,914、1,912、1,877 和 1,299 道题，共 4,000 道。Fisher(2,3) 相对 Fisher(3) 的即时分数差为 +0.325 个百分点，旧任务后续变化的贡献为 −0.275 个百分点，最终 pass@1 差为 +0.050 个百分点。相对无 Fisher，Fisher(2,3) 的最终 pass@1 高 15.375 个百分点，其中即时分差为 +3.425 个百分点，旧任务后续变化的贡献为 +11.950 个百分点。

### 4.7 Fisher 基线的分差分解

按 §4.3，将最终分差 $\Delta A$ 分为即时分差 $\Delta I$ 和旧任务后续变化的贡献 $\Delta C=(K-1)\Delta\mathrm{BWT}/K$。三项均以百分点计，由未舍入的分数独立计算。

下表固定秩 8。前三列分差取 Multi-depth Fisher 减 Final Fisher，后三列取 Final Fisher 减 InfLoRA。

| 底座与基准 | 多读出 − 末轮 ΔA | ΔI | ΔC | 末轮 − InfLoRA ΔA | ΔI | ΔC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | −0.118 | −1.383 | +1.264 | +0.816 | +1.804 | −0.988 |
| Ouro CRG | +3.575 | +2.375 | +1.200 | +1.125 | +1.950 | −0.825 |
| Inkling TRACE | −0.304 | −0.699 | +0.396 | +1.642 | +2.147 | −0.505 |
| Inkling CRG | +0.050 | +0.325 | −0.275 | −0.125 | −0.200 | +0.075 |

下表分别以秩 8 和秩 32 的 Multi-depth Fisher 减去左列的顺序训练基线。

| 基线 | 底座与基准 | 秩 8 ΔA | 秩 8 ΔI | 秩 8 ΔC | 秩 32 ΔA | 秩 32 ΔI | 秩 32 ΔC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | Ouro TRACE | +14.642 | −1.316 | +15.958 | +15.823 | +0.508 | +15.315 |
| LoRA | Ouro CRG | +21.525 | +2.750 | +18.775 | +23.225 | +4.750 | +18.475 |
| LoRA | Inkling TRACE | +42.692 | +0.121 | +42.571 | +43.612 | +1.013 | +42.598 |
| LoRA | Inkling CRG | +17.225 | −0.100 | +17.325 | +17.950 | +0.050 | +17.900 |
| O-LoRA | Ouro TRACE | +4.496 | −0.264 | +4.761 | +5.677 | +1.559 | +4.118 |
| O-LoRA | Ouro CRG | +24.000 | +2.025 | +21.975 | +25.700 | +4.025 | +21.675 |
| O-LoRA | Inkling TRACE | +5.159 | +0.580 | +4.579 | +6.078 | +1.472 | +4.606 |
| O-LoRA | Inkling CRG | +12.000 | +4.025 | +7.975 | +12.725 | +4.175 | +8.550 |
| SD-LoRA | Ouro TRACE | +35.908 | −1.230 | +37.138 | +37.089 | +0.594 | +36.495 |
| SD-LoRA | Ouro CRG | +24.750 | +8.725 | +16.025 | +26.450 | +10.725 | +15.725 |
| SD-LoRA | Inkling TRACE | +44.913 | +1.831 | +43.082 | +45.833 | +2.723 | +43.110 |
| SD-LoRA | Inkling CRG | +20.600 | +6.900 | +13.700 | +21.325 | +7.050 | +14.275 |
| InfLoRA | Ouro TRACE | +0.697 | +0.421 | +0.277 | +1.878 | +2.245 | −0.366 |
| InfLoRA | Ouro CRG | +4.700 | +4.325 | +0.375 | +6.400 | +6.325 | +0.075 |
| InfLoRA | Inkling TRACE | +1.338 | +1.448 | −0.109 | +2.258 | +2.340 | −0.082 |
| InfLoRA | Inkling CRG | −0.075 | +0.125 | −0.200 | +0.650 | +0.275 | +0.375 |
| HiDe-Prompt | Ouro TRACE | +6.741 | +5.763 | +0.978 | +7.922 | +7.586 | +0.335 |
| HiDe-Prompt | Ouro CRG | +22.350 | +21.400 | +0.950 | +24.050 | +23.400 | +0.650 |
| HiDe-Prompt | Inkling TRACE | +12.953 | +7.875 | +5.078 | +13.873 | +8.767 | +5.105 |
| HiDe-Prompt | Inkling CRG | +14.050 | +13.225 | +0.825 | +14.775 | +13.375 | +1.400 |
| CODA-Prompt | Ouro TRACE | +27.002 | +7.835 | +19.167 | +28.183 | +9.658 | +18.524 |
| CODA-Prompt | Ouro CRG | +38.125 | +21.050 | +17.075 | +39.825 | +23.050 | +16.775 |
| CODA-Prompt | Inkling TRACE | +36.390 | +3.041 | +33.348 | +37.309 | +3.934 | +33.375 |
| CODA-Prompt | Inkling CRG | +38.775 | +26.800 | +11.975 | +39.500 | +26.950 | +12.550 |

按任务分数计算时，各任务权重为 $1/K$。 [逐任务矩阵](docs/README.md#主结果与阶段矩阵) · [各阶段的影响](experiments/trace-native-ce-seed11/report/stage-transfer.md)

InfLoRA 固定输入因子，两种 Fisher 基线同时学习输入、输出因子。按单任务秩 8 计算，Ouro 上 InfLoRA 和任一 Fisher 基线每阶段分别训练 786,432 和 1,572,864 个参数，Inkling 上分别训练 393,216 和 835,584 个参数。

若要在最后一项任务后继续学习，需保留适配器及其历史状态。两种秩 8 Fisher 基线的状态大小相同。在 TRACE 上，每种 Fisher 基线在 Ouro 和 Inkling 上分别占 120.0 和 66.0 MiB，InfLoRA 分别占 108.4 和 55.1 MiB。在 CRG 上，两种 Fisher 基线各占 150.0 和 82.5 MiB，InfLoRA 分别占 233.1 和 106.4 MiB。该统计包含历史摘要，排除底座与文件元数据。推理时这三种方法都可以将更新合并到冻结投影。

### 4.8 普通 LoRA 的离线混合训练

混合训练和顺序训练的普通 LoRA 全程各使用一组秩 8 因子。两种 Fisher 基线的秩按单任务计算，推理时合并所有已学分支。五种配置在同一底座和基准上使用相同的主监督样本、目标 token 数和优化步数。下表用混合训练的最终分数减去对照方法的最终分数，单位为百分点，各列在舍入前计算。 [最后一步逐任务分差](experiments/mixed-lora-seed11/report/comparison.md)

| 底座与基准 | 混合 − 顺序 LoRA | 混合 − Final Fisher 秩 8 | 混合 − Multi-depth Fisher 秩 8 | 混合 − Multi-depth Fisher 秩 32 |
| --- | ---: | ---: | ---: | ---: |
| Ouro TRACE | +15.03 | +0.27 | +0.38 | -0.80 |
| Ouro CRG | +19.950 | +2.000 | -1.575 | -3.275 |
| Inkling TRACE | +41.18 | -1.82 | -1.51 | -2.43 |
| Inkling CRG | +16.375 | -0.800 | -0.850 | -1.575 |

混合训练的两个 TRACE 运行各评测 8 个检查点，两个 CRG 运行各评测 10 个，共 36 个检查点、328 个逐任务分数、204,704 条生成记录。图中第 0 步为冻结底座，每个点均为全部测试任务的宏平均，包括顺序训练尚未学习的任务。横轴按累计优化步数对齐，各检查点已经接触的训练任务和监督 token 组成可以不同。 [四张完整矩阵](docs/README.md#离线混合训练)

![混合与顺序 LoRA 及两种 Fisher 基线的全测试集分数随优化步数的变化](experiments/mixed-lora-seed11/report/performance-by-step.svg)

两种训练均按有效批中的答案 token 数归一化交叉熵。在 Ouro TRACE 中，ScienceQA 和 FOMC 各使用 5,000 条次样本。顺序 LoRA 中两项各占 14.19% 的优化步。混合训练中，两项在每步监督 token 中的占比对所有步取平均后分别为 47.58% 和 0.48%。该占比描述交叉熵的归一化权重。 [两套底座上的逐任务监督量](experiments/mixed-lora-seed11/report/supervision.md)

在相同主监督预算下，批内样本长度分布随分组改变。计入提示、答案和填充后，混合训练处理的 token 数在 Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 上分别为顺序 LoRA 的 1.640、1.950、1.157、1.303 倍。 [有效批和微批统计](experiments/mixed-lora-seed11/report/supervision.md#有效批和微批)

#### 固定预算下的即时成绩与后续变化

沿用 §4.13 的记号。$M$ 为混合终点，$A$ 为在一条顺序轨迹内各项刚学完的分数均值，$P$ 为顺序终点，$F=A-P$。末任务计入均分，后续变化为零。下表的两组均全程更新同一对秩 8 因子，使用种子 11、测试集和主表原始解码。TRACE 为 35.235k、CRG 为 48k 次监督样本暴露。$A$ 没有跨预算选取最高点。

| 底座和基准 | 混合 M | 即时 A | 顺序最终 P | M − A | 净遗忘 F | M − P |
|---|---:|---:|---:|---:|---:|---:|
| Ouro TRACE | 57.115 | 57.795 | 42.089 | −0.680 | 15.707 | 15.027 |
| Ouro CRG | 46.725 | 45.500 | 26.775 | +1.225 | 18.725 | 19.950 |
| Inkling TRACE | 64.069 | 65.323 | 22.888 | −1.255 | 42.435 | 41.180 |
| Inkling CRG | 47.000 | 48.275 | 30.625 | −1.275 | 17.650 | 16.375 |

Ouro 和 Inkling 的 TRACE 在四项整串匹配任务中去掉输出两端的空白，$F$ 分别为 11.557、11.425。混合终点没有变化。两组 CRG 逐题丢分和得分分别为 20.850 与 2.125、21.225 与 3.575。

**每任务增加同秩分支的对照。** 对照两边均在每个阶段新增一对秩 8 因子，已学分支冻结。下表为 Multi-depth Fisher 减无 Fisher。记 $U_i=R_{i-1,i}$ 为该项训练开始前的分数，$U$ 表示任务均分。首项采用相同的冻结底座。段内增益为 $A-U$。每项按截断后的提示 token 分簇，配对重抽 2,000 次。区间为固定轨迹的 95% 分位区间。

| 底座和基准 | Δ开训前 | Δ段内增益 | Δ即时 A | Δ净遗忘 F | Δ最终 P |
|---|---:|---:|---:|---:|---:|
| Ouro TRACE | −0.521 | −1.417 [−2.820, −0.110] | −1.937 [−3.206, −0.748] | −30.196 | +28.258 |
| Ouro CRG | +1.250 | +0.450 [−0.600, +1.500] | +1.700 [+0.850, +2.575] | −17.425 | +19.125 |
| Inkling TRACE | −9.219 | +8.527 [+7.130, +9.895] | −0.692 [−1.828, +0.303] | −28.774 | +28.082 |
| Inkling CRG | +3.075 | +0.350 [−0.900, +1.575] | +3.425 [+2.525, +4.325] | −11.950 | +15.375 |

两条轨迹的首阶段 LoRA 因子相同。第二项的即时差在 Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 上分别为 −2.22 [−4.84, +0.40]、+2.50 [−2.00, +7.26]、−0.20 [−3.23, +2.82]、−2.25 [−5.75, +1.25]。之后各段从各自的历史权重继续。

TRACE 的 NumGLUE-cm 对两底座的即时差分别贡献 −1.235、−0.772 分。去除此列后，其余七项均值之差为 −0.803、+0.091。CRG 的末任务 ab 分别贡献 +1.675、+2.925 分，去除此列后其余九项之差为 +0.028、+0.556。上述任务是在查看结果后选出的。

[四组设置的逐项表](experiments/long_training_retention/report/learning-gaps/README.md) · [同结构对照图](experiments/long_training_retention/report/learning-gaps/same-structure.png) · [逐任务贡献与区间](experiments/long_training_retention/report/learning-gaps/fisher-tasks.csv)

#### 逐题比较混合与顺序训练的终点

对每道题取混合终点 $M$、顺序即时 $A$ 和顺序终点 $P$。按 $[x]_+=\max(0,x)$ 计算两个方向的正差。混合侧可按即时分拆成

$$
[M-P]_+=[M-\max(A,P)]_+ + [\min(M,A)-P]_+.
$$

对二值题，右侧两项均要求混合模型答对、顺序模型最终答错。第一项为顺序模型即时答错，第二项为即时答对。对连续指标，计算相应的分值区间长度。各项先按题平均，再按任务等权。表中最后一列以第二项除以两项之和，方括号为按提示簇配对重抽的 95% 分位区间。顺序侧为 $[P-M]_+$。表中均为种子 11 的普通 LoRA。

| 底座和基准 | 混合领先且顺序即时未得 | 混合领先且顺序随后丢失 | 顺序领先 | 随后丢失占混合领先的比例 |
|---|---:|---:|---:|---:|
| Ouro TRACE | 4.551 | 15.357 | 4.880 | 77.1% [74.1, 79.8] |
| Ouro CRG | 6.450 | 17.025 | 3.525 | 72.5% [70.1, 74.8] |
| Inkling TRACE | 4.555 | 37.654 | 1.028 | 89.2% [87.5, 90.7] |
| Inkling CRG | 3.075 | 18.425 | 5.125 | 85.7% [83.4, 88.0] |

Ouro CRG 共 4,000 题。混合对且顺序错的 939 题中，681 题在顺序模型即时答对，其中 665 题在该任务开始前答错。另有 141 题顺序对且混合错。只计前九项时，混合对且顺序错的题数为 791，顺序模型即时答对其中 681 题，占 86.1%。

对照顺序 LoRA 和 InfLoRA，即时仅前者答对 246 题，仅后者答对 183 题。两者即时均对 1,574 题，去掉末项 ab 后为 1,436 题，最终分别答错 729 题和 20 题。使用同样的每任务新增秩 8 分支，关闭与开启 Multi-depth Fisher 即时均对 1,728 题，去掉 ab 后为 1,468 题，最终分别答错 673 题和 42 题。两组各自取共同答对的题，末项没有后续训练。

[逐题分差图](experiments/long_training_retention/report/learning-gaps/paths.pdf) · [八种答题组合](experiments/long_training_retention/report/learning-gaps/paths.md) · [共同答对题的任务分项](experiments/long_training_retention/report/learning-gaps/binary-by-task.csv)

### 4.9 旧任务上的预测漂移与细化漂移

本节在两个底座和两个基准上，比较表 1 的八种基线和秩 32 的容量对照。三种工作记忆配置未测量本节的预测漂移与细化漂移。每组另含两条秩 8 对照轨迹，分别为无 Fisher 和 Fisher(2,4)（Ouro）或 Fisher(2)（Inkling）。各方法使用 §4.4 至 §4.6 的训练检查点。生成分数取自原有 vLLM 评测，漂移用原生 PyTorch 教师强制前向计算。

对每项旧任务 $i$，固定测试集指令及参考答案前缀，使用任务刚学完的检查点与所有后续检查点，在全词表上计算命题 1 的 $J,M,R$ 以及末轮 $\mathrm{KL}_D$。同一底座的所有方法与消融使用相同的诊断读出，Ouro 取 $\{2,3,4\}$，Inkling 取 $\{2,3\}$，各深度等权。先对题内答案位置平均，再对题平均。主要统计量为 $i<K$ 的 $i\to K$ 漂移按任务等权平均，与 BWT 使用相同的任务和检查点对。各方法用各自的历史预测作为锚点。离线混合训练从起点接触全部任务，缺少逐任务获取时点，单列于 §4.8。 [测量协议与对照](experiments/refinement-drift-seed11/README.md)

#### 九种顺序训练配置的漂移

本节的主实验与标定读出消融合计 44 条轨迹、396 个训练检查点和 1,606 个旧任务与后续阶段的配对。每个底座、每个基准均有 9 条主实验轨迹和 2 条额外的读出对照轨迹。TRACE 的前 7 项任务含 7,594 条测试记录，CRG 的前 9 项含 3,600 条。参考答案按对应任务的生成预算截取。主统计不含另加的 EOS。下表每格为**预测漂移 $M$ / 细化漂移 $R$**，单位为 $10^{-3}$ nat。各底座的读出和词表不同。 [Ouro 全部与 Inkling 八种配置](experiments/refinement-drift-seed11/report/overview.md) · [Inkling 的 Final Fisher 及其余两种对照](experiments/inkling-fisher-ablation-seed11/report/overview.md) · [Multi-depth Fisher 两秩与六基线的 48 组配对比较](experiments/refinement-drift-seed11/report/baselines.md)

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 541.55 / 195.22 | 268.33 / 111.58 | 630.96 / 177.62 | 522.04 / 157.69 |
| O-LoRA | 304.76 / 144.44 | 417.32 / 134.62 | 222.76 / 61.52 | 128.64 / 51.24 |
| SD-LoRA | 718.64 / 210.76 | 220.12 / 144.53 | 983.70 / 317.85 | 364.56 / 128.98 |
| InfLoRA | 8.50 / 5.53 | 4.20 / 1.42 | 13.01 / 4.07 | 10.24 / 2.74 |
| HiDe-Prompt | 122.48 / 37.56 | 252.39 / 337.40 | 434.21 / 158.83 | 541.80 / 181.09 |
| CODA-Prompt | 1220.19 / 351.98 | 592.45 / 243.70 | 449.88 / 158.47 | 697.73 / 215.39 |
| Final Fisher 秩 8 | 18.63 / 14.21 | 11.61 / 5.24 | 17.84 / 6.44 | 18.57 / 4.26 |
| Multi-depth Fisher 秩 8 | 25.59 / 23.94 | 6.97 / 3.56 | 18.33 / 7.07 | 12.64 / 3.05 |
| Multi-depth Fisher 秩 32 | 20.56 / 19.50 | 9.15 / 5.30 | 20.43 / 7.46 | 15.23 / 3.54 |

在 Multi-depth Fisher 的两个秩分别与六种非 Fisher 顺序基线进行的 48 组比较中，$\Delta M$ 和 $\Delta R$ 的符号在每组内相同。相对 LoRA、O-LoRA、SD-LoRA、HiDe-Prompt 和 CODA-Prompt 的 40 组比较中，Multi-depth Fisher 的两项漂移均较低。相对 InfLoRA 的 8 组比较中，两项均较高。末轮 KL 的比较有一处方向不同。在 Inkling CRG 上，秩 8 Multi-depth Fisher 的末轮 KL 为 17.00，InfLoRA 为 18.80。

![所有配置的预测漂移、细化漂移及末轮 KL，横轴为对数刻度](experiments/refinement-drift-seed11/report/readouts.svg)

分别在每一项旧任务上比较，上述六种基线各对应 $2\times2\times(7+9)=64$ 个底座、秩和旧任务组合。对 LoRA、O-LoRA、SD-LoRA 和 CODA-Prompt，Multi-depth Fisher 的 $R$ 各有 64 项较低。对 HiDe-Prompt 和 InfLoRA，分别有 57 项和 6 项较低。这些比较共用训练轨迹。按旧任务逐一剔除时，Ouro TRACE 秩 8 相对 HiDe-Prompt 的 $\Delta R$ 在剔除 FOMC 后从 $-13.62$ 变为 $+0.72$。 [秩 8 逐任务差值](experiments/refinement-drift-seed11/report/baselines-r8.svg) · [秩 32 逐任务差值](experiments/refinement-drift-seed11/report/baselines-r32.svg) · [逐项剔除](experiments/refinement-drift-seed11/report/sensitivity.md)

#### Ouro 上改变 Fisher 标定读出

Ouro 以秩 8 的 Fisher(2,3,4) 减去各行对照，所有配置均在第 2、3、4 轮测量。各列的分布差以 $10^{-3}$ nat 计。对每项旧任务内的测试记录配对重采样 2,000 次，任务等权。方括号为 $\Delta R$ 的 95% 分位区间，只计题目抽样变化，未对多重比较校正。

| 基准 | 减去的对照 | ΔR [95%] | ΔM | Δ末轮 KL | R 较低的旧任务 |
| --- | --- | ---: | ---: | ---: | ---: |
| TRACE | 无 Fisher | -93.94 [-100.89, -86.75] | -261.22 | -526.43 | 6/7 |
| TRACE | Final Fisher（4） | +9.73 [+4.70, +15.63] | +6.96 | +44.45 | 2/7 |
| TRACE | Fisher(2,4) | +15.34 [+10.25, +21.42] | +11.74 | +51.03 | 2/7 |
| CRG | 无 Fisher | -160.74 [-164.02, -157.10] | -266.54 | -475.96 | 9/9 |
| CRG | Final Fisher（4） | -1.67 [-1.88, -1.45] | -4.64 | -0.13 | 7/9 |
| CRG | Fisher(2,4) | +0.82 [+0.56, +1.15] | +1.07 | +2.37 | 1/9 |

相对 Fisher(4)，Fisher(2,3,4) 在 TRACE 和 CRG 上的 BWT 分别高 1.445 和 1.333 个百分点，$\Delta R$ 分别为正和负。在 CRG 上，$R$ 降低的 7 项任务中，有 4 项的末轮 KL 未降低，7 项的 $M$ 均降低。相对 Fisher(2,4)，两个基准上的 $\Delta R$ 均为正。三种标定使用相同的观测次数，增加一个读出也改变其他读出的权重。 [逐读出和逐任务分解](experiments/refinement-drift-seed11/report/overview.md#ouro-的秩-8-机制对照)

在 Ouro TRACE 上，NumGLUE-cm 对 Fisher(2,3,4) 与 Fisher(4) 的 7 项 $R$ 差值之和贡献了 91.5%。去掉该任务后，其他 6 项的平均差值为 $+0.96$。Fisher(2,3,4) 在该任务的 81 条测试记录上有 25 条生成文本发生变化，3 条由对变错，3 条由错变对，习得时与末阶段各答对 37 条。 [逐题变化的任务汇总](experiments/refinement-drift-seed11/report/transitions.csv) · [漂移与遗忘](experiments/refinement-drift-seed11/report/forgetting.svg)

![秩 8 的 Fisher(2,3,4) 与其他标定设置逐任务比较细化漂移](experiments/refinement-drift-seed11/report/tasks.svg)

#### Inkling 上改变 Fisher 标定读出

四组均在第 2、3 轮读出并测量漂移。前三列数值为各组从习得到最终检查点的绝对漂移，单位为 $10^{-3}$ nat。差值取 Fisher(2,3) 减各行对照。区间沿用同一任务内的逐题配对重采样，只反映当前训练种子、顺序和任务下的测试样本变化。最后一列按旧任务计数。 [TRACE 明细](experiments/inkling-fisher-ablation-seed11/report/drift-trace.md) · [CRG 明细](experiments/inkling-fisher-ablation-seed11/report/drift-crg.md) · [按相同提示聚类的区间](experiments/inkling-fisher-ablation-seed11/report/intervals.csv)

<!-- inkling-drift start -->

| 基准 | 标定 | $M$ | $R$ | $\mathrm{KL}_3$ | Multi-depth Fisher 减该组的 $\Delta R$ [95% 区间] | Multi-depth Fisher $R$ 较低 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TRACE | Multi-depth Fisher（2,3） | 18.33 | 7.07 | 28.16 | — | — |
| TRACE | 无 Fisher | 364.12 | 102.54 | 512.47 | -95.47 [-101.93, -89.62] | 7/7 |
| TRACE | Final Fisher（3） | 17.84 | 6.44 | 28.19 | +0.62 [-0.37, +1.72] | 2/7 |
| TRACE | Fisher(2) | 26.64 | 14.50 | 60.43 | -7.44 [-9.15, -5.88] | 6/7 |
| CRG | Multi-depth Fisher（2,3） | 12.64 | 3.05 | 17.00 | — | — |
| CRG | 无 Fisher | 352.91 | 105.81 | 405.09 | -102.75 [-106.75, -98.88] | 9/9 |
| CRG | Final Fisher（3） | 18.57 | 4.26 | 23.37 | -1.21 [-1.50, -0.95] | 9/9 |
| CRG | Fisher(2) | 16.17 | 4.47 | 28.30 | -1.42 [-1.66, -1.18] | 8/9 |

<!-- inkling-drift end -->

在 16 个旧任务上，Fisher(2,3) 的 $M$ 和 $R$ 均低于无 Fisher。与 Fisher(3) 比较，TRACE 的 $\Delta R$ 为 +0.62，逐题区间和提示聚类区间均包含零，BWT 高 0.452 个百分点。CRG 的 9 项旧任务均有较低的 $M$ 和 $R$，其中 8 项的末轮 KL 也较低。CRG 的 $\Delta R$ 为 −1.21，逐次剔除一项旧任务后为 −1.35 至 −0.69。 [逐项差值与剔除结果](experiments/inkling-fisher-ablation-seed11/report/task-differences.csv)

在 CRG 上，Fisher(2,3) 相对 Fisher(3) 的 BWT 低 0.306 个百分点。以每项 400 道题计，9 项旧任务从习得到最终的答对数变化合计分别为 −13 和 −2。分项中，`binary_alternation` 上两组的答对数分别由 140 变为 131、由 131 变为 137。$R$ 降幅最大的 `caesar_cipher` 上，两组 $R$ 分别为 15.88 和 21.17，习得和最终检查点的答对数均为 0。 [Fisher(2,3) 矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) · [Fisher(3) 矩阵](experiments/inkling-fisher-ablation-seed11/report/crg/final-fisher.md)

![Inkling 在各旧任务上的细化漂移差值，Fisher(2,3) 减对照](experiments/inkling-fisher-ablation-seed11/report/tasks.svg)

#### 同一首任务锚点的更新方向

在各底座与基准内，四组秩 8 配置具有相同的首阶段权重。对每条轨迹，直接用保存的因子计算 $E_\ell=\sum_{1<j\le K}B_{j,\ell}A_{j,\ell}$，$U=\sum_\ell\|E_\ell\|_F^2$。对固定首阶段摘要 $C$ 计算 $H(C)=\sum_\ell\|E_\ell C_\ell\|_F^2$。在各投影输入维施加均匀随机正交旋转后，$H$ 的期望为 $\sum_\ell\|E_\ell\|_F^2\|C_\ell\|_F^2/n_\ell$。下列两表中每列的 $a$ 为 $H$ 与该期望的比值。列下标表示用于测量的同一份首任务摘要，行表示训练配置。 [Ouro 的交叉测量与各阶段数值](experiments/refinement-drift-seed11/report/directions.md)

| 基准 | 训练标定 | $U$ | $a_4$ | $a_{24}$ | $a_{234}$ |
| --- | --- | ---: | ---: | ---: | ---: |
| TRACE | 无 Fisher | 425.693 | 19.556 | 22.312 | 22.523 |
| TRACE | Final Fisher（4） | 362.813 | 0.00527 | 0.12966 | 0.14053 |
| TRACE | Fisher(2,4) | 366.317 | 0.06889 | 0.00614 | 0.02187 |
| TRACE | Multi-depth Fisher（2,3,4） | 373.095 | 0.07500 | 0.01957 | 0.00649 |
| CRG | 无 Fisher | 163.936 | 15.051 | 15.287 | 15.245 |
| CRG | Final Fisher（4） | 135.756 | 0.03318 | 0.06798 | 0.06726 |
| CRG | Fisher(2,4) | 134.279 | 0.05769 | 0.03771 | 0.04604 |
| CRG | Multi-depth Fisher（2,3,4） | 135.660 | 0.06451 | 0.05020 | 0.04184 |

在 Ouro 的两个基准上，每一列中使用该列对应深度标定的轨迹在末阶段取得最小 $a$。每条启用 Fisher 的轨迹在训练中使用了自身标定的摘要。$a$ 消去全局位移尺度，仍受不同投影间的位移分配影响。后验漂移 $R$ 直接使用参考前缀上的词表分布计算。

Inkling 在循环核 24 个 Q/V 投影上分别取首任务的第 2 轮、第 3 轮以及第 2、3 轮联合标定摘要，按相同定义度量。 [全部阶段](experiments/inkling-fisher-ablation-seed11/report/directions.csv) · [首任务的分布漂移曲线](experiments/inkling-fisher-ablation-seed11/report/first-task.svg)

<!-- inkling-directions start -->

| 基准 | 训练标定 | $U$ | $a_2$ | $a_3$ | $a_{23}$ |
| --- | --- | ---: | ---: | ---: | ---: |
| TRACE | Multi-depth Fisher（2,3） | 470.868 | 0.13610 | 0.13088 | 0.01394 |
| TRACE | 无 Fisher | 453.701 | 102.30942 | 102.17660 | 103.77945 |
| TRACE | Final Fisher（3） | 482.228 | 0.28979 | 0.01074 | 0.11517 |
| TRACE | Fisher(2) | 490.942 | 0.02045 | 2.05858 | 1.29011 |
| CRG | Multi-depth Fisher（2,3） | 131.490 | 0.10194 | 0.07262 | 0.05480 |
| CRG | 无 Fisher | 124.128 | 111.43269 | 106.67495 | 108.33118 |
| CRG | Final Fisher（3） | 138.147 | 0.18457 | 0.04555 | 0.07900 |
| CRG | Fisher(2) | 132.502 | 0.06479 | 0.92997 | 0.62353 |

<!-- inkling-directions end -->

Inkling 在两套任务流上，$a_2$、$a_3$、$a_{23}$ 的列最小值分别出现在 Fisher(2)、Fisher(3) 和 Fisher(2,3) 对应的行。Fisher(2,3) 的 $U$ 在 TRACE、CRG 上分别为 470.868 和 131.490，无 Fisher 组分别为 453.701 和 124.128。

### 4.10 循环梯度与预测保留的消融

表 2 中的单读出标定保留该读出之前的全部循环梯度。例如，Ouro 的 Fisher(4) 对四次调用的梯度和求二阶矩。以下三组秩 8 对照分别改变求导路径或约束的分布。任务交叉熵均在原生末轮计算并通过全部循环反向传播，历史强度固定为 $\lambda=0.1$。 [实验协议](experiments/fisher-paths-seed11/README.md) · [估计器](experiments/fisher-paths-seed11/estimators.py)

| 配置 | 标定统计量 | 参照配置 |
| --- | --- | --- |
| Final Local | 仅末轮读出，取第 $D$ 次调用的局部梯度 | Final Fisher |
| Multi-depth Local | 每个读出 $d$ 仅取第 $d$ 次调用的局部梯度，各读出等权 | Multi-depth Fisher |
| Prediction-only | 对各读出等权混合后的词表分布求 Fisher，保留完整循环梯度 | Multi-depth Fisher |

局部梯度对照保留前向计算，在标定时只向当前调用注入零值探针。记 $G^{(d)}_t(y)$ 为调用 $t$ 对第 $d$ 轮读出分数的梯度贡献。将 $\sum_{t\le d}G^{(d)}_t(y)$ 换成 $G^{(d)}_d(y)$，会同时移除早期调用的自身二阶项及其参与的交叉项。多轮局部梯度仍可随深度变化。

Prediction-only 在每个前缀独立抽样 $y\sim m_i$，对同一个候选 token 计算 $\bar G(y)=\sum_d\rho_i(d\mid y)G^{(d)}(y)$，对 $\bar G$ 的投影求二阶矩。其目标对应命题 2 的预测项。每批仍使用六次观测和宽度 8 的探针。一次观测需要所有读出的梯度，各组标定计算量不同。各组摘要按相同规则压缩至秩 24，保留各自的尺度。

<!-- fisher-paths start -->
#### 任务分数与历史分布变化

每个底座与基准组合新增三条秩 8 训练轨迹。四个设置共 12 条新轨迹，覆盖 108 个阶段、31,320 次优化更新、984 个阶段与任务组合、614,112 条测试生成和 438 个旧任务与后续阶段的漂移配对。无 Fisher、Final Fisher 和 Multi-depth Fisher 沿用原检查点。 [完整矩阵与逐任务差值](experiments/fisher-paths-seed11/report/overview.md) · [汇总数据](experiments/fisher-paths-seed11/report/summary.json)

每格为**最终分数 / BWT**。TRACE 使用 OP，CRG 使用 pass@1。最终分数按百分制显示，BWT 以百分点计。Final Fisher 对应 Ouro 的 Fisher(4) 和 Inkling 的 Fisher(3)。Multi-depth Fisher 的读出集合分别为第 2 至 4 轮和第 2 至 3 轮。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| 无 Fisher | 28.47 / -34.22 | 29.175 / -19.306 | 37.50 / -32.73 | 32.475 / -13.639 |
| Final Local | 57.15 / -0.39 | 42.750 / -3.444 | 65.99 / -0.12 | 46.350 / -0.250 |
| Final Fisher | 56.85 / -1.16 | 44.725 / -1.278 | 65.88 / -0.30 | 47.800 / -0.056 |
| Multi-depth Local | 56.76 / -0.74 | 47.875 / -0.222 | 65.59 / -0.13 | 47.150 / -0.556 |
| Prediction-only | 57.59 / -0.14 | 47.075 / +0.250 | 65.86 / +0.22 | 46.900 / -0.361 |
| Multi-depth Fisher | 56.73 / +0.29 | 48.300 / +0.056 | 65.58 / +0.16 | 47.850 / -0.361 |

下表每格为**预测漂移 M / 细化漂移 R**，单位为 $10^{-3}$ nat。六组均在相同的全套诊断读出上测量。每项旧任务用自己的习得检查点作锚点，取末阶段差异后对任务等权平均。TRACE 有 7 个旧任务，CRG 有 9 个。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| 无 Fisher | 286.81 / 117.88 | 273.52 / 164.30 | 364.12 / 102.54 | 352.91 / 105.81 |
| Final Local | 37.63 / 27.17 | 73.38 / 57.03 | 78.23 / 24.71 | 114.50 / 23.16 |
| Final Fisher | 18.63 / 14.21 | 11.61 / 5.24 | 17.84 / 6.44 | 18.57 / 4.26 |
| Multi-depth Local | 31.63 / 37.69 | 20.31 / 9.13 | 39.09 / 12.44 | 31.31 / 7.67 |
| Prediction-only | 22.30 / 21.60 | 6.15 / 3.73 | 18.93 / 7.11 | 14.64 / 3.67 |
| Multi-depth Fisher | 25.59 / 23.94 | 6.97 / 3.56 | 18.33 / 7.07 | 12.64 / 3.05 |

#### 固定读出集合，改变循环求导路径

末轮行取 Final Fisher 减 Final Local，多读出行取 Multi-depth Fisher 减 Multi-depth Local。以下分差均以百分点计，漂移差以 $10^{-3}$ nat 计。方括号内是固定训练轨迹与生成结果后，在各任务内逐题配对重采样 2,000 次的 95% 分位区间，未做多重比较校正。“R 更小”统计每对比较中前一配置的 R 低于后一配置的旧任务数。

首任务的 LoRA 因子逐张量相同。末列使用该锚点保存的输入侧度量，给出两个配置的压缩后迹之比和二次型的 Frobenius 余弦。各组使用相同正则系数，保留各自的度量尺度。 [迹与相似度定义](experiments/fisher-paths-seed11/README.md#首任务摘要的尺度与方向)

| 读出 | 设置 | 最终分差与区间 | 即时分差 | BWT 差 | 细化漂移差与区间 | R 更小 | 迹比 / 余弦 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 末轮 | Ouro TRACE | -0.304 [-1.384, +0.806] | +0.371 | -0.772 | -12.96 [-15.73, -10.14] | 7 / 7 | 16.77 / 0.580 |
| 末轮 | Ouro CRG | +1.975 [+0.975, +3.050] | +0.025 | +2.167 | -51.79 [-53.50, -50.17] | 9 / 9 | 5.38 / 0.957 |
| 末轮 | Inkling TRACE | -0.107 [-1.108, +0.870] | +0.047 | -0.177 | -18.26 [-20.09, -16.42] | 7 / 7 | 3.05 / 0.774 |
| 末轮 | Inkling CRG | +1.450 [+0.600, +2.301] | +1.275 | +0.194 | -18.90 [-19.94, -17.97] | 9 / 9 | 3.10 / 0.928 |
| 多读出 | Ouro TRACE | -0.030 [-0.975, +0.893] | -0.926 | +1.023 | -13.75 [-17.69, -9.76] | 7 / 7 | 2.73 / 0.806 |
| 多读出 | Ouro CRG | +0.425 [-0.326, +1.226] | +0.175 | +0.278 | -5.57 [-6.44, -4.80] | 8 / 9 | 2.61 / 0.981 |
| 多读出 | Inkling TRACE | -0.013 [-0.891, +0.881] | -0.259 | +0.281 | -5.37 [-6.88, -4.06] | 7 / 7 | 2.40 / 0.861 |
| 多读出 | Inkling CRG | +0.700 [-0.125, +1.475] | +0.525 | +0.194 | -4.61 [-5.09, -4.18] | 9 / 9 | 2.31 / 0.972 |

#### 联合分布与边缘预测分布

差值为 Multi-depth Fisher 减 Prediction-only。两组均使用完整循环梯度。 [按提示聚类的漂移区间](experiments/fisher-paths-seed11/report/intervals.csv) · [生成分差区间](experiments/fisher-paths-seed11/report/summary.json) · [逐任务结果](experiments/fisher-paths-seed11/report/tasks.svg)

| 设置 | 最终分差与区间 | 即时分差 | BWT 差 | 预测漂移差与区间 | 细化漂移差与区间 | R 更小 | 迹比 / 余弦 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | -0.857 [-1.989, +0.288] | -1.235 | +0.432 | +3.29 [-0.20, +7.02] | +2.34 [-2.46, +8.07] | 2 / 7 | 1.80 / 0.984 |
| Ouro CRG | +1.225 [+0.400, +2.026] | +1.400 | -0.194 | +0.83 [+0.34, +1.40] | -0.16 [-0.42, +0.17] | 4 / 9 | 1.40 / 0.995 |
| Inkling TRACE | -0.277 [-1.245, +0.658] | -0.222 | -0.062 | -0.60 [-2.45, +1.19] | -0.04 [-1.12, +1.21] | 3 / 7 | 1.48 / 0.979 |
| Inkling CRG | +0.950 [+0.125, +1.725] | +0.950 | 0.000 | -2.00 [-2.59, -1.45] | -0.61 [-0.87, -0.38] | 5 / 9 | 1.38 / 0.996 |

将同一分差按任务拆开。前 $K-1$ 项旧任务与漂移评测的任务集合相同。末任务的习得与最终评测使用同一检查点。旧任务贡献为旧任务最终平均分差乘 $(K-1)/K$，末任务贡献为末任务分差除以 $K$。两项之和等于最终总分差，单位为百分点。

| 设置 | 末任务 | 旧任务即时差 | 旧任务最终差 | 末任务差 | 旧任务贡献 | 末任务贡献 | 总分差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 20Minuten | -1.338 | -0.907 | -0.513 | -0.793 | -0.064 | -0.857 |
| Ouro CRG | ab | +1.861 | +1.667 | -2.750 | +1.500 | -0.275 | +1.225 |
| Inkling TRACE | 20Minuten | -0.255 | -0.317 | +0.006 | -0.277 | +0.001 | -0.277 |
| Inkling CRG | ab | -0.083 | -0.083 | +10.250 | -0.075 | +1.025 | +0.950 |

![三种固定读出或梯度路径的比较](experiments/fisher-paths-seed11/report/paths.svg)

前两组分别在末轮和多读出标定下取完整梯度减局部梯度。第三组在完整梯度下取联合分布减边缘预测分布。三列分差共用线性刻度，两列漂移差共用反双曲正弦刻度，刻度标签显示原单位。所有数值使用未舍入的单元格计算。
<!-- fisher-paths end -->

#### 逐任务结果与敏感性

按底座、基准和旧任务分别计数，同一任务在两个底座上各计一次。固定末轮读出，完整梯度的细化漂移低于局部梯度的配对为 32/32。固定多读出集合，该数为 31/32，唯一反向配对是 Ouro CRG 的 `string_manipulation`，细化漂移差为 $+0.450\times10^{-3}$ nat。多读出下，四个设置的 BWT 差均为正，最终分差和 BWT 差的逐题配对区间均包含零。 [各设置的逐题和提示聚类区间](experiments/fisher-paths-seed11/report/overview.md#阶段矩阵)

完整求导下，Multi-depth Fisher 的细化漂移低于 Prediction-only 的配对为 14/32。四组平均细化漂移差中，仅 Inkling CRG 的逐题配对区间不含零。该组 `caesar_cipher` 的漂移差为 $-4.978\times10^{-3}$ nat，剔除该任务后其余八项平均差为 $-0.065\times10^{-3}$ nat。两种配置在该任务的即时和最终评测均为 0/400。该设置总分差为 +0.950 个百分点，前九项任务贡献 −0.075，末任务 `ab` 贡献 +1.025。

在 Ouro TRACE 上，Multi-depth Fisher 和 Prediction-only 在 NumGLUE-cm 的最终评测分别答对 37/81 和 43/81 题。该任务的分差对八任务 OP 的贡献为 −0.926 个百分点，对应的细化漂移差为 $+13.249\times10^{-3}$ nat。剔除该任务后，其余六个旧任务的平均细化漂移差为 $+0.517\times10^{-3}$ nat。 [逐项剔除数据](experiments/fisher-paths-seed11/report/task-differences.csv) · [逐任务分差与漂移差](experiments/fisher-paths-seed11/report/tasks.svg)

### 4.11 冻结检查点上的输入方向与循环干预

本节复用种子 11 的六种秩 8 更新轨迹，包括顺序 LoRA、O-LoRA、SD-LoRA、InfLoRA、无 Fisher 与 Multi-depth Fisher。用于测量的末轮 Fisher 方向在指定旧检查点上重新标定。Final Fisher 的独立训练轨迹未参与本节的位移比较。Ouro 保持 4 轮，Inkling 保持 3 轮。每个底座上 TRACE 包含 7 个相邻任务切换，CRG 包含 9 个。每次取学完任务 $i$ 的检查点 $W_i$ 和学完任务 $i+1$ 后的位移 $E_i$，分别评测旧任务 $i$ 和新任务 $i+1$。每次干预独立重置到原检查点，未重新训练。 [实验总览](experiments/loop-interventions-seed11/report/overview.md) · [定义与复算](experiments/loop-interventions-seed11/README.md) · [图集](experiments/loop-interventions-seed11/report/figures/interventions.pdf)

使用与本基准训练、标定和测试提示去重的固定开发题。每个底座在 TRACE 的旧侧和新侧各评测 809 题，CRG 各 1,152 题。同一任务在不同切换中可分别充当新任务和旧任务。旧 KL 为在相同参考前缀上，从旧检查点到干预后模型的末轮词表分布前向 KL，单位为 nat。先在答案内对位置等权，再对题目等权，最后对切换等权。生成使用 vLLM 贪心解码，沿用各任务计分。分数用百分制，分差用百分点。区间使用固定轨迹内 2,000 次逐题配对重采样，未校正多重比较。

#### 固定更新的方向干预

使用秩 8 无 Fisher 分支轨迹。每个 Q/V 投影的新增位移为 $E=BA$。用任务 $i$ 的 128 条标定样本在 $W_i$ 估计输入方向，取前 8 维正交基 $Q$。分别屏蔽这些方向和其旋转对照，并恢复原位移的 Frobenius 范数。

$$
T=cE(I-QQ^\top),\qquad
c=\frac{\|E\|_F}{\|E(I-QQ^\top)\|_F},\qquad
T_{\rm rot}=cE(I-RQQ^\top R^\top)=TR^\top.
$$

正交矩阵 $R$ 固定 $A$ 的行空间中的每个向量，在正交补上均匀旋转。合并舍入前，两者删除的能量相同，保留矩阵的奇异值相同。每组八维子空间使用四次条件旋转。下表的激活方向取输入二阶矩的前八维，联合方向取 §3.2 的多读出 Fisher 前八维。旋转列为联合方向的四次对照均值。箭头表示将完整原更新换成联合方向干预，两端都在 $W_i$ 上注入更新。 [全部方向和随机对照](experiments/loop-interventions-seed11/report/directions.md) · [生成分差和逐题变化](experiments/loop-interventions-seed11/report/generation.md)

| 设置 | 原更新 KL | 激活 KL | 联合 KL | 旋转 KL | 旧题原更新 → 联合 | 新题原更新 → 联合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 0.28233 | 0.05426 | 0.00958 | 0.24624 | 53.52 → 61.44 | 60.40 → 56.23 |
| Ouro CRG | 0.24645 | 0.03414 | 0.00454 | 0.22826 | 36.55 → 44.79 | 52.60 → 39.84 |
| Inkling TRACE | 0.41950 | 0.02454 | 0.02770 | 0.32580 | 59.21 → 69.12 | 65.89 → 65.12 |
| Inkling CRG | 0.31918 | 0.02096 | 0.01752 | 0.26332 | 34.55 → 45.23 | 51.04 → 39.93 |

在全部 32 次相邻切换中，联合方向干预的旧 KL 均低于自己的旋转均值。对这 32 次切换各自的 4 个独立旋转，合并为 BF16 后，旋转与干预到旧端点、真实新端点的权重平方距离分别有最大 0.0157% 和 18.9188% 的相对差异。保留旧模型的合并权重、改在激活端以 FP32 计算新增分支时，联合方向干预在 32/32 次切换中的旧 KL 低于旋转均值。 [精度及累计更新检查](experiments/loop-interventions-seed11/report/checks.md#合并前后与累计更新)

#### 匹配新任务的生成增益

每次切换分别按 $\alpha\in\{0,0.25,0.50,0.75,1\}$ 缩放位移并实际生成。若完整原更新相对于旧检查点的新题增益为正，取其 50% 和 80% 为目标。对原更新和联合方向干预分别找到第一次向上跨越目标的相邻两档，以固定概率选择其中一档，使新题平均增益的期望达到目标。旧题和新题使用相同概率。仅汇总两者均达到目标的切换。旧 KL 取各档 KL 的加权期望。

旧题丢分和新增分数分别为逐题分数变化的负部绝对值和正部，在各档内计算后按概率加权。两者的参照均为 $W_i$。净变化等于新增减去丢分。箭头从原更新指向联合方向干预，末列为联合方向干预减原更新的旧题净变化差。区间固定切换集合及选择概率。 [五档结果与四折留出检查](experiments/loop-interventions-seed11/report/score-matching.md) · [同进程复测](experiments/loop-interventions-seed11/report/same-process.md)

| 设置 | 目标 | 覆盖 | 旧 KL | 旧题丢分 | 旧题新增 | 旧题净分差 [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 50% | 7/7 | 0.01850 → 0.00285 | 2.12 → 1.13 | 1.61 → 0.90 | +0.28 [−1.19, +1.63] |
| Ouro TRACE | 80% | 6/7 | 0.03351 → 0.00430 | 2.21 → 1.54 | 2.33 → 0.90 | −0.76 [−2.44, +0.89] |
| Ouro CRG | 50% | 6/9 | 0.04379 → 0.00090 | 2.65 → 0.54 | 3.16 → 0.53 | −0.52 [−2.14, +1.12] |
| Ouro CRG | 80% | 4/9 | 0.00371 → 0.00045 | 1.95 → 0.53 | 1.76 → 0.00 | −0.34 [−2.07, +1.29] |
| Inkling TRACE | 50% | 7/7 | 0.06833 → 0.01599 | 2.64 → 1.70 | 1.84 → 0.95 | +0.06 [−0.98, +1.12] |
| Inkling TRACE | 80% | 6/7 | 0.08495 → 0.01684 | 3.89 → 1.97 | 2.41 → 1.44 | +0.94 [−0.40, +2.45] |
| Inkling CRG | 50% | 6/9 | 0.01042 → 0.00247 | 1.48 → 1.11 | 2.00 → 0.85 | −0.79 [−1.88, +0.29] |
| Inkling CRG | 80% | 5/9 | 0.02475 → 0.00305 | 1.91 → 0.31 | 1.66 → 0.78 | +0.72 [−0.47, +1.98] |

首次生成的两档目标分别覆盖 26/32、21/32 次切换。联合方向干预在纳入的每次切换中都得到较低的旧 KL。八行旧题丢分和新增的均值均下降，八个净分差区间均覆盖零。以三折新题拟合再到留出折计算，两种更新的逐折平均新分差绝对值汇总为 1.47–4.49 个百分点。

Ouro 上，首轮和补测三档时的 7,844 条重复端点输出中，313 条得分不同。Inkling 上对应差异为 0/7,844。对 Ouro 全部 16 次切换另行复测，每次在同一引擎内生成全部 165 个状态并重复两端点。复测前后逐状态检查部署的 Q/V 权重。与原五档比较，TRACE 的 266,970 条输出有 20,963 条得分不同，CRG 的 380,160 条中有 2,923 条不同。同次复测内的 7,844 条首尾端点输出全部一致。

复用教师强制曲线，在复测得分上重新匹配。TRACE 在 50% 和 80% 两档上，联合方向干预的旧 KL 分别在 7/7、5/6 次切换中更低，对应旧题净分差为 +0.31 和 −0.78 个百分点。CRG 分别为 6/6、4/4，对应净分差为 −0.56 和 −0.46。四个净分差区间均覆盖零。 [复测和重新匹配](experiments/loop-interventions-seed11/report/overview.md#ouro-同引擎复测)

#### 输入子空间的重合度

对末轮读出，记各次调用对 log 概率梯度的贡献经输出探针投影后为 $G_t$。末轮局部只使用 $G_D$。逐次平方和计算 $\mathbb E[\sum_{t=1}^D G_t^\top G_t]$，末轮完整计算 $\mathbb E[(\sum_{t=1}^D G_t)^\top(\sum_{t=1}^D G_t)]$。三者使用相同的 token 抽样和输出探针。后两者的差值只包含跨轮交叉项。平均预测对应 §4.10 的 Prediction-only。此处从同一锚点的经验矩阵直接取前八维。训练正则使用在线压缩的秩 24 摘要。

补充计算按特征值加权的重合度。设参考矩阵 $A$ 在投影 $\ell$ 的前八个特征对为 $(\lambda_{\ell j},u_{\ell j})$，比较方向 $B$ 的正交基为 $U_{B,\ell}$。表中 $A\to B$ 按以下公式计算。

$$
C(A\to B)=\frac{\sum_{\ell}\sum_{j=1}^{8}\lambda_{\ell j}\|U_{B,\ell}^{\top}u_{\ell j}\|^2}{\sum_{\ell}\sum_{j=1}^{8}\lambda_{\ell j}}.
$$

每个切换先汇总投影再取比例。两列“前八维 / 总迹”给出相应参考矩阵前八个特征值之和占完整迹的比例。 [加权与未加权重合度](experiments/loop-interventions-seed11/report/checks.md)

| 设置 | 联合前八维 / 总迹 | 联合 → 激活 | 联合 → 末轮完整 | 联合 → 平均预测 | 末轮完整前八维 / 总迹 | 末轮完整 → 逐次平方和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 74.19% | 44.96% | 95.83% | 98.02% | 74.11% | 99.11% |
| Ouro CRG | 84.59% | 52.57% | 92.80% | 98.78% | 86.66% | 98.94% |
| Inkling TRACE | 66.51% | 79.80% | 95.07% | 92.97% | 65.82% | 98.89% |
| Inkling CRG | 79.02% | 82.18% | 93.06% | 98.74% | 81.18% | 98.70% |

下表记录左侧方向干预得到较低旧 KL 的切换数。原幅度使用全部 32 次切换。匹配列以实际新题生成得分为准，只计两个方向都能达到目标的切换。分母为相应配对的切换数。

| 左侧方向 | 对照方向 | 原幅度 | 匹配 50% 新分增益 | 匹配 80% 新分增益 |
| --- | ---: | ---: | ---: | ---: |
| 末轮完整 | 末轮局部 | 30/32 | 22/26 | 17/21 |
| 末轮完整 | 逐次平方和 | 19/32 | 15/26 | 9/21 |
| 多读出联合 | 末轮完整 | 10/32 | 10/26 | 10/20 |
| 多读出联合 | 平均预测 | 15/32 | 11/26 | 12/20 |
| 多读出联合 | 激活 | 27/32 | 19/26 | 14/20 |

#### 在同一旧检查点注入不同方法的位移

从各方法的秩 8 轨迹提取真实相邻 Q/V 位移，包含持续修改的 LoRA 因子和 SD-LoRA 历史系数的变化。在同一无 Fisher 旧检查点上，分别将每个投影的位移平方范数缩放到六种方法在该投影上的最小值。此项对齐发生在合并舍入前。投影内部仍可具有不同的秩与奇异值分布。连续提示方法没有相应的 Q/V 权重位移。

每格依次为**旧 KL / 旧题净变化 / 新题净变化**。两项变化均相对于共同旧检查点。KL 使用激活端 FP32 残差相加，生成采用 BF16 合并部署。该对照保留无 Fisher 轨迹的旧模型，其他五种方法的位移作用于不同于原训练轨迹的历史状态。 [原生轨迹及幅度对照](experiments/loop-interventions-seed11/report/methods.md) · [移植后的生成得分](experiments/loop-interventions-seed11/report/transfer-scores.md)

| 来源 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| 无 Fisher | 0.17522 / −6.20 / +33.94 | 0.19069 / −6.08 / +40.62 | 0.29774 / −4.36 / +38.46 | 0.27601 / −9.11 / +42.97 |
| LoRA | 0.12280 / −2.10 / +26.21 | 0.15030 / −8.16 / +16.23 | 0.19318 / −3.33 / +26.21 | 0.15896 / −3.99 / +21.44 |
| O-LoRA | 0.02811 / −0.74 / +12.99 | 0.03269 / −0.52 / +3.56 | 0.05183 / +0.60 / +13.67 | 0.02853 / −2.69 / +7.73 |
| SD-LoRA | 0.09391 / −2.95 / +25.22 | 0.09145 / −4.60 / +10.42 | 0.26043 / −4.26 / +29.68 | 0.16662 / −7.99 / +20.23 |
| InfLoRA | 0.00494 / +0.10 / +12.67 | 0.02309 / −1.39 / +7.64 | 0.01674 / −0.32 / +16.63 | 0.01617 / +0.43 / +18.66 |
| Multi-depth Fisher | 0.00903 / +0.18 / +30.60 | 0.00278 / −0.26 / +24.74 | 0.01743 / −0.15 / +31.32 | 0.01643 / −0.09 / +26.65 |

逐投影对齐后，Multi-depth Fisher 的新题增益相对 InfLoRA 在 26 次切换中更高，4 次相同，2 次更低。按上表的列顺序，四组平均差分别为 +17.93、+17.10、+14.69、+7.99 个百分点。对应旧题净变化差的四个配对区间均覆盖零。Ouro CRG 的 9 次切换中，若剔除 binary_alternation 到 binary_matrix 这一次，Multi-depth Fisher 减 InfLoRA 的旧 KL 差从 −0.02030 变为 +0.00006，旧题净变化差从 +1.13 变为 −0.39 个百分点。表内采用全部切换。 [分差与逐次剔除](experiments/loop-interventions-seed11/report/overview.md#共同旧检查点)

逐投影能量对齐后，对每组输入方向计算 $\sum_{\ell}\sum_{j=1}^8\lambda_{\ell j}\|\widetilde E_\ell u_{\ell j}\|_2^2$，其中 $\widetilde E_\ell$ 是缩放后的位移。旧输入因子行空间采用等权，其余方向使用相应矩阵的特征值。每次切换比较六种方法的 15 对响应排序。激活与联合 Fisher 在 462/480 对中给出相同次序，末轮完整与逐次平方和在 480/480 对中次序相同。联合 Fisher 与末轮完整在 474/480 对中次序相同。各方法对复用相同检查点、题目和标定样本。 [按方法对统计的排序一致率](experiments/loop-interventions-seed11/report/ordering.md)

#### 历史输入因子与旧任务敏感方向

在上述排序之后，补充比较 InfLoRA 和 Multi-depth Fisher 分别相对于另外四条 Q/V 更新轨迹的结果。每次切换有 $2\times4$ 对，共 256 对。按各自原生轨迹计算，InfLoRA 或 Multi-depth Fisher 一侧的权重更新能量在 150 对中较小，旧 KL 在 256 对中较小。注入共同旧模型并逐投影对齐能量后，该侧旧 KL 在 251 对中较小。 [分组计数和逐切换结果](experiments/loop-interventions-seed11/report/history.md)

单列与 O-LoRA 比较的 64 对。对每个投影，取 O-LoRA 旧检查点保存的全部历史输入因子，正交化后得到行空间基 $V_\ell$。记 $P_\ell=V_\ell V_\ell^\top$。若当前输入因子与历史输入因子完全正交，则 $E_\ell P_\ell=0$，旧样本输入 $h$ 上的投影变化为 $E_\ell h=E_\ell(I-P_\ell)h$。对输入二阶矩 $C_\ell=\mathbb E[hh^\top]$，有 $\mathbb E\|E_\ell h\|^2=\mathrm{tr}(E_\ell C_\ell E_\ell^\top)$。

逐投影能量对齐后，各方法均计算 $\sum_\ell\|\widetilde E_\ell V_\ell\|_F^2/\sum_\ell\|\widetilde E_\ell\|_F^2$。在 32 次切换上，O-LoRA、InfLoRA、Multi-depth Fisher 的中位数依次为 0.0014%、1.6022% 和 1.7574%。O-LoRA 在全部 64 对中的历史子空间能量比例更低。InfLoRA 或 Multi-depth Fisher 一侧的激活加权响应、联合 Fisher 加权响应和旧 KL 分别在 60、63、59 对中较低。该侧旧题逐题丢分在 29 对中较小，28 对相同，7 对较大。 [历史子空间与响应定义](experiments/loop-interventions-seed11/README.md#历史输入因子与旧任务敏感方向)

#### 跨轮交叉项与完整更新

在每种方法各自的旧检查点上，令 $v_t$ 为仅在调用 $t$ 注入 $\epsilon E_i$ 时末轮 logits 对 $\epsilon$ 在零点的导数，$p$ 为旧检查点末轮分布。定义 $K_{ts}=\mathbb E[v_t^\top(\mathrm{diag}(p)-pp^\top)v_s]$、$S=\operatorname{tr}K$、$X=\mathbf 1^\top K\mathbf 1-S$。全轮更新的局部 KL 二阶项为 $\epsilon^2(S+X)/2$。$X>0$ 计为局部相长。

在六种方法与 32 次相邻切换构成的 192 个组合中，172 个的 $X>0$。用真实位移完整步长前向计算后，114 个组合的全轮旧 KL 高于逐轮单独注入所得 KL 之和。InfLoRA 在这两项上的计数分别为 28/32 和 2/32，Multi-depth Fisher 分别为 25/32 和 7/32。

以 $U=\sum_\ell\|E_\ell\|_F^2$ 表示合并舍入前的更新能量。下表为 $S/U$ 相对于无 Fisher 的比值。先在同一任务切换上分别按各自旧检查点和真实位移取值，再对两种方法取比，最后对切换取几何平均。 [原生轨迹上的逐项分解](experiments/loop-interventions-seed11/report/methods.md)

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 1.53001 | 0.67699 | 0.95055 | 0.67256 |
| O-LoRA | 0.29323 | 0.12481 | 0.11982 | 0.07871 |
| SD-LoRA | 1.13735 | 1.85492 | 1.92986 | 4.11301 |
| InfLoRA | 0.00635 | 0.00146 | 0.00332 | 0.00046 |
| Multi-depth Fisher | 0.09059 | 0.02550 | 0.01666 | 0.00346 |

上述 256 对原生比较中，InfLoRA 或 Multi-depth Fisher 一侧的 $S/U$ 在 250 对中较小。采用完整测试矩阵，旧任务从刚学完到下一阶段的分数变化在 188 对中更高，31 对相同，37 对更低。旧任务从刚学完到末阶段的分数变化在 198 对中更高，33 对相同，25 对更低。新任务从当前阶段训练前到训练后的分数增益在 124 对中更高，20 对相同，112 对更低。 [配对计数](experiments/loop-interventions-seed11/report/overview.md#原生轨迹)

各条件固定原生展开长度。完整更新下的差异还包括非线性、路由与数值精度的影响。此处的开发集曾用于方案选择。32 次切换共享训练轨迹和任务，逐题区间不覆盖种子、任务顺序、标定抽样或重复生成的变动。 [局部与完整更新](experiments/loop-interventions-seed11/report/cross-calls.md) · [数值敏感性](experiments/loop-interventions-seed11/report/precision.md)

### 4.12 同一 token 的跨轮预测残差

本节复用无 Fisher 的逐任务秩 8 轨迹。种子为 11，Ouro 运行 4 轮，Inkling 运行 3 轮。对每个相邻切换 $i\to i+1$，固定旧检查点 $W_i$。旧侧为全部已见任务，新侧为第 $i+1$ 个任务。两底座合计 32 次切换，在第 4.11 节的开发面板上有 18,340 个旧题题次和 3,922 个新题题次。各干预均从 $W_i$ 开始，不执行优化器更新。 [实验协议](docs/studies/cross-loop-prediction/protocol.md)

#### 相邻轮次的表示

在循环核的同一物理 Q 或 V 投影上，令 $x_d$ 为同一 token 第 $d$ 轮的投影输入，$z_d=A x_d$。$A$ 使用共同的秩 8 随机初始化。新增分支在首轮记录 $z_1$，其后输出

$$
\Delta y_d=B e_d,\qquad e_d=z_d-Rz_{d-1},\qquad 2\le d\le D.
$$

对每个旧任务 $j$，用任务结束时的模型和 128 条本任务标定样本估计 $C_{--}^j=\mathbb E[x_{d-1}x_{d-1}^{\top}]$ 与 $C_{+-}^j=\mathbb E[x_dx_{d-1}^{\top}]$。保留 $C_{--}^j$ 的前 12 个特征方向，用尾部特征值均值近似其余方向，并将 $C_{+-}^j$ 右投影到保留的方向。压缩后的二阶矩按历史任务等权平均得到 $\widehat C_{--}$ 和 $\widehat C_{+-}$。对各物理投影独立计算

$$
R=(A\widehat C_{+-}A^\top)(A\widehat C_{--}A^\top+\epsilon I)^{-1}.
$$

阻尼 $\epsilon$ 取 $A\widehat C_{--}A^\top$ 的平均对角元素与 $10^{-12}$ 两者中的较大值乘以 $10^{-3}$。打乱配对组按提示或答案区域和位置分层置换历史配对，保持两侧的边缘二阶矩。两组在实际前向中都使用本 token 的上一轮状态。首轮只观察对应 $R=0$，固定差分对应 $R=I$。

在固定激活上，按投影和相邻轮次计算 $\eta=\mathbb E\|e_d\|_2^2 / \mathbb E\|z_d\|_2^2$，再对投影、轮次对和切换取平均。旧侧在计算比值前先按任务等权。表中旧题和新题的保留率以 % 计，差值为新题减旧题，单位为百分点。最后一列为答案位置的真实配对差值减打乱配对差值。

| 底座与基准 | 切换 | 真实配对提示差 | 真实配对答案旧题 | 真实配对答案新题 | 真实配对答案差 | 打乱配对答案差 | 两组答案差之差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro TRACE | 7 | +4.30 | 61.07 | 59.61 | −1.46 | +0.41 | −1.87 |
| Ouro CRG | 9 | +3.04 | 48.47 | 47.14 | −1.33 | +0.47 | −1.80 |
| Inkling TRACE | 7 | +2.40 | 64.99 | 66.90 | +1.91 | +1.53 | +0.38 |
| Inkling CRG | 9 | +5.84 | 58.43 | 58.26 | −0.17 | +2.54 | −2.72 |

在答案预测位置，真实配对相对打乱配对降低旧题残差保留率的切换数为 32/32，降低新题残差保留率的切换数为 32/32。真实配对的新题保留率高于旧题的切换数为 14/32，两组答案差之差为正的切换数为 9/32。 [逐切换结果](experiments/cross-loop-prediction-seed11/report/figures/02-residuals.png) · [按物理投影与轮次分解](experiments/cross-loop-prediction-seed11/report/figures/03-layers.png) · [提示和答案位置](experiments/cross-loop-prediction-seed11/report/figures/12-selectivity.png) · [区间与逐项剔除](experiments/cross-loop-prediction-seed11/report/energy_summary.csv)

#### 固定输入因子的梯度分解

补充分析取新任务的 128 条训练样本和末轮交叉熵。$G_{s,\ell}$ 为首轮只观察时 $B_\ell=0$ 处的梯度，$G_{R,\ell}$ 为对应跨轮规则的梯度。对当前轮低秩特征做投影内跨轮、位置和样本共享的线性变换 $M_\ell z_d$，所得梯度为 $G_{s,\ell}M_\ell^\top$。用最小二乘残差占比计算列空间外的梯度能量

$$
\rho_R=\frac{\sum_\ell\min_{M_\ell}\|G_{R,\ell}-G_{s,\ell}M_\ell^\top\|_F^2}
{\sum_\ell\|G_{R,\ell}\|_F^2}.
$$

合计全部 Q、V 投影后，在 32 次切换上等权平均，打乱配对、真实配对、未压缩配对和固定差分的 $\rho_R$ 分别为 1.20%、3.05%、15.15% 和 32.26%。按变换前的 $\sum_\ell\|B_\ell A_\ell\|_F^2$ 对齐幅度，四者沿各自负梯度方向的训练损失一阶下降预测相对首轮只观察分别为 0.759、0.639、0.447 和 0.438。 [分解与复算](experiments/cross-loop-prediction-seed11/report/gradient.md)

#### 在旧题 KL 目标下的干预

每个切换用本次新任务的 128 条训练样本计算一次末轮梯度，固定 $A$，令 $B=-\alpha cG_R$。其中 $c$ 使 $\alpha=1$ 时各投影的 $\sum_\ell\|B_\ell A_\ell\|_F^2$ 与归档的同任务新分支相同。对各规则独立标定 $\alpha$。新任务的归档分支只提供主干预的范数标尺。所有分数均来自开发面板。

以末轮全词表 $\mathrm{KL}(p_{W_i}\Vert p_{\mathrm{probe}})$ 为旧题代价。将每个任务按题分为四折，三折旧题用于标定，剩余一折旧题和同号的新题用于评价。目标为 0.01 nat。网格为 $\{0,1/32,1/16,1/8,1/4,1/2,1,2\}$。在首个向上穿越目标的区间内插值复测，至多再二分四次。只从该区间两端和区间内的复测点中选绝对误差最小者。四折均有区间时纳入整次切换的比较，允许选到零。未达到目标的折不外推。采用 vLLM 进行末轮贪心生成，得到 155,066 条主生成记录，另对新题折拆批复测 27,198 条。 [逐折选择](experiments/cross-loop-prediction-seed11/report/folds.csv) · [标定路径](experiments/cross-loop-prediction-seed11/report/selection.jsonl.gz) · [计数核验](experiments/cross-loop-prediction-seed11/report/audit.json)

下表为真实配对减首轮只观察。两组第 1 轮都只记录状态。留出旧题的两列 KL 单位为 $10^{-3}$ nat。新题 NLL 降幅为锚点减干预，单位为 nat。生成得分差、旧题净变化差和丢分差以百分点计。旧题丢分按题取 $\max(s_{\rm anchor}-s_{\rm probe},0)$，丢分差为正表示真实配对丢分更多。先在任务内按题平均，再对旧任务和切换等权。方括号为任务内按题配对重采样 2,000 次的 95% 百分位区间，给定所选幅度和切换集合。

| 底座与基准 | 切换 | 配对 KL | 对照 KL | 新题 NLL 降幅差 | 新题分差 [95%] | 旧题净分差 | 旧题丢分差 | 拆批新题分差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 7/7 | 10.19 | 10.13 | −0.009 | −0.235 [−0.980, +0.540] | −0.13 | +0.10 | +0.60 |
| Ouro CRG | 9/9 | 9.98 | 10.01 | +0.036 | +0.260 [−0.347, +0.868] | −0.11 | +0.08 | +0.52 |
| Inkling TRACE | 7/7 | 6.69 | 6.87 | +0.036 | −0.337 [−1.028, +0.319] | −0.14 | +0.17 | +0.35 |
| Inkling CRG | 8/9 | 10.27 | 11.00 | −0.146 | +1.562 [0.000, +3.125] | +0.09 | −0.19 | +1.07 |

#### 写入规则与上一轮状态

首轮只观察组从第 2 轮起使用 $z_d$，全轮写入组从第 1 轮起使用 $z_d$。只读当前轮组用未压缩的历史矩按反向回归得到 $L$，以 $Lz_d$ 估计 $z_{d-1}$。同一 $R$ 下有

$$
z_d-Rz_{d-1}=(I-RL)z_d-R(z_{d-1}-Lz_d).
$$

该对照仅保留右侧第一项，将 $(I-RL)A$ 合成当前轮输入因子。各条件独立计算干预方向和幅度。下表按列给出真实配对减每种规则的新题生成分差，单位为百分点。各底座与基准组合中，五个对照使用相同的成对可达切换，数量见上表。

| 底座与基准 | 首轮只观察 | 打乱配对 | 固定差分 | 只读当前轮 | 全轮写入 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | −0.23 | +0.21 | +0.78 | +0.07 | +1.84 |
| Ouro CRG | +0.26 | 0.00 | −3.56 | −0.26 | +0.52 |
| Inkling TRACE | −0.34 | −0.78 | +1.47 | −0.28 | +8.05 |
| Inkling CRG | +1.56 | +0.98 | +1.17 | −1.07 | +3.91 |

下表前四列计数涵盖六种规则。带内为三折标定 KL 在目标的 $\pm2.5\%$ 内。严格正幅度要求真实配对和首轮只观察两组均四折全为正。最后一列单独比较真实配对减只读当前轮，沿用原区间覆盖规则。 [完整对照与逐切换结果](experiments/cross-loop-prediction-seed11/report/overview.md) · [当前轮替代](experiments/cross-loop-prediction-seed11/report/figures/13-cache.png) · [图册](experiments/cross-loop-prediction-seed11/report/figures/mechanism.pdf)

| 底座与基准 | 正幅度折 | 零幅度折 | 未达折 | 带内折 | 严格正幅度切换 | 严格正幅度新题分差 [95%] | 真实配对减只读当前轮 [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 168 | 0 | 0 | 108 | 7/7 | −0.23 [−0.98, +0.54] | +0.07 [−0.50, +0.68] |
| Ouro CRG | 216 | 0 | 0 | 158 | 9/9 | +0.26 [−0.35, +0.87] | −0.26 [−0.95, +0.35] |
| Inkling TRACE | 104 | 64 | 0 | 48 | 4/7 | −0.59 [−1.80, +0.56] | −0.28 [−1.05, +0.46] |
| Inkling CRG | 191 | 17 | 8 | 128 | 7/9 | +1.79 [0.00, +3.57] | −1.07 [−2.05, −0.10] |

Inkling CRG 的第 2 次切换中，真实配对和固定差分各有四折未达。第 5 次切换的新任务为同构字符串，真实配对、首轮只观察、打乱配对、固定差分和只读当前轮相对锚点的新题得分变化分别为 +17.19、+3.91、+6.25、+3.12、+25.78。剔除第 5 次切换后，余下七次中真实配对相对首轮只观察、打乱配对、只读当前轮的分差分别为 −0.11、−0.45、0.00 个百分点。 [逐项剔除](experiments/cross-loop-prediction-seed11/report/paired.csv)

#### 解码与评分敏感性

Ouro 和 Inkling 在 TRACE 首次切换的 FOMC 上各有 128 道新题。两个锚点均有 128 条预测带首尾空白，原分均为 0。真实配对组分别有 72 和 122 条预测只改变了首尾空白。去掉预测首尾空白后用相同计分器复评，Ouro 的锚点与真实配对均答对 58 题，Inkling 的两组均答对 74 题。下表的变化均为真实配对相对锚点的分数变化，单位为百分点。前两列限于 FOMC，后两列对 TRACE 七次切换等权。 [逐题变化计数](experiments/cross-loop-prediction-seed11/report/format.csv) · [分解图](experiments/cross-loop-prediction-seed11/report/figures/14-formatting.png)

| 底座 | FOMC 原分变化 | FOMC 去空白变化 | TRACE 原分变化 | TRACE 去空白变化 |
|---|---:|---:|---:|---:|
| Ouro | +45.31 | 0.00 | +10.14 | +2.97 |
| Inkling | +57.81 | 0.00 | +7.44 | +0.10 |

比较 Torch 和 vLLM 的末 8 个 token 时，四组中三组对数概率最大绝对差超过预设上限。对相同前缀另做固定 4 个续写 token 的核验，四组都在上限内。Inkling CRG 上单条请求与混批请求之间，零干预和真实配对的最大对数概率绝对差为 1.6736 和 2.2285。拆批复测保持幅度和生成设置不变。Inkling CRG 首个切换的两种分批在不同进程中执行。 [数值核验](experiments/cross-loop-prediction-seed11/README.md#数值核验记录) · [逐任务拆批复测](experiments/cross-loop-prediction-seed11/report/figures/10-batch.png)

#### Inkling 的近零干预与固定专家对照

主网格有 81 个条件折选到零。观察到该现象后，追加如下检查。每折若有任一规则选到零，该折六种规则均在 $1/32$ 以下增加 11 个正幅度。触发与选幅仅使用另外三折旧题。触发范围为 TRACE 第 5、6、7 次切换与 CRG 第 4 次切换的全部四折。其他切换沿用原测量。

在受影响的 96 个条件折中，正幅度由 15 折增至 96 折，标定 KL 距目标不超过 2.5% 的折数由 0 增至 49。细化后，留出旧题 KL 为 0.00269 至 0.03137 nat，落在目标上下 2.5% 以内的有 4 折，其中真实配对 3 折、首轮只观察 1 折。96 折的三折标定曲线均至少出现一次随幅度增加而 KL 下降。原先没有上穿区间的 8 折未触发补充测量。四次切换另执行 21,469 条主生成与 2,975 条新题拆批生成。其中 3,492 条零干预结果与同布局的首次生成逐条比较，文本、停止原因和分数均相同。 [补充协议](experiments/cross-loop-prediction-seed11/resolution.md) · [逐折结果](experiments/cross-loop-prediction-seed11/report/resolution/folds.csv) · [复测记录](experiments/cross-loop-prediction-seed11/report/resolution/zero.csv)

下表对 Inkling 全部切换应用补充规则。KL 为留出旧题实测值，单位为 $10^{-3}$ nat。新题 NLL 降幅差以 nat 计。其余分差以百分点计。除最后两列外，对照均为首轮只观察。最后两列是相同切换上真实配对相对打乱配对和只读当前轮的新题生成分差。区间沿用原有配对重采样方法。 [四组口径](experiments/cross-loop-prediction-seed11/report/resolution/overview.md) · [分差与区间](experiments/cross-loop-prediction-seed11/report/resolution/21-effects.png)

| 基准 | 切换 | 配对 KL | 对照 KL | 新题 NLL 降幅差 | 新题分差 [95%] | 旧题净分差 | 拆批新题分差 | 相对打乱配对 | 相对只读当前轮 [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRACE | 7/7 | 9.93 | 9.70 | +0.044 | −0.32 [−1.03, +0.34] | −0.01 | +0.11 | −0.77 | −0.29 [−1.07, +0.45] |
| CRG | 8/9 | 10.20 | 10.26 | −0.147 | +1.56 [0.00, +3.12] | +0.02 | +1.07 | +0.98 | −1.07 [−2.05, −0.10] |

在同一补充网格下，拆批生成时真实配对相对打乱配对的新题分差在 TRACE 为 +0.31、CRG 为 −0.10 个百分点，均与主生成的符号相反。 [按分批方式汇总的配对差](experiments/cross-loop-prediction-seed11/report/response_contrasts.csv)

另按旧任务分解四次切换的结果。真实配对组中，单项最大 KL 占该次切换所有旧任务 KL 之和的 51.8% 至 71.2%。例如 CRG 第 4 次切换，四个旧任务平均 KL 为 0.01071 nat，其中凯撒移位的 KL 为 0.03048 nat，该任务丢分为 0.00 个百分点，净变化为 0.00 个百分点。 [逐任务 KL 与得分](experiments/cross-loop-prediction-seed11/report/resolution/22-tasks.png)

专家选择检查包括以上四次切换以及两个基准的首次切换。对照为首轮只观察。以教师强制方式固定旧题前缀和干预幅度，比较自由选择专家与固定零干预时的专家索引。后者根据当前隐状态重算所选专家的权重。六次切换中，固定专家的零干预均逐元素复现了锚点末轮答案位置的隐藏状态。

下表使用固定幅度 $2^{-10}$。Q/V 改变率是本次写入前后 BF16 数值发生变化的坐标比例。专家集合改变率是相对零干预改变了专家集合的门控调用比例。二者均取自由路由下的计数，按有效输入位置池化。每个位置有 98,304 个受测 Q/V 坐标和 48 次门控调用，后者含首次写入前的 18 次。两类 KL 均按题和旧任务逐级等权，以 $10^{-3}$ nat 计。固定索引同时影响后续各层和各轮的状态。 [三个固定幅度](experiments/cross-loop-prediction-seed11/report/resolution/20-routing.png) · [计数与 KL](experiments/cross-loop-prediction-seed11/report/resolution/routes.csv)

| 切换 | 配对 Q/V % | 配对集合 % | 配对自由 KL | 配对固定 KL | 对照 Q/V % | 对照集合 % | 对照自由 KL | 对照固定 KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TRACE 1 | 0.159 | 8.05 | 4.572 | 0.387 | 0.242 | 8.29 | 4.752 | 0.403 |
| CRG 1 | 0.090 | 6.64 | 1.475 | 0.601 | 0.185 | 6.73 | 1.764 | 0.718 |
| TRACE 5 | 0.061 | 14.07 | 30.992 | 1.317 | 0.093 | 14.53 | 29.246 | 1.445 |
| TRACE 6 | 0.165 | 13.97 | 20.118 | 1.255 | 0.222 | 14.13 | 25.066 | 1.119 |
| TRACE 7 | 0.282 | 15.08 | 41.388 | 2.132 | 0.405 | 15.19 | 39.386 | 1.784 |
| CRG 4 | 0.123 | 7.62 | 20.041 | 1.055 | 0.236 | 7.96 | 19.494 | 0.977 |

在触发补充检查的四次切换中，按两种写入规则共得到八个条件。在 $2^{-10}$ 和 $1/32$ 下，自由选择专家的 KL 在各自八个条件中均高于固定索引。在 $2^{-20}$ 下，四个条件高于、三个等于、一个低于固定索引。

#### 按各折选定的幅度固定专家

细化网格后选中的 96 个幅度都在 $2^{-20}$ 和 $2^{-10}$ 之间。另对四次切换中的真实配对和首轮只观察进行复测。两种规则各自使用其原先在三折旧题上选定的幅度。每个留出折在该规则的同一幅度下分别自由选择和固定专家索引。32 个条件折的自由路由 KL 和 NLL 降幅逐题复现细化网格的留出结果。固定索引时不再标定幅度。

下表列出四折幅度的最小值与最大值，以 $10^{-5}$ 计。专家集合改变率取自由路由下的旧题计数，KL 为留出旧题代价，新题 NLL 降幅为未干预损失减干预损失，二者的单位均为 $10^{-3}$ nat。四次切换的两种规则下，自由路由的旧题 KL 均高于固定索引。该对照只做教师强制前向。 [实际幅度下的结果](experiments/cross-loop-prediction-seed11/report/resolution/23-matched.png) · [逐折计数](experiments/cross-loop-prediction-seed11/report/resolution/matched_folds.csv)

| 切换 | 规则 | 幅度下限 | 幅度上限 | 集合改变 % | 自由 KL | 固定 KL | 新题自由 NLL 降幅 | 新题固定 NLL 降幅 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CRG 4 | 真实配对 | 7.04 | 9.16 | 3.686 | 10.7055 | 0.7144 | 0.7289 | −0.0343 |
| CRG 4 | 首轮只观察 | 3.77 | 4.17 | 3.003 | 10.4657 | 0.6777 | 2.7267 | −0.6591 |
| TRACE 5 | 真实配对 | 6.10 | 6.84 | 8.351 | 11.2597 | 0.6143 | 39.4716 | 0.8604 |
| TRACE 5 | 首轮只观察 | 3.74 | 3.86 | 9.450 | 8.9023 | 0.4676 | 15.5706 | 0.0051 |
| TRACE 6 | 真实配对 | 5.44 | 5.98 | 10.218 | 10.3759 | 0.6171 | 13.0690 | 0.8683 |
| TRACE 6 | 首轮只观察 | 4.19 | 5.50 | 10.944 | 11.2103 | 0.8748 | 2.7450 | −2.6365 |
| TRACE 7 | 真实配对 | 1.51 | 1.92 | 7.198 | 10.6396 | 0.5640 | −1.1206 | −0.0341 |
| TRACE 7 | 首轮只观察 | 1.46 | 1.78 | 8.740 | 8.7733 | 0.7931 | 0.2374 | 0.2953 |

另核对自由路由下的 vLLM 主生成。在 CRG 第 4 次切换和 TRACE 第 5、6 次切换中，共有 297 道新题。六种规则在这些题上的逐题得分均与零干预相同。真实配对在这三次切换中分别改变了 79、7、5 条预测文本，合计 91 条。文本比较保留首尾空白。 [逐任务计数](experiments/cross-loop-prediction-seed11/report/resolution/tasks.csv)

#### 同一切换上的残差与生成得分

在获得生成结果后，按底座、切换编号和新任务关联答案位置的残差与生成得分。与打乱配对相比，真实配对在 9 次切换中对旧题残差保留率的降幅大于对新题的降幅。这 9 次切换均有四折可比的生成结果。真实配对相对打乱配对的新题得分在原网格与细化网格下均为 0 胜、6 平、3 负，切换等权平均分差均为 −0.42 个百分点。拆批复测在原网格为 2 胜、4 平、3 负，细化后为 1 胜、5 平、3 负。该分组为事后描述。 [全部切换](experiments/cross-loop-prediction-seed11/report/resolution/24-joint.png) · [逐切换数据](experiments/cross-loop-prediction-seed11/report/resolution/joint.csv)

### 4.13 训练暴露量与旧任务保留

这一组使用训练种子 101、TRACE Order 1 和 CRG Algorithmic 发布顺序。TRACE 训练池含 7,047 条数据，开发集含 1,683 题。CRG 训练池含 16,000 条数据，开发集含 2,560 题。总预算 $B$ 按监督样本的暴露次数计数，重复访问同一样本也计入。训练池和任务数固定。预算从 1k 开始逐档翻倍，1k 为 1,000 次。每档串行训练均从冻结底座重新开始，混合 LoRA 的不同预算取自同一条训练轨迹。

Ouro 和 Inkling 分别用原生 4 轮和 3 轮，任务监督仅使用最后一轮的交叉熵。Multi-depth Fisher 在每个任务的 Q/V 投影上新增秩 8 的共享 LoRA 分支，Ouro 的标定读出为 2、3、4 轮，Inkling 为 2、3 轮。各预算使用相同开发题，TRACE 按任务原指标等权平均，CRG 按任务等权平均 pass@1。分数均为百分制。

下表列出[原始归档](experiments/long_training_retention/report/archived.csv)中两种训练方式各自的最高开发集分数与所在预算。两列可对应不同预算。混合列在串行最高点处的分数另列。表中数据与前述种子 11 的测试集分开统计。

| 底座 | 基准 | 实测档数 | 串行最高分（预算） | 同预算混合 | 混合最高分（预算） |
| --- | --- | ---: | ---: | ---: | ---: |
| Ouro | TRACE | 10 | 55.70（64k） | 57.20 | 57.96（512k） |
| Inkling | TRACE | 9 | 66.79（32k） | 65.10 | 67.06（64k） |
| Ouro | CRG | 10 | 54.73（512k） | 56.05 | 56.05（512k） |
| Inkling | CRG | 10 | 51.99（256k） | 52.89 | 52.89（256k） |

混合训练持续更新一套秩 8 的 Q/V LoRA。串行训练每项任务增加一个分支。两种方式的监督样本暴露量对齐，累计适配器容量不同。在原机上，以相同预算配对，Ouro TRACE 从 64k 到 256k、Inkling TRACE 从 32k 到 256k，串行减混合的分差分别变化 −3.14 [−5.88, −0.45] 和 −3.37 [−6.11, −0.71] 分。Ouro CRG 从 128k 到 256k，串行上升 0.62、混合上升 4.22，串行减混合的分差变化 −3.59 [−5.20, −1.99]。区间按下述提示簇配对计算。

记 $R_{k,i}(B)$ 为在总预算为 $B$ 的训练轨迹中刚完成第 $k$ 项时对第 $i$ 项的开发集得分，$T$ 为任务数。定义

$$
A(B)=\frac{1}{T}\sum_{i=1}^{T} R_{i,i}(B),\qquad
P(B)=\frac{1}{T}\sum_{i=1}^{T} R_{T,i}(B),\qquad
F(B)=\frac{1}{T}\sum_{i=1}^{T} \big[R_{i,i}(B)-R_{T,i}(B)\big].
$$

$A$ 平均不同任务刚学完时的得分，$P$ 是最终模型的宏平均。$F$ 表示后续任务学习造成的净分差，负值表示后续学习后得分提高。最后一项的差为零。仅对旧任务平均时的净遗忘为 $TF/(T-1)$。用高预算减低预算，各组差值满足 $\Delta P=\Delta A-\Delta F$。

原始终点来自 RTX 5090。用各任务边界保留的 Q/V 因子摘要核验权重前缀，在 A800 上以原生贪心生成同时复测即时与终点表现，无训练更新。复测包含 39 条 Multi-depth Fisher 轨迹和 17 条静态 InfLoRA 轨迹。连同其中 9 条轨迹的中间阶段，合计 1,217 个阶段与任务组合、294,301 条回答。本节末尾另列原机静态 InfLoRA 的阶段记录，独立于这批本机生成。

以原机串行终点选择参照预算。下文以 $S$ 表示原机串行终点，分解采用同一评测环境的 $A,P$。按任务分层重采样提示簇 20,000 次，两个预算和评测时点共享抽样，方括号中列出配对差分的 95% 分位区间。区间对应给定训练轨迹与参照预算的开发题抽样变化。

**训练预算与分差。** TRACE 分别以原串行曲线各自的最高点为参照，列出之后的所有实测预算。CRG 统一比较 256k 与 512k。Ouro 在 CRG 的最高点为 512k，未观测到该点之后的预算。ΔF 为正表示旧任务的净保留变差。

| 底座及基准 | 预算 | 原机 ΔS | 本机 ΔP | 即时 ΔA | 净遗忘 ΔF |
| --- | --- | ---: | ---: | ---: | ---: |
| Ouro × TRACE | 64k → 128k | −2.14 | −1.76 [−3.84, 0.32] | −1.39 [−3.58, 0.80] | +0.37 [−1.61, 2.39] |
| Ouro × TRACE | 64k → 256k | −3.03 | −2.56 [−4.67, −0.45] | −1.78 [−3.69, 0.10] | +0.78 [−1.02, 2.52] |
| Ouro × TRACE | 64k → 512k | −0.73 | −1.08 [−3.12, 0.92] | +2.37 [0.46, 4.31] | +3.46 [1.48, 5.48] |
| Inkling × TRACE | 32k → 64k | −1.15 | −1.17 [−2.69, 0.34] | −0.43 [−1.90, 1.05] | +0.74 [−0.52, 2.00] |
| Inkling × TRACE | 32k → 128k | −0.80 | −0.84 [−2.67, 1.00] | +0.52 [−1.15, 2.20] | +1.36 [−0.09, 2.86] |
| Inkling × TRACE | 32k → 256k | −3.05 | −3.56 [−5.65, −1.54] | −2.15 [−4.07, −0.29] | +1.41 [−0.28, 3.11] |
| Ouro × CRG | 256k → 512k | +0.59 | +0.31 [−0.86, 1.48] | −0.31 [−1.41, 0.82] | −0.62 [−1.48, 0.23] |
| Inkling × CRG | 256k → 512k | −0.66 | −0.23 [−1.52, 1.02] | +1.33 [0.12, 2.54] | +1.56 [0.51, 2.62] |

从 256k 到 512k，Ouro 在 TRACE 的即时得分从 54.17 上升至 58.32，净遗忘从 1.03 增至 3.70，终点得分从 53.14 上升至 54.62。Inkling 在 CRG 的净遗忘从 −0.82 变为 +0.74。把逐题得分相对即时得分的减少和增加分开统计，该组的丢分增加 0.74 分，得分减少 0.82 分。

在两组 TRACE 从各自最高点至 256k 的比较中，净遗忘增加量与即时分下降量之差为 $\Delta F+\Delta A$。Ouro 为 −1.00 [−4.04, 2.00]，Inkling 为 −0.74 [−3.66, 2.13]。

**留出题上的分差。** 在每个任务内按提示簇随机对半划分，用一半题在目标预算之前的实测档位中按原机串行分数选最高点，在另一半题计算目标与所选档位的分差。划分 2,000 次，每次交换两半，报告 4,000 个方向的平均值。这些划分共享开发题。下表列出 TRACE，[全部七组](docs/studies/long-training-retention/README.md#用一半题选峰在另一半题测量变化)同时包含 CRG。

| 底座 | 目标预算 | 最常选的参照（次数） | 原机 ΔS | 本机 ΔP | 即时 ΔA | 净遗忘 ΔF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro | 256k | 64k（2,588） | −2.24 | −1.96 | −1.23 | +0.73 |
| Ouro | 512k | 64k（2,586） | +0.07 | −0.48 | +2.92 | +3.40 |
| Inkling | 256k | 32k（3,047） | −2.49 | −3.05 | −1.99 | +1.06 |

[完整预算曲线](experiments/long_training_retention/report/figures/all-budgets.pdf)中，Ouro CRG 的净遗忘在 8k 达到 3.40 分。该预算的 binary_matrix 即时为 59.77，最终为 19.14，107 题由对转错、3 题由错转对。该任务在 16k、32k、64k 的净遗忘分别为 29.30、1.56、−2.73 分。

**固定翻倍区间。** 同样的任务划分下，固定比较 128k 与 256k。Inkling 在 CRG 上的原机与本机终点变化方向不同。该项的 $\Delta(P-S)$ 为 −1.02 分。

| 底座及基准 | 原机 ΔS | 本机 ΔP | 即时 ΔA | 净遗忘 ΔF |
| --- | ---: | ---: | ---: | ---: |
| Ouro × TRACE | −0.90 | −0.80 [−3.10, 1.50] | −0.39 [−2.53, 1.79] | +0.42 [−1.84, 2.68] |
| Inkling × TRACE | −2.25 | −2.73 [−4.77, −0.72] | −2.67 [−4.65, −0.80] | +0.06 [−1.79, 1.88] |
| Ouro × CRG | +0.62 | +0.55 [−0.66, 1.76] | +1.91 [0.74, 3.09] | +1.37 [0.55, 2.23] |
| Inkling × CRG | +0.27 | −0.74 [−1.95, 0.47] | −2.07 [−3.28, −0.86] | −1.33 [−2.27, −0.43] |

**共同答对子集。** 仅对二值评分的旧任务，取两档预算下刚学完均答对的同一批题，统计最终失答数。TRACE 覆盖五项任务，CRG 覆盖九项旧任务，部分任务的交集可为空。下表按题合并，比例变化以百分点计。新增和恢复分别指低预算终点答对而高预算答错，以及相反方向的变化。各行的题目交集分别确定。

| 底座及基准 | 预算 | 共同答对 | 终点失答 | 新增 | 恢复 | 失答率变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ouro × TRACE | 64k → 256k | 544 | 13 → 34 | 31 | 10 | +3.86 [1.62, 6.13] |
| Ouro × TRACE | 64k → 512k | 564 | 17 → 42 | 38 | 13 | +4.43 [1.99, 6.97] |
| Inkling × TRACE | 32k → 256k | 636 | 8 → 30 | 29 | 7 | +3.46 [1.69, 5.33] |
| Ouro × CRG | 256k → 512k | 1,067 | 36 → 23 | 20 | 33 | −1.22 [−2.57, 0.09] |
| Inkling × CRG | 256k → 512k | 956 | 17 → 26 | 25 | 16 | +0.94 [−0.32, 2.25] |

在 MeetingBank 上，Ouro 从 64k 到 256k 的即时分变化为 −2.39，净遗忘变化为 +7.59 [4.99, 10.20]。Inkling 从 32k 到 256k 的即时分变化为 −0.13，净遗忘变化为 +4.29 [2.22, 6.35]。各自去掉 MeetingBank 并对其他七项重新平均，净遗忘变化分别为 −0.19 和 +1.00。

**固定长程题集。** 在上述两两比较之后，另取同一底座和基准从 32k 到末档、每档即时均能答对的二值旧题。Ouro TRACE 的 464 题从 64k 到 256k 的失答数从 7 增至 18，512k 时为 22。Inkling TRACE 的 576 题从 32k 到 256k 的失答数从 5 增至 20。按各任务完整题数与总任务数折算，这两组到 256k 的固定题失答对 $\Delta F$ 分别贡献 +0.54 [0.15, 0.98] 与 +1.27 [0.47, 2.32] 分。两组同题在原机归档串行终点的错题数分别从 7 增至 16、从 2 增至 17。CRG 从 256k 到 512k 的本机失答数在 Ouro 的 823 题上从 5 增至 6，在 Inkling 的 789 题上从 3 增至 8。各组按本机即时分单独选题。

**相邻任务边界。** 在看到终点对比后，对九条 Multi-depth Fisher 轨迹补评中间阶段的已学任务。下表在最后一项训练前后，固定评测相同的前 $T-1$ 项。TRACE 的末项为 20Minuten，CRG 为 ab。末阶段净损失变化等于高预算组旧任务分数在该阶段的降幅减去低预算组的降幅。第一列区间逐项计算。另对五组预算中的全部 39 个非首阶段，按配对重采样的最大标准化绝对偏差计算同时区间，均为 95% 水平。

| 底座及基准 | 预算 | 低预算末项前 → 后 | 高预算末项前 → 后 | 末阶段净损失变化与逐项区间 | 同时区间 |
| --- | --- | ---: | ---: | ---: | ---: |
| Ouro × TRACE | 64k → 256k | 58.01 → 58.04 | 57.16 → 55.16 | +2.03 [0.03, 4.05] | [−1.29, 5.34] |
| Ouro × TRACE | 64k → 512k | 58.01 → 58.04 | 59.60 → 56.73 | +2.89 [0.46, 5.36] | [−1.15, 6.93] |
| Inkling × TRACE | 32k → 256k | 70.74 → 70.52 | 68.55 → 66.45 | +1.87 [0.15, 3.71] | [−1.06, 4.80] |
| Ouro × CRG | 256k → 512k | 49.87 → 49.48 | 49.83 → 49.61 | −0.17 [−0.91, 0.56] | [−1.38, 1.03] |
| Inkling × CRG | 256k → 512k | 46.61 → 46.61 | 46.61 → 46.27 | +0.35 [−0.69, 1.39] | [−1.38, 2.08] |

在 TRACE 的三个预算对比中，末阶段均为旧任务净损失增加最多的阶段。39 项同时区间均包含零。上述测量使用固定顺序，任务身份与位置随同一训练轨迹共同变化。

#### 同预算混合训练与静态 InfLoRA

[原机归档](https://github.com/ivowang/LoopLoRA/tree/52575ccb4d9ad397fe16dc1914c8abca2402f30a/experiments/inflora_scaling)中，64k、128k、256k 共覆盖 12 个底座、基准和预算组合。7 组有完整的阶段矩阵，3 组的顺序训练只发布了终点，2 组仅有混合对照。下表仅列完整轨迹。两档 Ouro CRG 与[首批原机归档](experiments/long_training_retention/report/inflora-ouro-crg/README.md)重合，计作同一组训练。此处所有数值来自原机评测。

令 $M_i$ 为同一总预算下混合 LoRA 终点在任务 $i$ 的得分，$A_i=R_{i,i}$，$P_i=R_{T,i}$。保留正负号，有

$$
M_i-P_i = (M_i-A_i) + (A_i-P_i).
$$

第一项在该任务刚学完时测量，第二项是之后的净损失。混合模型在训练过程中可以访问全部任务。首个任务没有历史约束，末任务的 $A_i=P_i$。表中的 $A$ 在同一总预算的一条轨迹内取各任务边界读出。

| 底座和基准 | 预算 | 混合 M | 即时 A | 最终 P | M − A | A − P | M − P |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro TRACE | 128k | 56.747 | 55.234 | 54.907 | +1.514 | +0.327 | +1.841 |
| Ouro TRACE | 256k | 57.304 | 52.945 | 51.046 | +4.360 | +1.899 | +6.258 |
| Ouro CRG | 64k | 49.062 | 47.188 | 47.266 | +1.875 | −0.078 | +1.797 |
| Ouro CRG | 128k | 50.977 | 50.469 | 50.234 | +0.508 | +0.234 | +0.742 |
| Ouro CRG | 256k | 55.195 | 55.000 | 54.883 | +0.195 | +0.117 | +0.312 |
| Inkling CRG | 128k | 52.031 | 50.273 | 50.586 | +1.758 | −0.312 | +1.445 |
| Inkling CRG | 256k | 52.891 | 50.156 | 49.883 | +2.734 | +0.273 | +3.008 |

按预算配对，256k 减 128k 的结果如下。净遗忘变化 $\Delta F$ 是逐题丢分的变化减去逐题得分的变化。各列先用未舍入的分数计算，再分别显示。区间沿用本节的提示簇抽样。

| 底座和基准 | ΔP | ΔA | ΔF | Δ丢分 | Δ得分 |
|---|---:|---:|---:|---:|---:|
| Ouro TRACE | −3.86 [−6.19, −1.64] | −2.29 [−4.55, −0.07] | +1.57 [−0.80, +3.89] | +0.72 | −0.85 |
| Ouro CRG | +4.65 [+3.36, +5.90] | +4.53 [+3.24, +5.78] | −0.12 [−0.82, +0.59] | +0.16 | +0.27 |
| Inkling CRG | −0.70 [−1.95, +0.55] | −0.12 [−1.37, +1.09] | +0.59 [−0.23, +1.41] | +0.47 | −0.12 |

**Ouro TRACE 的 256k 分项。** 前一阶段为 $R_{i-1,i}$，段内增益为 $A_i-R_{i-1,i}$。首项缺少冻结底座读出。分数使用各任务的正式计分器，按任务宏平均。

| 评测任务 | 题数 | 前一阶段 | 段内增益 | 混合 M | 即时 A | 最终 P | M − A | A − P | M − P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C-STANCE | 256 | — | — | 50.00 | 43.75 | 41.41 | +6.25 | +2.34 | +8.59 |
| FOMC | 256 | 24.22 | +46.09 | 66.02 | 70.31 | 71.09 | −4.30 | −0.78 | −5.08 |
| MeetingBank | 256 | 0.09 | +50.88 | 54.86 | 50.96 | 39.50 | +3.90 | +11.46 | +15.36 |
| Py150 | 256 | 21.91 | +26.19 | 48.16 | 48.11 | 49.13 | +0.06 | −1.02 | −0.96 |
| ScienceQA | 256 | 17.97 | +60.94 | 90.62 | 78.91 | 76.95 | +11.72 | +1.95 | +13.67 |
| NumGLUE-cm | 41 | 0.00 | +46.34 | 63.41 | 46.34 | 46.34 | +17.07 | 0.00 | +17.07 |
| NumGLUE-ds | 162 | 12.35 | +33.95 | 45.68 | 46.30 | 45.06 | −0.62 | +1.23 | +0.62 |
| 20Minuten | 200 | 36.18 | +2.71 | 39.68 | 38.89 | 38.89 | +0.79 | 0.00 | +0.79 |

从 128k 到 256k，ScienceQA 在本任务训练前低 3.91 分，段内多增 1.56 分，即时分低 2.34 分。NumGLUE-cm 的对题数从 24 → 27 变为 19 → 19。两档均有 2 题由对转错，反向转变从 5 题降至 2 题。该项的终点差为 −19.51 分，除以任务数后为 −2.44 分。剔除该列后，另外七项的平均终点差为 −1.62 分。

MeetingBank 从即时到最终的降幅分别为 5.94 和 11.46 分。只看第八项 20Minuten 训练前后，128k 从 47.64 到 45.36，256k 从 47.32 到 39.50，末阶段变化的跨档差为 −5.54 [−8.08, −2.97]。仅取两档四次输出均自然结束的 156 题，末阶段变化分别为 −2.35 和 −6.37，跨档差为 −4.02 [−7.41, −0.60]。该子集按生成结果选取。任务及区间为查看数据后选取，区间逐项计算。

[高预算 InfLoRA 分项表](experiments/long_training_retention/report/inflora-budgets/README.md) · [阶段矩阵](experiments/long_training_retention/report/inflora-budgets/stages.csv) · [逐项剔除](experiments/long_training_retention/report/inflora-budgets/task-changes.csv) · [末任务前后](experiments/long_training_retention/report/inflora-budgets/last-transition.csv)

#### 256k 的同预算分差与原机复测

汇总两种方法在 256k 的完整即时和终点记录。$S$ 表示原机顺序终点，$M$ 表示同一设备上的混合终点。Multi-depth Fisher 的 $A$ 与 $P$ 均使用本机复测，因此 $M-A$ 含跨设备差异。静态 InfLoRA 的 $A$、$P$ 使用原机测量，$P$ 与 $S$ 共用同一批输出。各列在舍入前满足 $M-S=(M-A)+(A-P)+(P-S)$。单任务和均值的分差均在同一道题上配对。

| 底座和基准 | 方法 | M − A | 净遗忘 A − P | 复测差 P − S | 原机差 M − S |
|---|---|---:|---:|---:|---:|
| Ouro TRACE | InfLoRA | +4.36 [+1.99, +6.77] | +1.90 [+0.39, +3.40] | 0.00 | +6.26 |
| Ouro TRACE | Multi-depth Fisher | +3.14 [+1.00, +5.33] | +1.03 [−0.59, +2.60] | +0.47 | +4.64 |
| Inkling TRACE | Multi-depth Fisher | +0.83 [−1.44, +3.08] | +1.34 [−0.08, +2.82] | −0.50 | +1.68 |
| Ouro CRG | InfLoRA | +0.20 [−1.05, +1.45] | +0.12 [−0.43, +0.66] | 0.00 | +0.31 |
| Ouro CRG | Multi-depth Fisher | −0.55 [−1.68, +0.59] | +1.41 [+0.78, +2.03] | +0.20 | +1.05 |
| Inkling CRG | InfLoRA | +2.73 [+1.52, +3.95] | +0.27 [−0.35, +0.90] | 0.00 | +3.01 |
| Inkling CRG | Multi-depth Fisher | +2.46 [+1.25, +3.67] | −0.82 [−1.56, −0.12] | −0.74 | +0.90 |

Ouro TRACE 的 $(M-A)-(A-P)$ 在静态 InfLoRA 和 Multi-depth Fisher 上分别为 +2.46 [−0.72, +5.67] 和 +2.11 [−0.92, +5.28]。同预算的 MeetingBank 从刚学完到最终分别下降 11.46 和 10.77 分，Inkling TRACE 的 Multi-depth Fisher 下降 4.76 分。Ouro CRG 上静态 InfLoRA 相对混合终点在 string_manipulation 低 7.42 分，在 binary_alternation 高 5.86 分。

按 §4.8 的逐题正差分解，256k 下 Ouro TRACE 的混合终点相对静态 InfLoRA 的单侧优势为 12.60 分，反方向为 6.34 分。混合侧有 3.13 分是 InfLoRA 即时已得、最终丢失的部分，占 24.9% [19.3, 31.5]。MeetingBank 按分值区间计为 61.9%。ScienceQA 按题数计为 13/41，即 31.7%。Ouro CRG 的 2,560 题中，混合对且 InfLoRA 最终错 135 题，其中 InfLoRA 即时对 15 题。InfLoRA 最终对且混合错 127 题。十项合计混合净多答对 8 题，其中末项 ab 多 11 题，前九项少 3 题。

[分项图和区间](experiments/long_training_retention/report/learning-gaps/task-gaps.pdf) · [逐题正差](experiments/long_training_retention/report/learning-gaps/paths-by-task.csv) · [Ouro TRACE](experiments/long_training_retention/report/learning-gaps/ouro-trace.md) · [Inkling TRACE](experiments/long_training_retention/report/learning-gaps/inkling-trace.md) · [Ouro CRG](experiments/long_training_retention/report/learning-gaps/ouro-crg.md) · [Inkling CRG](experiments/long_training_retention/report/learning-gaps/inkling-crg.md)

#### 只用已见任务进行混合训练的对照

在 Ouro CRG 上，另取普通 LoRA 只混合前 $i$ 项的模型，在第 $i$ 项上的分数记为 $C_i$。它与静态 InfLoRA 的即时读出 $A_i$ 匹配已见任务、每项的样本暴露量、监督 token 和更新步数。不同 $i$ 分别从底座训练，$C_i$ 的均值由十个模型组成。$M_i$ 仍为混合全部十项的终点。按题分解 $M-P=(M-C)+(C-A)+(A-P)$。$C-A$ 同时包含训练顺序、参数化、优化和标定差异。

| 完整预算 | M | C | A | P | M − C | C − A 与配对 95% 区间 | A − P |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4k | 26.99 | 26.52 | 25.82 | 25.86 | +0.47 | +0.70 [−0.82, +2.27] | −0.04 |
| 16k | 42.54 | 42.58 | 41.25 | 41.29 | −0.04 | +1.33 [−0.08, +2.73] | −0.04 |
| 64k | 49.06 | 47.27 | 47.19 | 47.27 | +1.80 | +0.08 [−1.29, +1.48] | −0.08 |
| 128k | 50.98 | 53.63 | 50.47 | 50.23 | −2.66 | +3.16 [+1.91, +4.41] | +0.23 |
| 256k | 55.20 | 56.25 | 55.00 | 54.88 | −1.05 | +1.25 [+0.08, +2.38] | +0.12 |

在 128k 档的第二项 binary_alternation 上，$C_i$ 和 $A_i$ 累计暴露量均为 25,600 次（每项 12,800 次），得分为 67.97 和 41.02。全任务混合 $M_i$ 为 35.55，顺序终点 $P_i$ 为 40.23。去掉此项，其余九项的 $C-A$ 均值为 +0.52。256k 档的第九项 string_manipulation 上，$C_i$ 为 57.81，$A_i$ 为 47.66，$P_i$ 为 47.27。去掉此项，其余九项的 $C-A$ 均值为 +0.26。两项均在查看数据后选取。

[五档十任务的对照](experiments/long_training_retention/report/learning-gaps/prefix.md) · [两种参照下的逐任务分差图](experiments/long_training_retention/report/learning-gaps/prefix.pdf) · [配对区间和逐项剔除](experiments/long_training_retention/report/learning-gaps/prefix-by-task.csv)

#### 顺序 LoRA 与静态 InfLoRA 在同一批开发题上的得失

Ouro × CRG 的 256k [历史训练](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e/experiments/inflora_scaling)中，顺序 LoRA 的即时与终点正确题数为 1,402 和 664，期间 770 题由对变错，32 题由错变对。静态 InfLoRA 对应 1,408 和 1,405 题，26 题由对变错，23 题由错变对。分母均为 2,560。

另将两种方法的历史训练与[本机重训](experiments/loop_adam/report/README.md)按题目 ID 对齐。两次均使用种子 101。事后取既有上一阶段又有后续训练的第 2–9 项。四条轨迹在学习该任务前都答错、刚学完都答对的有 634 题。终点两次 InfLoRA 都答对且两次 LoRA 都答错的有 429 题，反向为 0 题。429 题中 binary_matrix 占 208 题，rotate_matrix 占 146 题。[各任务计数与筛选条件](docs/studies/long-training-retention/headroom.md) · [逐题对错](docs/studies/long-training-retention/ouro-crg-answers.csv.gz)

#### 逐题选择已有回答的分数

对任务 $i$ 的题目 $q$，令 $r_{k,i,q}$ 为顺序训练第 $k$ 项结束后的逐题分。分别在两次读出以及从该任务结束起的全部阶段中取逐题最高分。

$$
J_{i,q}=\max(r_{i,i,q},r_{T,i,q}),\qquad
K_{i,q}=\max_{i\le k\le T} r_{k,i,q}.
$$

$J-P$ 是从即时到最终逐题丢掉的分数之和按题和任务归一化后的值，同时保留最终新增的得分。$K-J$ 为只在中间阶段出现的额外分数。两者均使用参考答案逐题选择，无法对应到同一模型。不同任务可供选择的阶段数不同。没有使用本项训练过程中的检查点。下表为种子 101、256k 的静态 InfLoRA，区间按同题配对重抽。

| 底座和基准 | 最终 P | 两次读出 J | 各阶段 K | 混合 M | M − J | M − K |
|---|---:|---:|---:|---:|---:|---:|
| Ouro TRACE | 51.05 | 55.84 | 56.96 | 57.30 | +1.46 [−0.95, +3.92] | +0.35 [−2.05, +2.79] |
| Ouro CRG | 54.88 | 55.90 | 56.45 | 55.20 | −0.70 [−1.91, +0.51] | −1.25 [−2.50, 0.00] |
| Inkling CRG | 49.88 | 51.25 | 52.58 | 52.89 | +1.64 [+0.43, +2.85] | +0.31 [−0.90, +1.52] |

Inkling CRG 的混合终点答对 1,354 题，InfLoRA 终点答对 1,277 题。保留终点全部得分，再加上即时对、最终错的 35 题，共 1,312 题。另有 34 题即时与最终都答错、其间至少一次答对。分别为 binary_alternation 16 题、jugs 13 题、isomorphic_strings 4 题、base_conversion 1 题。其中 21 题只答对一次，5 题多次答对但不相邻，8 题至少连续两个任务边界答对。

[逐题选择的定义与分表](experiments/long_training_retention/report/learning-gaps/paths.md) · [任务级区间](experiments/long_training_retention/report/learning-gaps/paths-by-task.csv)

#### CRG 256k 的逐题交集

在混合终点答对、顺序终点答错的题上，依次区分即时答对、仅在中间阶段答对、从即时至终点均未答对的题。反向列为混合终点答错、顺序终点答对的题。各组使用相同的 2,560 道开发题。混合和静态 InfLoRA 使用原机读出，Multi-depth Fisher 使用 A800 复测。

| 底座 | 顺序方法 | 即时对 | 仅中间对 | 均未对 | 混合独有 | 反向 | 净差 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ouro | InfLoRA | 15 | 4 | 116 | 135 | 127 | +8 |
| Ouro | Multi-depth Fisher | 36 | 6 | 91 | 133 | 111 | +22 |
| Inkling | InfLoRA | 23 | 19 | 131 | 173 | 96 | +77 |
| Inkling | Multi-depth Fisher | 19 | 20 | 109 | 148 | 106 | +42 |

Ouro 上混合答对的 1,413 题中，35 题在两种顺序方法的所有上述读出中均未答对。Inkling 上为 47/1,354。混合答错、两种顺序方法最终都答对的题数分别为 69 和 40。

以第七项 jugs 为例，Inkling 上混合答对 112 题，静态 InfLoRA 从该项训练结束至最终依次答对 86、89、88、84 题。四次答对题的并集有 112 题，其中 75 题也在混合终点答对。即时到最终有 15 题由对转错，13 题由错转对。Ouro 的混合终点答对 87 题，InfLoRA 依次答对 96、100、98、94 题。

两底座的上述 2,560 份 jugs 输出均通过格式检查并自然结束。对每份输出固定其实际动作总数，在水量状态图上求达到目标还需的最少动作数，记录余下动作数首次不足的位置。Inkling 上混合对、InfLoRA 最终错有 56 题，反向有 28 题。将前一组的错误类型计数减去后一组，动作总数本已不足、第 1、2、3 及第 4 步起首次不足的净题数依次为 +5、+11、+2、+10 和 0。Ouro 对应为 −1、−7、+3、+2 和 −4。这里的步数指倒水动作，分组在查看结果后选取。

[逐项分解和动作核验](experiments/long_training_retention/report/learning-gaps/crg-histories.md) · [逐题交集图](experiments/long_training_retention/report/learning-gaps/crg-histories.pdf) · [动作位置与最短解长度](experiments/long_training_retention/report/learning-gaps/jugs-actions.csv)

[完整预算与阶段表](experiments/long_training_retention/report/overview.md) · [比较区间与阶段测量](docs/studies/long-training-retention/README.md) · [固定题失答率](experiments/long_training_retention/report/figures/fixed-cohort.pdf) · [推理与统计代码](experiments/long_training_retention/README.md) · [TRACE 逐任务分解](experiments/long_training_retention/report/figures/trace-tasks.pdf) · [Ouro 末档](experiments/long_training_retention/report/figures/trace-last.pdf) · [CRG 逐任务分解](experiments/long_training_retention/report/figures/crg-tasks.pdf)

### 4.14 跨轮工作记忆与适配器联合训练

三种配置在两个底座、两个基准上分别从冻结底座与零初始化的 $M$ 开始训练。联合配置同步更新控制器与当期 Q/V 适配器。工作记忆的历史约束只作用于控制器。相同的训练样本、批次和任务顺序下，联合训练比单独训练适配器多 1,572,864 个可训练参数（Ouro）或 829,440 个可训练参数（Inkling），另需一次冻结的提示特征提取。工作记忆各组和 Inkling 的原始基线均采用 vLLM eager 模式。Ouro 原始基线使用 vLLM 默认执行模式。表 1 保留原始基线的归档成绩。12 条轨迹共含 108 个训练阶段、31,320 次优化和 17,921,316 个监督 token。按每个训练阶段评测全部任务，共计 984 个单元格，逐题复算 614,112 条生成记录。 [阶段矩阵](experiments/working_memory/report/overview.md) · [逐项成绩](experiments/working_memory/report/cells.csv) · [训练预算](experiments/working_memory/report/results.csv)

下表每格按即时分、BWT 的顺序列出。前者为各任务刚学完时的平均分。后者为前 $T-1$ 个任务从各自刚学完到最终阶段的平均变化，单位为百分点。表 1 的最终分为两者按 $F=I+(T-1)\mathrm{BWT}/T$ 合成的结果，差值均由未舍入记录计算。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| Ours | 43.36 / −0.90 | 18.600 / −0.361 | 30.73 / −0.47 | 16.150 / −0.111 |
| Ours + LoRA | 58.26 / −25.26 | 49.900 / −20.333 | 65.38 / −45.18 | 46.950 / −20.222 |
| Ours + InfLoRA | 56.42 / −0.50 | 44.925 / +0.389 | 63.47 / +0.13 | 48.225 / +0.111 |

#### 同一推理模式下的联合训练分差

Ouro 复用 LoRA 和 InfLoRA 原有的 36 个训练检查点，将工作记忆控制器固定为零，使用与联合组相同的 vLLM eager 评测路径重新生成 204,704 条预测。未重新训练适配器。复测相对原始归档的最终分差介于 −0.072 和 +0.050 个百分点之间。Inkling 直接使用原有 eager 结果。 [四张复测矩阵与文本变化](experiments/working_memory/report/ouro-eager/README.md) · [相对原归档与同模式对照的分差](experiments/working_memory/report/matched.csv)

表中差值均为联合训练减单独训练适配器，单位为百分点。后续贡献为 $(T-1)\Delta\mathrm{BWT}/T$，与即时差相加得到最终差。旧任务最终差只对前 $T-1$ 项任务在最后一个检查点上的分差取平均。每项任务内按截断后相同的提示 token 序列聚类，保持各方法和时点的配对关系，重抽 2,000 次。最终差及旧任务最终差后的方括号为各自的 2.5% 与 97.5% 分位数。区间固定当前任务流、训练检查点与生成结果，未校正多重比较。

| 底座和基准 | 适配器 | 单独训练 | 联合训练 | 最终差 [95% 区间] | 即时差 | 后续贡献 | 旧任务最终差 [95% 区间] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | LoRA | 42.136 | 36.161 | −5.975 [−7.767, −4.191] | +0.369 | −6.344 | −6.846 [−8.870, −4.815] |
| Ouro TRACE | InfLoRA | 55.962 | 55.983 | +0.021 [−1.274, +1.359] | +0.267 | −0.246 | −0.047 [−1.525, +1.451] |
| Ouro CRG | LoRA | 26.750 | 31.600 | +4.850 [+3.800, +5.950] | +4.575 | +0.275 | +1.139 [+0.138, +2.250] |
| Ouro CRG | InfLoRA | 43.650 | 45.275 | +1.625 [+0.650, +2.675] | +1.250 | +0.375 | −0.778 [−1.667, +0.139] |
| Inkling TRACE | LoRA | 22.888 | 25.845 | +2.957 [+2.564, +3.365] | +0.056 | +2.901 | +3.344 [+2.915, +3.776] |
| Inkling TRACE | InfLoRA | 64.242 | 63.592 | −0.650 [−1.561, +0.255] | −0.523 | −0.127 | −0.854 [−1.894, +0.160] |
| Inkling CRG | LoRA | 30.625 | 28.750 | −1.875 [−3.200, −0.575] | −1.325 | −0.550 | +0.389 [−0.972, +1.750] |
| Inkling CRG | InfLoRA | 47.925 | 48.325 | +0.400 [−0.425, +1.225] | +0.175 | +0.225 | −0.472 [−1.222, +0.278] |

[分差与区间图](experiments/working_memory/report/joint-effects.pdf) · [即时分和最终分图](experiments/working_memory/report/immediate-final.pdf) · [逐任务轨迹](experiments/working_memory/report/trajectories.html) · [逐题变化及配对区间](experiments/working_memory/report/paired.md) · [旧任务未舍入区间](experiments/working_memory/report/old-final-intervals.csv)

#### 末任务和旧任务

在 CRG 上，Ours + InfLoRA 相对 InfLoRA 的最终答对题数在 Ouro 上增加 65 题，其中最后一项 ab 增加 93 题，前九项合计减少 28 题。Inkling 上共增加 16 题，ab 增加 33 题，前九项合计减少 17 题。各任务测试题数均为 400。

固定前九项任务的 3,600 道题，比较每个方法自身刚学完和最终的答题状态。Ouro 上 InfLoRA 有 18 题由对变错、17 题由错变对，Ours + InfLoRA 分别为 27 题和 41 题。Inkling 上 InfLoRA 分别为 26 题和 21 题，Ours + InfLoRA 分别为 25 题和 29 题。 [两种比较的逐题统计](experiments/working_memory/report/paired.md) · [旧任务和末任务分解](experiments/working_memory/report/old-tasks.md)

#### TRACE 的整串匹配

在四个整串匹配任务的 2,902 道题中，Ours + LoRA 最终生成以换行结尾的题数在 Ouro 和 Inkling 上分别为 1,416 和 2,024。对这四项任务的预测和参考答案去掉首尾空白，保持其余四项任务计分不变。Ouro 上 LoRA 与 Ours + LoRA 的最终 OP 分别由 42.14、36.16 变为 46.25、48.61。Inkling 上分别由 22.89、25.85 变为 53.90、53.92。两种底座的 InfLoRA 与 Ours + InfLoRA 的最终 OP 均未改变。表 1 和本节的配对区间使用原始严格计分。 [格式敏感性及完整计数](experiments/working_memory/report/format.md)

#### 历史约束与控制器输出

从第二项任务开始，12 条轨迹共 27,630 次参数更新，其中 26,797 次（96.99%）将候选控制器投影回约束集。各轨迹的投影比例在 88.9% 到 99.6% 之间。用每个历史任务的训练键二阶矩和对应阶段的控制器分别复算，96 个有历史的阶段在末步均使用了超过 99.99% 的平方预算，且未超过上限。该预算度量 $b,a,\ell$ 的累计漂移。 [逐阶段投影、预算和系数](experiments/working_memory/report/controller.csv)

固定各轨迹的最终控制器，令 $v=[b;a]$，对任务等权、任务内训练提示等权取期望。以总均方 $\mathbb E\|v\|^2$ 为分母，任务内分量 $\mathbb E_i\mathbb E[\|v-\mathbb E[v\mid i]\|^2\mid i]$ 在独立工作记忆的四组实验中依次占 1.923%、0.223%、0.867%、0.107%。该分解仅含加性偏置和记忆读出系数，不含保留率、跨轮状态和 Q/V 投影。 [三种配置的完整分解](experiments/working_memory/report/controller.md)

#### 末阶段模型的跨引擎核验

从每项任务的开发集固定抽取四个提示，两个基准共 72 个提示。对 12 个末阶段检查点共发出 432 个独立请求。vLLM 生成两个 token，训练端用提示加 vLLM 首个 token 做全前缀重算。两步均比较相同前缀上的首选。检查点和控制器输出按字节核对，组合组还核对合并后的 Q/V 权重。

第一步有 418/432 次首选相同，第二步有 422/432 次相同。其余 24 次中，vLLM 选择在训练端排序第二、第三的次数分别为 20 和 4，其中 3 次与最大 logit 并列。全部 864 次选择中，训练端最大 logit 与 vLLM 所选 token 在训练端的 logit 之差平均为 0.0101，最大为 1.8348。该核验只覆盖开发集前两步，不计入测试结果。 [各组核验记录](experiments/working_memory/report/trained-probe.md) · [SwanLab 日志核验](experiments/working_memory/report/swanlab.csv)

### 4.15 同一 token 的跨轮 Q/V 适配

#### 固定训练预算下的最终分、即时分与净遗忘

§2.2 的跨轮适配器分别单独训练及与 LoRA、SD-LoRA、InfLoRA 联合训练。第五种配置只约束 SD-LoRA 当前映射。每种配置在两种底座和两个基准的四个组合上分别训练。TRACE 每项 5 遍，CRG 每项 3 遍。20 条轨迹共 180 个阶段、52,200 次更新、832,350 次样本暴露、29,868,860 个监督 token。底座和基准相同时，五种配置逐步使用相同训练批次。Lag 在循环核的每个 Q/V 投影增加一套跨轮共享的秩 5 因子，Ouro 增加 1,474,560 个可训练参数，Inkling 增加 768,000 个。仅保护组保留 SD-LoRA 的参数量。两种 Fisher 均取每任务秩 8。

全部阶段均在原生末轮使用单卡 vLLM eager 贪心解码。新增训练轨迹生成 1,023,520 条预测。五种参照复用原始训练权重，其中 Ouro 的 SD-LoRA 和两种 Fisher 共 54 个阶段在本次重新解码 307,056 条，其余 716,464 条复用同模式预测。本节的 Ouro 参照均使用 eager，表 1 沿用各归档运行。两表的 Ouro 数值分别保留。共 40 张矩阵、3,280 个阶段与任务组合，逐题复核 2,047,040 条预测。冻结底座行沿用历史记录，仅净习得和前向迁移的计算涉及该行。外部评测程序按任务预留生成长度。另在开发审计片统一预留 192 个生成 token，按提示 token 摘要混排提交，仅测各新增轨迹的末阶段，共 11,080 条。开发审计与下表的测试集评分分开。新增 Ouro 训练启用严格确定性，历史对照沿用原训练权重。Inkling 沿用原数值设置。

每格依次为最终平均分 $F$、即时平均分 $I$ 和旧任务净遗忘 $L$。TRACE 为严格 OP，CRG 为 pass@1。$F$ 和 $I$ 按百分制，$L$ 以百分点表示。$L$ 等于前 $T-1$ 项刚学完的平均分减去这些任务在末阶段的平均分。对应 §4.3 的记号，$T=K$，$F=A$，$L=-\operatorname{BWT}$。因此 $F=I-(T-1)L/T$。

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 42.14 / 57.89 / 18.01 | 26.750 / 45.325 / 20.639 | 22.89 / 65.32 / 48.50 | 30.625 / 48.275 / 19.611 |
| SD-LoRA | 20.81 / 57.73 / 42.19 | 23.600 / 39.475 / 17.639 | 20.67 / 63.61 / 49.08 | 27.250 / 41.275 / 15.583 |
| InfLoRA | 55.96 / 56.15 / 0.22 | 43.650 / 43.675 / 0.028 | 64.24 / 64.00 / −0.28 | 47.925 / 48.050 / 0.139 |
| Final Fisher | 56.69 / 57.89 / 1.37 | 44.950 / 46.100 / 1.278 | 65.88 / 66.14 / 0.30 | 47.800 / 47.850 / 0.056 |
| Multi-depth Fisher | 56.54 / 56.61 / 0.09 | 48.400 / 48.275 / −0.139 | 65.58 / 65.44 / −0.16 | 47.850 / 48.175 / 0.361 |
| 仅保护 SD-LoRA | 45.17 / 51.56 / 7.31 | 17.725 / 34.425 / 18.556 | 58.88 / 60.90 / 2.30 | 26.900 / 35.600 / 9.667 |
| Lag | 46.06 / 55.55 / 10.85 | 20.850 / 41.400 / 22.833 | 56.11 / 63.08 / 7.97 | 30.950 / 43.250 / 13.667 |
| Lag + LoRA | 50.88 / 55.94 / 5.78 | 28.900 / 45.375 / 18.306 | 55.72 / 64.51 / 10.05 | 30.200 / 44.925 / 16.361 |
| Lag + SD-LoRA | 44.60 / 56.63 / 13.75 | 21.000 / 40.950 / 22.167 | 55.17 / 62.90 / 8.84 | 31.300 / 44.975 / 15.194 |
| Lag + InfLoRA | 48.21 / 55.02 / 7.78 | 28.350 / 41.200 / 14.278 | 57.00 / 65.10 / 9.26 | 32.900 / 42.575 / 10.750 |

[完整矩阵与计算量](experiments/shared_loop/report/overview.md) · [全部阶段的数值](experiments/shared_loop/report/matrices.csv) · [开发审计](experiments/shared_loop/report/audits.csv) · [训练与推理预检](experiments/shared_loop/report/preflight.md)

#### 配对分差

表中 Δ 为方法减参照。净遗忘变化 $\Delta L$ 小于零表示从即时到末阶段的平均损失减小。[配对分差图](experiments/shared_loop/report/paired-effects.pdf)第三列使用 $-\Delta L$，正值表示净遗忘减少。旧项即时和旧项最终都去掉末任务。每组使用相同任务顺序和种子 11，按测试任务分层，对分词及截断后相同的提示整簇重抽 2,000 次。每个任务内有放回地抽取提示簇，簇内全部行共同进入样本，按本次抽中的行数计算任务均分。各方法和阶段共用抽样权重。两种分词器下，TRACE 每个阶段的 7,794 行均对应 7,639 个提示簇，CRG 的 4,000 行对应 4,000 个簇。方括号为固定轨迹下的 95% 百分位区间，不包含训练随机性和任务顺序方差，未做多重比较校正。

| 设置 | 方法 | 参照 | ΔF [95% 区间] | ΔI | ΔL | Δ旧项即时 | Δ旧项最终 | Δ末项 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | Lag | LoRA | +3.92 [+2.22, +5.69] | −2.34 | −7.16 | −2.64 | +4.52 | −0.24 |
| Ouro TRACE | Lag + LoRA | LoRA | +8.75 [+7.20, +10.34] | −1.95 | −12.23 | −2.23 | +10.00 | 0.00 |
| Ouro TRACE | 仅保护 SD-LoRA | SD-LoRA | +24.36 [+22.86, +25.79] | −6.17 | −34.88 | −6.91 | +27.98 | −0.98 |
| Ouro TRACE | Lag + SD-LoRA | SD-LoRA | +23.79 [+22.14, +25.32] | −1.09 | −28.43 | −1.20 | +27.23 | −0.30 |
| Ouro TRACE | Lag + SD-LoRA | 仅保护 SD-LoRA | −0.57 [−2.36, +1.20] | +5.07 | +6.45 | +5.70 | −0.75 | +0.68 |
| Ouro TRACE | Lag + InfLoRA | InfLoRA | −7.75 [−8.95, −6.38] | −1.13 | +7.56 | −1.45 | −9.01 | +1.12 |
| Ouro CRG | Lag | LoRA | −5.900 [−7.001, −4.725] | −3.925 | +2.194 | −3.222 | −5.417 | −10.250 |
| Ouro CRG | Lag + LoRA | LoRA | +2.150 [+0.950, +3.301] | +0.050 | −2.333 | −4.028 | −1.694 | +36.750 |
| Ouro CRG | 仅保护 SD-LoRA | SD-LoRA | −5.875 [−7.001, −4.774] | −5.050 | +0.917 | −4.417 | −5.333 | −10.750 |
| Ouro CRG | Lag + SD-LoRA | SD-LoRA | −2.600 [−3.700, −1.525] | +1.475 | +4.528 | −0.139 | −4.667 | +16.000 |
| Ouro CRG | Lag + SD-LoRA | 仅保护 SD-LoRA | +3.275 [+2.375, +4.200] | +6.525 | +3.611 | +4.278 | +0.667 | +26.750 |
| Ouro CRG | Lag + InfLoRA | InfLoRA | −15.300 [−16.550, −14.100] | −2.475 | +14.250 | −3.389 | −17.639 | +5.750 |
| Inkling TRACE | Lag | LoRA | +33.22 [+31.71, +34.68] | −2.25 | −40.53 | −2.49 | +38.04 | −0.55 |
| Inkling TRACE | Lag + LoRA | LoRA | +32.83 [+31.22, +34.39] | −0.81 | −38.45 | −0.89 | +37.56 | −0.25 |
| Inkling TRACE | 仅保护 SD-LoRA | SD-LoRA | +38.22 [+36.47, +39.85] | −2.71 | −46.78 | −3.10 | +43.68 | −0.02 |
| Inkling TRACE | Lag + SD-LoRA | SD-LoRA | +34.50 [+32.83, +36.03] | −0.71 | −40.24 | −0.81 | +39.44 | −0.06 |
| Inkling TRACE | Lag + SD-LoRA | 仅保护 SD-LoRA | −3.72 [−4.92, −2.50] | +2.00 | +6.53 | +2.29 | −4.24 | −0.05 |
| Inkling TRACE | Lag + InfLoRA | InfLoRA | −7.24 [−8.62, −5.90] | +1.10 | +9.54 | +1.16 | −8.38 | +0.72 |
| Inkling CRG | Lag | LoRA | +0.325 [−0.900, +1.500] | −5.025 | −5.944 | −4.000 | +1.944 | −14.250 |
| Inkling CRG | Lag + LoRA | LoRA | −0.425 [−1.675, +0.800] | −3.350 | −3.250 | −1.556 | +1.694 | −19.500 |
| Inkling CRG | 仅保护 SD-LoRA | SD-LoRA | −0.350 [−1.750, +1.025] | −5.675 | −5.917 | −4.556 | +1.361 | −15.750 |
| Inkling CRG | Lag + SD-LoRA | SD-LoRA | +4.050 [+2.775, +5.301] | +3.700 | −0.389 | −0.806 | −0.417 | +44.250 |
| Inkling CRG | Lag + SD-LoRA | 仅保护 SD-LoRA | +4.400 [+3.250, +5.601] | +9.375 | +5.528 | +3.750 | −1.778 | +60.000 |
| Inkling CRG | Lag + InfLoRA | InfLoRA | −15.025 [−16.100, −13.950] | −5.475 | +10.611 | −5.806 | −16.417 | −2.500 |

[全部方法对及各指标区间](experiments/shared_loop/report/intervals.csv) · [配对结果与共同答对题的保留](experiments/shared_loop/report/paired.md) · [逐题变化与评分敏感性](experiments/shared_loop/report/stability.md) · [逐次切换的分差](experiments/shared_loop/report/switch-contributions.csv)

#### 旧任务与末任务的分项变化

TRACE 由第 7 项切换到 20Minuten 时，旧七项在 Ouro 上的平均变化分别为 SD-LoRA −34.83、仅保护 SD-LoRA −5.59、Lag + SD-LoRA −5.64 分，在 Inkling 上分别为 −38.07、−0.77、−0.10 分。对比 Lag + SD-LoRA 与原生 SD-LoRA，最后一次切换对最终分差的贡献为两种方法旧项变化之差乘 $7/8$，在 Ouro 和 Inkling 上分别为 +25.54 和 +33.22 分。该贡献可以与其他切换相抵。

下表是追加的逐题统计。取 TRACE 前七项中采用二值评分的五项，共 4,902 行，逐对筛出第 7 段末两种方法都答对的行，统计第 8 段末各自是否仍答对。各行分母随方法对而变。此处按行计数，上面的旧项分差按含连续评分的七项任务等权。

| 底座 | 方法 | 参照 | 切换前共同答对 | 双方保留 | 仅方法保留 | 仅参照保留 | 双方失答 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ouro | Lag + SD-LoRA | SD-LoRA | 2,679 | 1,331 | 1,109 | 21 | 218 |
| Ouro | 仅保护 SD-LoRA | SD-LoRA | 2,366 | 1,317 | 888 | 28 | 133 |
| Ouro | Lag + SD-LoRA | 仅保护 SD-LoRA | 2,457 | 2,068 | 132 | 203 | 54 |
| Inkling | Lag + SD-LoRA | SD-LoRA | 2,806 | 594 | 2,066 | 40 | 106 |
| Inkling | 仅保护 SD-LoRA | SD-LoRA | 3,014 | 672 | 2,265 | 20 | 57 |
| Inkling | Lag + SD-LoRA | 仅保护 SD-LoRA | 2,926 | 2,710 | 32 | 149 | 35 |

在 Inkling TRACE 的 Py150 上，仅保护 SD-LoRA 的即时分和最终分为 54.37 和 51.85，Lag + SD-LoRA 为 60.10 和 27.18。对应阶段各更新 315 步，分别有 91 和 273 步触发全局梯度裁剪。[分阶段损失、梯度及实际步长](docs/studies/cross-loop-operators/checks.md#7inkling-在-trace-的-py150-训练与保留)

CRG 每项 400 题。Ouro 上 Lag + LoRA 相对 LoRA 在旧九项末阶段净少答对 61 题，在末项 ab 净多答对 147 题，合计多答对 86 题，最终分差 +2.150。Inkling 上 Lag + SD-LoRA 相对 SD-LoRA 的对应数量为 −15、+177、+162，最终分差 +4.050。

[最后一次切换的四组统计](experiments/shared_loop/report/final-switch.md) · [旧任务即时与最终分图](experiments/shared_loop/report/old-task-retention.pdf) · [分差与区间图](experiments/shared_loop/report/paired-effects.pdf) · [SD-LoRA 各次切换与旧方向范数](experiments/shared_loop/report/sd-switches.pdf) · [逐任务交互对比](experiments/shared_loop/report/trajectories.html)

#### CRG 共同答对题与两项矩阵任务

每项旧任务分别取 Lag + InfLoRA 与 InfLoRA 刚学完时都答对的题，固定至末阶段。Ouro 的旧九项共有 1,282 题，两组末阶段分别失答 562 题和 8 题。Inkling 的旧九项共有 1,306 题，两组分别失答 417 题和 14 题。

查看全表后，对两项矩阵题追加拆分。下表前两列分数覆盖每项全部 400 题，依次为即时分和最终分。最后三列使用上述共同答对子集。失答中，照抄指预测矩阵通过格式检查且与输入矩阵相同，正确答案与输入矩阵不同。最后一列属于 Lag + InfLoRA 失答的子集。

| 底座 | 任务 | Lag + InfLoRA 即时 → 最终 | InfLoRA 即时 → 最终 | 共同答对 | 最终失答，联合 / 单独 | 联合组照抄失答 |
|---|---|---:|---:|---:|---:|---:|
| Ouro | binary_matrix | 80.25 → 5.75 | 98.25 → 97.50 | 320 | 297 / 1 | 284 |
| Ouro | rotate_matrix | 88.50 → 45.75 | 97.75 → 97.75 | 348 | 170 / 1 | 13 |
| Inkling | binary_matrix | 68.75 → 8.75 | 97.25 → 97.25 | 274 | 240 / 0 | 6 |
| Inkling | rotate_matrix | 95.50 → 76.25 | 98.25 → 98.50 | 377 | 81 / 1 | 7 |

两项在十项最终均分中的分差贡献为 Ouro −14.375 分、Inkling −11.075 分。旧九项与末项均保留在原始均分中。对 binary_matrix 的全部 400 题，Lag + InfLoRA 在两底座末阶段均无格式无效答案。Ouro 有 362 份错误输出与输入矩阵相同，Inkling 有 8 份。

[旧项配对题数](experiments/shared_loop/report/crg-retention.csv) · [固定题的逐阶段变化图](experiments/shared_loop/report/matrix-retention.pdf) · [十种方法的错误类型](experiments/shared_loop/report/matrix-errors.md) · [逐任务分差贡献](experiments/shared_loop/report/task-contributions.csv)

#### TRACE 严格计分与首尾空白

追加使用同一批预测和参考答案复算。仅对 C-STANCE、FOMC、NumGLUE-cm、NumGLUE-ds 的答案字符串同时去掉两端空白，仍要求整串匹配。其他四项保持原评分。严格和去空白两组差值使用相同的提示簇重抽，按各自的分差分布计算区间。主表沿用严格计分。

| 底座 | 方法 | 参照 | 严格 ΔF | 去空白 ΔF [95% 区间] | 严格 ΔL | 去空白 ΔL |
|---|---|---|---:|---:|---:|---:|
| Ouro | Lag | LoRA | +3.923 | +0.004 [−1.729, +1.780] | −7.156 | −2.677 |
| Ouro | Lag + LoRA | LoRA | +8.746 | +4.633 [+3.132, +6.201] | −12.228 | −7.528 |
| Ouro | 仅保护 SD-LoRA | SD-LoRA | +24.358 | +14.858 [+13.154, +16.432] | −34.883 | −24.027 |
| Ouro | Lag + SD-LoRA | SD-LoRA | +23.790 | +14.686 [+13.037, +16.377] | −28.435 | −18.030 |
| Ouro | Lag + SD-LoRA | 仅保护 SD-LoRA | −0.568 | −0.173 [−1.918, +1.616] | +6.449 | +5.997 |
| Ouro | Lag + InfLoRA | InfLoRA | −7.748 | −5.574 [−6.777, −4.224] | +7.562 | +5.078 |
| Inkling | Lag | LoRA | +33.219 | +2.208 [+0.970, +3.465] | −40.531 | −5.090 |
| Inkling | Lag + LoRA | LoRA | +32.831 | +1.821 [+0.505, +3.167] | −38.448 | −3.007 |
| Inkling | 仅保护 SD-LoRA | SD-LoRA | +38.218 | +32.146 [+30.410, +33.741] | −46.779 | −39.840 |
| Inkling | Lag + SD-LoRA | SD-LoRA | +34.499 | +28.774 [+27.058, +30.330] | −40.244 | −33.702 |
| Inkling | Lag + SD-LoRA | 仅保护 SD-LoRA | −3.719 | −3.372 [−4.609, −2.145] | +6.535 | +6.138 |
| Inkling | Lag + InfLoRA | InfLoRA | −7.243 | −7.243 [−8.617, −5.895] | +9.540 | +9.540 |

Inkling 的普通 LoRA 在最后阶段的四项整串匹配任务中，去掉两端空白后多答对 1,683 题，最终均分从 22.888 变为 53.899。第 7 段严格答对、第 8 段严格失答的 1,389 行中，有 1,088 行在去掉两端空白后第 8 段答对。第 7 到第 8 段旧七项平均变化从 −31.592 分变为 +3.849 分。此项复核只改变首尾空白处理，未重新生成答案。

[严格计分和去空白分差图](experiments/shared_loop/report/trace-whitespace.pdf) · [两种计分与末次切换](experiments/shared_loop/report/whitespace.md) · [按任务计数](experiments/shared_loop/report/whitespace-counts.csv) · [严格分差、去空白分差及两者之差的区间](experiments/shared_loop/report/whitespace-pairs.csv)

#### 固定输入上的相邻阶段变化

在每项任务的开发集调参片取八个固定提示，在未适配的底座记录提示末位置的各轮 Q/V 输入。将相邻阶段的已训练增量作用于相同输入。令 $h=\Delta Hx_d$，$s=\Delta(B_0A)x_d+\Delta(B_1A)x_{d-1}$。表中数值是共享模块的变化能量占两支边际能量之和的百分比

$$
100\times\frac{\mathbb E\|s\|^2}{\mathbb E\|h\|^2+\mathbb E\|s\|^2}.
$$

每格依次为旧任务和当期任务。先对每个投影的提示和轮次求期望，再在每次切换内对投影取中位数，最后对切换等权。这是追加的探索性统计。交叉项 $2\mathbb E[h^\top s]$ 单列在[逐次测量](experiments/shared_loop/report/local-sources.md)中。该比例同时计入共享模块的当前轮和上轮分支，不包含后续层与后续生成的变化。

| 底座与基准 | Lag + LoRA | Lag + SD-LoRA | Lag + InfLoRA |
|---|---:|---:|---:|
| Ouro TRACE | 59.65 / 59.60 | 97.73 / 95.49 | 97.51 / 80.11 |
| Ouro CRG | 46.24 / 45.27 | 99.53 / 99.46 | 90.13 / 81.98 |
| Inkling TRACE | 84.26 / 82.49 | 99.85 / 99.81 | 99.88 / 97.05 |
| Inkling CRG | 67.18 / 67.61 | 99.63 / 99.53 | 95.06 / 87.99 |

[固定输入检验](experiments/shared_loop/report/fixed-inputs.md)覆盖五种配置、160 次切换、5,760 个投影观测。另从段末已提交的权重和入口统计按 §2.2 的训练公式以 FP64 重建历史项。[重建聚合值与段末记录的最大绝对差](experiments/shared_loop/report/optimization.md)为 1.59 × 10⁻⁷。

同一批输入上，直接相对变化量为 $R=\mathbb E\|h+s\|^2/(\mathbb E\|T_0^-x_d\|^2+\mathbb E\|T_1^-x_{d-1}\|^2)$。下表报告逐投影历史项与 $R$ 之比。入口分母为两路边际能量之和，训练历史项使用实际标定统计和阻尼。仍先在每次切换内取中位数，再对切换取平均。

| 底座与基准 | Lag | Lag + LoRA | Lag + SD-LoRA | Lag + InfLoRA | 仅保护 SD-LoRA |
|---|---:|---:|---:|---:|---:|
| Ouro TRACE | 0.560 | 0.761 | 0.648 | 6.045 | 1.044 |
| Ouro CRG | 1.215 | 1.339 | 1.247 | 7.519 | 1.862 |
| Inkling TRACE | 0.536 | 0.612 | 0.583 | 0.854 | 0.808 |
| Inkling CRG | 0.939 | 1.201 | 0.964 | 2.510 | 1.183 |

另以同一批冻结输入估计三个迹统计，不加阻尼，对比保留和移除分子交叉项时的绝对对数误差。按上表列顺序，保留交叉项后误差较小的投影观测数为 752、622、729、323、0，各列均有 1,152 个观测。第五列无上轮分支，所有观测的两种误差相等。[相对变化校准和逐投影数据](experiments/shared_loop/report/calibration.md)

#### SD-LoRA 在相邻训练阶段的变化

使用 SD-LoRA 已训练好的 36 个阶段检查点，覆盖两底座与两基准的 32 次切换。每次切换时旧低秩方向固定。设 $H_{\text{old}}(a)$ 为旧方向按幅度 $a$ 合成的矩阵，$N_t$ 为本段新增方向与其段末幅度的乘积。在同一批开发题上，分别加载下列四个增量，读出原生末轮。$a^-$ 和 $a^+$ 分别表示旧幅度在本段开始和结束时的值。

$$
A=H_{\mathrm{old}}(a^-),\quad
B=H_{\mathrm{old}}(a^+),\quad
C=H_{\mathrm{old}}(a^-)+N_t,\quad
D=H_{\mathrm{old}}(a^+)+N_t .
$$

令 $S_X$ 表示使用增量 $X$ 的得分。按两因素的两种改变顺序等权平均，旧幅度和新方向对段内变化的贡献分别为

$$
\delta_a=\tfrac12[(S_B-S_A)+(S_D-S_C)],\qquad
\delta_N=\tfrac12[(S_C-S_A)+(S_D-S_B)] .
$$

两项相加为 $S_D-S_A$。旧题先对各已学任务等权，再对切换等权。新题评测本次训练任务，再对切换等权。以下均为已训练权重的离线干预，单位为百分点。平均一步变化与首学至末阶段的净遗忘分列。

| 底座与基准 | 切换次数 | 旧题变化 | 旧题 $\delta_a$ | 旧题 $\delta_N$ | 新题变化 | 新题 $\delta_a$ | 新题 $\delta_N$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro TRACE | 7 | −6.85 | −4.81 | −2.04 | +32.60 | +0.35 | +32.25 |
| Ouro CRG | 9 | −4.44 | −1.04 | −3.40 | +38.72 | +1.48 | +37.24 |
| Inkling TRACE | 7 | −12.10 | −4.41 | −7.69 | +50.30 | +1.99 | +48.31 |
| Inkling CRG | 9 | −4.96 | +0.15 | −5.11 | +40.97 | +0.95 | +40.02 |

TRACE 前六次切换的旧题 $\delta_a$ 均值在 Ouro 和 Inkling 上分别为 −0.11 和 +0.76 分。最后一次切换到 20Minuten 时分别为 −32.96 和 −35.40 分。

四种条件共 44,536 次生成和同量同前缀答案评分。每次切换另行加载入口权重，合计重放 11,134 题次。用本批开发集调参片，两个底座各有 TRACE 469 题和 CRG 640 题。同一题可在多次切换出现。[各切换的四格得分和配对区间](experiments/shared_loop/report/sd-interventions.md)按任务内提示重抽 2,000 次，同一题跨条件、跨阶段使用相同抽样权重。[逐任务明细](experiments/shared_loop/report/sd-task-cells.csv)包括入口分布到干预分布的全词表 KL 和参考答案 NLL。教师强制只计算各任务生成预算内的参考答案 token，不追加 EOS。TRACE 的参考答案在 Ouro 上有 81/469 条被截断，在 Inkling 上有 70/469 条被截断，CRG 均为 0。生成得分沿用完整参考答案。

#### 关闭上轮读取与回退当期分支更新

在相同的开发集调参片上，用 20 条已训练轨迹进行固定权重干预。其中 16 条含 Lag，另 4 条为仅保护 SD-LoRA。第一组在含 Lag 的 16 条轨迹的最终检查点把上轮读取矩阵 $B_1$ 置零，保留当前轮路径及原方法。表内为完整得分减关闭后的得分，正值表示关闭后下降。各任务等权，在各任务内按题配对重抽 2,000 次，给出 95% 分位区间。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| Lag | +6.09 [+2.44, +9.84] | +9.69 [+6.56, +12.50] | +26.63 [+22.62, +30.96] | +8.12 [+5.31, +11.09] |
| Lag + LoRA | +2.99 [+0.95, +5.19] | −0.47 [−2.66, +1.72] | +8.70 [+5.25, +12.29] | +2.97 [+0.31, +5.47] |
| Lag + SD-LoRA | −0.11 [−3.83, +3.82] | +7.81 [+5.47, +10.16] | +23.20 [+19.07, +27.36] | +11.56 [+8.44, +14.53] |
| Lag + InfLoRA | −0.52 [−3.75, +2.68] | −0.62 [−3.12, +1.88] | +6.61 [+3.17, +9.73] | +6.41 [+3.91, +9.07] |

第二组在 12 条联合训练轨迹的相邻任务边界交换原方法与 Lag 的段初、段末权重。以原方法和 Lag 各自取段初 0 或段末 1 表示四个条件 $S_{00},S_{10},S_{01},S_{11}$。Lag 的贡献为 $[(S_{01}-S_{00})+(S_{11}-S_{10})]/2$，与原方法的贡献相加为总变化。SD-LoRA 的旧方向幅度与新增方向在此共同切换。旧项先在此前已学任务上等权，当前项取正在学习的任务。再对 TRACE 的七次、CRG 的九次切换等权。

每格依次为原方法 / Lag 对单次切换分差的平均贡献，单位为百分点。

| 配置 | 评测 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | --- | ---: | ---: | ---: | ---: |
| Lag + LoRA | 旧项 | −0.79 / −2.24 | −3.36 / −1.35 | −1.35 / −1.90 | −1.99 / −1.91 |
| Lag + LoRA | 当前项 | +14.85 / +16.71 | +30.30 / +12.07 | +12.15 / +26.70 | +18.06 / +21.53 |
| Lag + SD-LoRA | 旧项 | −0.02 / −4.69 | −0.07 / −4.55 | −0.29 / −2.33 | +0.03 / −4.06 |
| Lag + SD-LoRA | 当前项 | +0.99 / +33.02 | +0.26 / +39.32 | −0.46 / +34.27 | +0.26 / +39.67 |
| Lag + InfLoRA | 旧项 | +0.07 / −1.88 | −0.50 / −1.88 | +0.27 / −3.23 | −0.04 / −1.68 |
| Lag + InfLoRA | 当前项 | +14.57 / +18.74 | +15.19 / +18.84 | +0.90 / +36.64 | +11.98 / +26.56 |

全部条件计分 247,078 次，另有 46,754 次重载复测，包含同一题在多次切换及不同条件下的重复生成。总数还包括仅保护 SD-LoRA 的回退、SD-LoRA 的分项干预和末阶段关闭整支的条件。联合训练的模型关闭一支后，另一支仍保留联合训练时的权重。末阶段关闭上轮读取、回退一段内的整个 Lag 更新、从头训练时不加 Lag 分别对应三种干预。

[完整条件与区间](experiments/shared_loop/report/rollback.md) · [末阶段关闭分支图](experiments/shared_loop/report/rollback-dependence.pdf) · [逐次分差](experiments/shared_loop/report/rollback-switches.csv) · [各条件逐任务得分](experiments/shared_loop/report/rollback-tasks.csv)

### 4.16 历史冲突下的分轮校正

本节报告完成全任务流训练和评测的三组 64k 结果。Inkling TRACE 64k 和 Ouro 扩展预算未完成，未计入比较。各组训练进度与断点见[实验归档](experiments/loop_correction/README.md#归档范围)。

沿用 §4.13 的种子 101、训练池和开发集。Ouro 和 Inkling 分别运行 4 轮和 3 轮，TRACE 按官方顺序 1 学习 8 项任务，CRG 按发布顺序学习 10 项任务。训练只监督末轮，冻结底座。§2.3 的共享因子以 $3\times 10^{-4}$ 学习率和零权重衰减连续更新，梯度裁剪阈值为 1。128 条标定题均从当前任务已训练的样本中取，标定前向与反向另计。

主比较使用同底座、同预算和相同队列设置的 vLLM 贪心解码。对照为静态 InfLoRA、多深度 Fisher 和离线混合 LoRA。按任务记录进入前的分数 $U_i$、刚学完的分数 $A_i$ 和全部训练结束后的分数 $P_i$。报告 $A_i-U_i$、$A_i-P_i$ 及正负变化分项。任务等权，另将无后继训练的末项从旧任务均值中排除。混合训练只报告终点。原生解码器的复测结果与 vLLM 分列。

<!-- correction-results -->
**即时分、终点分与旧任务净遗忘。** 每个顺序训练单元格依次给出 $A$、$P$ 和旧任务上的 $A_i-P_i$，单位为百分点。末项计入前两列均值。预算按监督样本的暴露次数计，重复样本计入总量。链接对应各组完整的分轮校正训练阶段 × 评测任务矩阵。

| 底座、基准与预算 | 分轮校正 A / P / 旧项 F | InfLoRA A / P / 旧项 F | 多深度 Fisher A / P / 旧项 F | Mixed P |
|---|---:|---:|---:|---:|
| [Ouro × TRACE 64k](experiments/loop_correction/report/ouro-trace-64k.md) | 56.84 / 27.59 / 33.43 | 57.01 / 57.26 / -0.29 | 56.57 / 55.61 / 1.10 | 57.51 |
| [Ouro × CRG 64k](experiments/loop_correction/report/ouro-crg-64k.md) | 48.83 / 23.87 / 27.73 | 47.54 / 47.58 / -0.04 | 50.47 / 50.35 / 0.13 | 48.98 |
| [Inkling × CRG 64k](experiments/loop_correction/report/inkling-crg-64k.md) | 47.34 / 24.06 / 25.87 | 49.14 / 49.02 / 0.13 | 48.40 / 49.38 / -1.09 | 51.02 |

**普通顺序 LoRA 的同预算复测。**

普通顺序 LoRA 的权重来自另一台训练机。逐步核对训练批次和监督 token 数，再在本机按相同的 vLLM 队列重测完整矩阵。初始化一致，首段两者都只训练共享因子。末列比较首段训练结束后的因子摘要。该比较包含训练环境差异。分差为分轮校正减顺序 LoRA。

| 组别 | 分轮校正 A / P / 旧项 F | 顺序 LoRA A / P / 旧项 F | Δ(A − U) | ΔA | 旧项 ΔF | ΔP | 首段因子 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro × CRG 64k | 48.83 / 23.87 / 27.73 | 50.51 / 27.50 / 25.56 | -2.66 | -1.68 | +2.17 | -3.63 | 不同 |

**历史约束的触发与间隔复测。** 排除首段。有效批中有此前没出现过的训练行时记入“有新样本”，否则记入“全为重复”。前两列分别计算这两类更新的触发比例。局部增量为触发步骤中分轮解相对共享解的一阶目标收益增幅，分子分母分别求和。后三个间隔列按旧任务等权，使用训练标定位置上的目标 logit 减竞争者 logit，取终点相对退出任务时的变化。固定竞争者沿用退出时的次选，当前竞争者在终点重新取最强非目标。末列统计实际间隔下降的旧任务数。

| 组别 | 有新样本 % | 全为重复 % | 局部增量 % | 线性预测 | 固定竞争者 | 当前竞争者 | 下降 / 旧任务 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro × TRACE 64k | 58.81 | 1.94 | 0.0390 | 2.741 | -2.112 | -8.524 | 7 / 7 |
| Ouro × CRG 64k | 21.78 | 3.07 | 0.0276 | 1.941 | -0.958 | -3.691 | 8 / 9 |
| Inkling × CRG 64k | 24.56 | 2.96 | 0.0778 | 3.587 | -0.796 | -4.834 | 8 / 9 |

**历史约束的逐行复核。**

每个有覆盖的标定组对应一条历史约束。按该组退出任务时选中的相同位置，分别在下一任务结束和整条任务流终点复算。仅在预测变化非负的行中统计实测下降。若沿用原竞争者时已下降，计入倒数第二列。若仅在重选竞争者后下降，计入末列。两列之和等于实测下降行数。对倒数第二个任务，两次读数来自同一权重。

| 组别 | 复算时点 | 有效行 | 预测非负 | 其中实测下降 | 固定时已下降 | 仅重选后下降 |
|---|---:|---:|---:|---:|---:|---:|
| Ouro × TRACE 64k | 下一项 | 28 | 28 | 25 | 12 | 13 |
| Ouro × TRACE 64k | 终点 | 28 | 28 | 28 | 26 | 2 |
| Ouro × CRG 64k | 下一项 | 36 | 36 | 27 | 13 | 14 |
| Ouro × CRG 64k | 终点 | 36 | 36 | 32 | 27 | 5 |
| Inkling × CRG 64k | 下一项 | 36 | 36 | 28 | 24 | 4 |
| Inkling × CRG 64k | 终点 | 36 | 36 | 34 | 24 | 10 |

**解码器复测与轮次系数干预。** 原生解码和 vLLM 使用同一套已合并的 Q/V 投影及相同提示。另在独立 vLLM 进程中固定训练终点的共享因子，先原样复测，再将全部轮次系数置零。两次生成的差值只度量推理时系数的直接作用，保留先前训练中共享因子已发生的变化。

| 组别 | 原生 A | 原生 P | vLLM P | 原样复测 | 置零 | 复测 − 置零 |
|---|---:|---:|---:|---:|---:|---:|
| Ouro × TRACE 64k | 56.98 | 27.31 | 27.59 | 27.59 | 31.85 | -4.256 |
| Ouro × CRG 64k | 48.63 | 23.98 | 23.87 | 23.87 | 23.79 | 0.078 |
| Inkling × CRG 64k | 47.89 | 24.49 | 24.06 | 24.06 | 24.65 | -0.586 |

**TRACE 标签题的事后诊断。**

在 Ouro 64k 的终点分数出现后，另查 C-STANCE 与 FOMC 的首个生成 token。前四个计数列合并两项开发题。即停统计任一合法标签后立即生成 EOS 的题数。“仍对 / 失答”给出从整串答对转为答错的题中，首个 token 仍为正确标签的题数及分母。两项检查仅将上述两项改为首个 token 命中。四项检查另对 NumGLUE-cm 和 NumGLUE-ds 的输出去除首尾空白，其他四项原样。P 按八项等权，旧项 F 按七项等权。正式分数沿用原判分器。

| 组别 | 方法 | 整串对 / 题数 | 首位对 | 即停 | 仍对 / 失答 | 原 P | 两项检查 P | 四项检查 P | 四项检查旧项 F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ouro × TRACE 64k | 分轮校正 | 0 / 512 | 293 | 1 | 243 / 309 | 27.59 | 41.90 | 48.17 | 9.91 |
| Ouro × TRACE 64k | InfLoRA | 311 / 512 | 311 | 512 | 0 / 10 | 57.26 | 57.26 | 57.26 | -0.29 |
| Ouro × TRACE 64k | 多深度 Fisher | 296 / 512 | 296 | 512 | 0 / 23 | 55.61 | 55.61 | 55.61 | 1.10 |
| Ouro × TRACE 64k | Mixed LoRA | 305 / 512 | 305 | 512 | — | 57.51 | 57.51 | 57.51 | — |

对推理时保留或置零分轮系数的同一批输出，也按上述四项检查重算八任务均分。两列分差均为原样复测减去置零。

| 组别 | 原评分差 | 检查后复测 P | 检查后置零 P | 检查后分差 |
|---|---:|---:|---:|---:|
| Ouro × TRACE 64k | -4.256 | 48.17 | 48.79 | -0.615 |

**CRG 矩阵题的事后分组。** 观察到 Ouro 64k 的阶段分差后，对两个矩阵任务统一按输入输出关系分组。用每道题的输入矩阵作为回答，保留原判分器判错的题。表内为该固定子集上刚学完与终点的答对题数。Mixed 只列终点。末列另列原生解码复测。

| 组别 | 任务 | 题数 | 分轮校正 | InfLoRA | 多深度 Fisher | Mixed | 原生分轮校正 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ouro × CRG 64k | binary_matrix | 233 | 220 → 0 | 227 → 228 | 223 → 230 | 230 | 220 → 0 |
| Ouro × CRG 64k | rotate_matrix | 192 | 188 → 0 | 183 → 181 | 180 → 178 | 187 | 188 → 0 |
| Inkling × CRG 64k | binary_matrix | 233 | 222 → 0 | 219 → 219 | 220 → 219 | 225 | 223 → 0 |
| Inkling × CRG 64k | rotate_matrix | 192 | 191 → 21 | 184 → 184 | 189 → 186 | 192 | 191 → 26 |
<!-- /correction-results -->

[预算、模型、微批与校验规则](experiments/loop_correction/README.md) · [各项得失、配对区间、提示与长度检查](experiments/loop_correction/report/README.md) · [逐任务交互图](experiments/loop_correction/report/trajectories.html)

### 4.17 Ouro 在 CRG 上的跨轮梯度重组

沿用 §4.13 的 Ouro-1.4B、CRG 原始任务顺序、种子 101 和 256k 档训练流。每项 1,600 道训练题重复 16 遍，共计 16,000 次更新和 4,616,784 个监督 token，训练只监督第四轮。旧题缓存及额外前向单独计量。评测为每项 256 道固定开发题的 vLLM 贪心 pass@1。

**同一起点的任务切换。** 从静态 InfLoRA 学完前八项的检查点开始，以相同的 25,600 次训练暴露和 1,600 次更新学习第九项 string_manipulation。分别报告新任务得分、原八项的等权均分和相对入口的逐题变化。未训练的第十项 ab 仅列于分项表。候选方向采用合并梯度或四次调用的梯度，历史响应采用合并后平方或逐轮平方和，构成四组交叉对照。另将同一批按样本拆为四组、增加相同容量的普通 LoRA 分支，以及在当前交叉熵上直接加入旧题平均预测距离，分别作为对照。

**完整任务流。** LGR、合并方向、按样本分组和输出回放使用同一个普通秩 8 LoRA 首任务模型，此后各自依次训练其余九项。各顺序方法每个阶段结束后评测全部十项。$A_i$ 为刚学完任务 $i$ 的分数，$P_i$ 为全部训练结束时的分数，$U_i$ 为学该任务前一阶段的分数。$A$ 和 $P$ 平均十项，$A_i-U_i$ 平均第 2 至 10 项，旧项净遗忘 $F$ 平均第 1 至 9 项的 $A_i-P_i$。由 $A_{10}=P_{10}$ 得 $P=A-0.9F$。混合训练只报告终点。

<!-- lgr-results -->
**第八至第九项的配对生成。** 共同起点为 InfLoRA 学完第八项的权重，前八项平均 51.27，第九项 0.00。失答和新答对均在原八项的 2,048 道题上从入口计至出口。已见九项按前九项等权计算，包含第九项。

| 第九项训练 | 新任务 | 前八项 | 旧项变化 | 失答 | 新答对 | 已见九项 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| InfLoRA | 48.44 | 51.22 | -0.05 | 12 | 11 | 50.91 |
| LGR | 51.17 | 47.36 | -3.91 | 117 | 37 | 47.79 |
| 合并方向 | 54.30 | 47.80 | -3.47 | 112 | 41 | 48.52 |
| 按轮方向、逐轮平方 | 54.30 | 47.02 | -4.25 | 128 | 41 | 47.83 |
| 合并方向、逐轮平方 | 50.39 | 47.17 | -4.10 | 124 | 40 | 47.53 |
| 按样本分组 | 51.17 | 47.71 | -3.56 | 110 | 37 | 48.09 |
| 输出回放 | 49.22 | 50.05 | -1.22 | 49 | 24 | 49.96 |
| 逐任务 LoRA | 56.25 | 35.99 | -15.28 | 361 | 48 | 38.24 |

**十项任务的完整训练。** 即时和终点均分含十项，学习增益为第 2 至 10 项的平均 $A_i-U_i$，旧项 F 为第 1 至 9 项的平均 $A_i-P_i$。失答和新答对比较前九项各自刚学完和全部学完时的同一道题。

| 完整训练流 | 即时 A | 终点 P | 旧项 F | 学习增益 | 失答 | 新答对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LGR | 54.45 | 45.82 | +9.59 | +53.65 | 284 | 63 |
| 合并方向 | 54.02 | 46.99 | +7.81 | +52.08 | 259 | 79 |
| 按样本分组 | 51.76 | 43.95 | +8.68 | +50.13 | 276 | 76 |
| 输出回放 | 51.45 | 51.64 | -0.22 | +49.26 | 101 | 106 |
| InfLoRA | 55.20 | 54.92 | +0.30 | +56.99 | 28 | 21 |
| Multi-depth Fisher | 55.62 | 54.22 | +1.56 | +51.69 | 52 | 16 |
| 顺序 LoRA | 54.92 | 25.86 | +32.29 | +51.39 | 773 | 29 |
| Mixed LoRA | — | 55.47 | — | — | — | — |

LGR 等组每项添加一对秩 8 因子。部署时合并所有阶段的增量。InfLoRA 各项冻结输入因子，学习率 0.0005。LGR 等组学习率 0.0003。 顺序 LoRA 只更新一对秩 8 因子，沿用另一台机器上的连续优化器轨迹。两机的训练批次一致，首任务结束后的因子摘要不同。 Multi-depth Fisher 按第 2、3、4 轮读出标定。

[全部阶段矩阵](experiments/lgr/report/matrices.md) · [逐次切换](experiments/lgr/report/switch.md) · [逐项习得与遗忘](experiments/lgr/report/tasks.md) · [旧题失答、恢复与格式](experiments/lgr/report/retention.md) · [配对差和区间](experiments/lgr/report/paired.md) · [训练量、缓存和求解诊断](experiments/lgr/report/training.md) · [Adam 等步长几何](experiments/lgr/report/geometry.md) · [旧题再抽样](experiments/lgr/report/revisit.md) · [同一状态的单步复算](experiments/lgr/report/finite.md) · [各项历史约束的作用](experiments/lgr/report/constraints.md) · [完整重放第九项](experiments/lgr/report/trajectory.md) · [旧题保护与生成决策](experiments/lgr/report/protection.md) · [缓存之外的旧题](experiments/lgr/report/coverage.md) · [实验图](experiments/lgr/report/figures/README.md)
<!-- /lgr-results -->

**按训练阶段分解旧题变化。** 令 $C_k$ 为学习第 $k$ 项后，前 $k-1$ 项相对上一阶段新增答对数减去失答数。相邻阶段的差值沿每一道旧题求和，得到 $P-A=100\sum_{k=2}^{10} C_k/2560$。顺序 LoRA 在第 4、5、9 项分别为 $-263$、$+123$、$-278$ 题，九次切换合计为 $-744$ 题。InfLoRA 和 Multi-depth Fisher 在这九次切换中的合计分别为 $-7$、$-36$ 题。[逐次切换及核验次数](experiments/lgr/report/tasks.md#学习各项任务时的旧题变化)

**LGR 的完整训练流。** 第 2 至 10 项的 $C_k$ 依次为 $0,-17,-39,-10,+21,+4,-97,-88,+5$。学习 rotate_matrix 时，binary_matrix 上失答 83 题、新答对 15 题。下一阶段学习 string_manipulation 时，rotate_matrix 上失答 47 题、新答对 0 题，binary_matrix 上失答 14 题、新答对 31 题。对角与终点相比，LGR 在前九项合计失答 284 题、新答对 63 题，失答中 280 题正常停止且格式有效。

相对 InfLoRA，LGR 的即时分差为 $-0.74$，保留贡献 $-0.9\Delta F=-8.36$，终点分差为 $-9.10$ 个百分点。按任务内配对题目重抽样 10,000 次，即时和终点分差的 95% 区间分别为 $[-1.91,0.43]$ 和 $[-10.62,-7.66]$。区间固定训练种子、任务顺序和模型，仅反映开发题重抽样差异。[逐任务分差](experiments/lgr/report/figures/gap-inflora.pdf) · [旧任务轨迹](experiments/lgr/report/figures/after-exit.pdf)

**同容量、同缓存的完整训练对照。** LGR 相对合并方向的即时分差为 $+0.43$，终点分差为 $-1.17$，终点分差的 95% 配对区间为 $[-2.58,0.23]$。两组在 rotate_matrix 刚学完时均答对 254 题，终点分别答对 205、233 题。十项终点合计相差 30 题。相对输出回放，LGR 刚学完时合计多答对 77 题，其中 binary_alternation 和 binary_matrix 分别多 39 和 28 题。终点时这两项分别少 24 和 50 题，十项合计少 149 题。[合并方向对照](experiments/lgr/report/figures/gap-stream-tied.pdf) · [输出回放对照](experiments/lgr/report/figures/gap-stream-replay.pdf)

相对按样本分组，LGR 刚学完时合计多答对 69 题，终点多答对 48 题。即时分差为 $+2.70$，95% 配对区间为 $[1.52,3.91]$。终点分差为 $+1.88$，区间为 $[0.39,3.36]$。旧项净遗忘差为 $+0.91$，区间为 $[-0.87,2.73]$。两组刚学完时共同答对的 1,009 道旧题中，终点分别答对 782 和 779 题。第十项 ab 的终点答对数分别为 252 和 231。[按样本分组对照](experiments/lgr/report/figures/gap-stream-sample.pdf) · [所有配对区间](experiments/lgr/report/paired.md)

**共同答对题的保留。** 在完整任务流的前九项，按 LGR 和对照各自刚学完该项时的生成结果，将题目分为共同答对、仅 LGR 答对、仅对照答对和都答错四组。LGR 和 InfLoRA 共同答对 1,042 题，终点各答对其中 802 和 1,027 题。四组的终点答对数差依次为 $-225,+45,-80,+20$，再加上第十项的 $+7$，十项合计 $-233$。共同答对组的 $-225$ 中，binary_alternation、binary_matrix 和 rotate_matrix 分别为 $-58,-78,-49$。LGR 与输出回放共同答对 981 题，终点各答对其中 766 和 901 题。不同对照的分组由各自训练结果决定。[各对照的共同答对题](experiments/lgr/report/retention.md#两种方法刚学完时都答对的题) · [逐项分解](experiments/lgr/report/shared-answers.csv)

**失答的具体形式。** 在完整流中，按 LGR 从即时到终点净减少的答对数排序，前三项 binary_matrix、binary_alternation、rotate_matrix 分别净少 80、52、49 题。以下统计刚学完答对、终点答错的题。binary_matrix 的 80 题中，45 题仅错一个矩阵元素，18 题错两个，1 题的输出矩阵等于输入。顺序 LoRA 在该任务失答 211 题，其中 200 题的输出矩阵等于输入。binary_alternation 的 77 道 LGR 失答题中，51 题的交换次数相差 1，19 题被回答为无解。rotate_matrix 的 49 道 LGR 失答题中，14 题仅错一个矩阵元素，11 题错两个，2 题格式无效。各项分数仍按整题判定。[三项逐方法统计](experiments/lgr/report/retention.md#三项旧任务的失答形式)

**独立推理复核。** 早期 InfLoRA 与 Mixed LoRA 记录未包含最外层推理脚本的文件摘要。用当前脚本在空目录中重新生成 InfLoRA 全十阶段的 25,600 条输出和 Mixed LoRA 终点的 2,560 条输出。逐题文本、token、停止原因和判分均一致。复测不另计入样本量。[复测与归档](experiments/lgr/README.md#实施与复现)

**切换实验的预算。** 各组共用第八阶段模型和第九项的 153,536 个监督 token。InfLoRA 沿用原训练环境得到的权重，训练 786,432 个参数，两次标定另读 73,726 个输入 token。LGR 训练 1,572,864 个参数，为教师、历史题与核验另读 1,945,470 个输入 token。生成评测统一使用本机 vLLM 与合并的 BF16 权重。

**相同训练状态下的单步复算。** 观察到第九项的早期缩步后，在 LGR 第九项的第 200、600、1,000、1,400 步各保存一份权重和优化器状态。每处重放随后的 16 步，以原记录中的实际更新推进轨迹。各对照在同一状态、同一批新旧题和相同随机投影下计算完整提议，表中读数均在缩步前测量。单步读出使用未合并的当前分支和参考答案前缀。各列交叉熵下降量以 $10^{-3}$ nat 为单位。当前训练批按答案 token 等权，开发题按题等权，最后对 64 步等权。新项共 256 题，旧项共 512 题。最后一列给出 512 个旧训练题次中实测风险超过 $\max(0.01,R_i)+10^{-6}$ 的题次。

| 提议 | 训练一阶预测 | 训练实测 | 新项开发题 | 旧项开发题 | 实测超额题次 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LGR | 41.9775 | 29.5144 | −11.4985 | −1.9146 | 88 |
| 合并方向 | 39.3304 | 28.0042 | −7.4917 | −4.4566 | 77 |
| 按轮方向、逐轮平方 | 41.9946 | 29.4729 | −7.7972 | −1.5720 | 80 |
| 合并方向、逐轮平方 | 39.9114 | 28.4400 | −7.2989 | −2.7179 | 75 |
| 当前状态下的普通 Adam | 41.6064 | 29.3772 | −5.0737 | −2.1374 | 138 |

LGR 的训练一阶预测在 64 个状态均高于合并方向，训练实测下降量在 35 个状态更大，新项开发题下降量在 29 个状态更大。四个受约束的提议均预测超额 0 题次。对 LGR 分别只在一次调用中写入提议，四个响应相加后的平方范数总和与逐轮平方范数总和之比为 2.592。合并方向的对应比值为 2.784。

LGR 的 60 个非核验步均按提议写入，其中 50 步至少有一道旧训练题超额，共 83 / 480 题次。其余 4 个核验步中，1 步接受完整提议，3 步缩至零，核验后均满足当步上限。

**历史约束分解。** 对上述 64 个状态，固定候选空间、使用全部旧题信息的修复方向和更新半径，枚举八项旧题不等式的全部 256 个子集。全部约束下的平均最优一阶下降量为 0.041977，移除所有旧题不等式后为 0.042989。按 Shapley 值分摊二者之差，caesar_cipher 和 cryptarithm 合计占 79.50%，isomorphic_strings 和 rotate_matrix 合计占 0.92%。前两项在入口时的开发集分数分别为 0.00 和 0.39，后两项分别为 91.02 和 99.22。第九项完整训练后，前两项合计净失答 1 题，后两项合计净失答 50 题。[单步复算明细](experiments/lgr/report/finite.md) · [逐任务约束分解](experiments/lgr/report/constraints.md)

这 64 个状态中，局部约束代价最高的 4 步合计占总代价的 72.20%。前述两组旧任务在入口分别答对 1 / 512 和 487 / 512 题。第二组失答 58 题、新答对 8 题。分解时固定了包含全部旧题信息的修复方向，只改变求解时纳入的约束子集。

**共同起点下第九项的全部 1,600 步。** 在上述窗口分析后，沿原轨迹重放每个更新，逐步核对日志、四个保存点及终点因子。1,499 个未核验步中，1,168 步至少有一道被抽中的旧题超出当步上限，合计 1,990 / 11,992 题次。超额中位数为 0.002629，241 题次的超额大于 0.01。101 个核验步中，80 步缩小，包含 67 步缩至零，实际写入后超限 0 / 808 题次。

每道缓存题各抽中 50 次。以每道题的风险累计变化计，抽中该题的更新合计平均 $-0.37848$，相邻两次抽中之间合计平均 $+0.34176$。首次抽中前及末次抽中后分别为 $+0.04086$、$+0.00188$，四项合计 $+0.00602$。首尾差包含权重合并和批次形状引起的舍入差异。

在这 1,600 个状态上重新枚举旧题约束子集，无约束和有约束时的一阶下降量均值分别为 0.051140 和 0.049575。caesar_cipher 与 cryptarithm 共占约束代价的 54.79%，isomorphic_strings 与 rotate_matrix 共占 4.08%。代价最高的 100 步占总量的 80.86%。移除这 100 步后，前述两组分别占余下代价的 48.03% 和 2.93%。[逐项风险与约束分解、数值核验](experiments/lgr/report/trajectory.md)

**旧题预测距离与失答。** 观察第九项的切换结果后，用各旧任务退出时的教师和参考答案前缀，在入口及出口重新计算预测距离 $R_8,R_9$。按 $R_9>\max(R_8,0.01)+10^{-6}$ 分组。下表的缓存风险为 256 道训练缓存题的平均 $R_9$，开发风险为入口答对的 1,050 道开发题的平均 $R_9$。末两列的分母分别是该方法中超额和未超额的入口答对题数，分子为其中的失答数。分组使用第九阶段结束后的预测。

| 第九项训练 | 缓存风险 | 开发风险 | 超额组失答 | 未超额组失答 |
| --- | ---: | ---: | ---: | ---: |
| LGR | 0.0235 | 0.1116 | 108 / 290 | 9 / 760 |
| 合并方向 | 0.0301 | 0.1221 | 104 / 282 | 8 / 768 |
| 按轮方向、逐轮平方 | 0.0219 | 0.1100 | 117 / 294 | 11 / 756 |
| 合并方向、逐轮平方 | 0.0259 | 0.1322 | 121 / 306 | 3 / 744 |
| 按样本分组 | 0.0194 | 0.0910 | 98 / 270 | 12 / 780 |
| 输出回放 | 0.0059 | 0.0493 | 35 / 185 | 14 / 865 |
| 逐任务 LoRA | 0.7193 | 0.5447 | 355 / 521 | 6 / 529 |
| InfLoRA | 0.0259 | 0.0097 | 5 / 59 | 7 / 991 |

在 LGR 的 isomorphic_strings 和 rotate_matrix 两项上，64 道缓存题均未超额，487 道入口答对的开发题中有 85 道超额，其中 56 道失答。另取第八阶段原生成序列为前缀，以第八阶段分布为参照。117 道 LGR 失答中有 8 道题的平均距离不超过 0.01，这 8 道中有 6 道在首次分歧位置的距离大于 0.01。训练后端与 vLLM 在首次分歧及之前均逐位一致的 98 道失答中，6 道的题平均距离不超过 0.01，其中 5 道在首次分歧处超过 0.01。[两种前缀和后端复核](experiments/lgr/report/protection.md)

**其余旧训练题。** 固定相同的第八阶段入口和八个第九阶段出口，补测每项未进入当前缓存的 1,568 道旧训练题。表内训练题均已在各自原任务上训练 16 遍。开发列包含全部 2,048 题，上表的开发列只统计入口答对的 1,050 题。各列均值在题内按目标位置等权，题间等权。InfLoRA 与逐任务 LoRA 只复用分组索引，训练第九项时未使用该缓存。

| 阶段与方法 | 缓存 256 题 | 其他旧训练 12,544 题 | 开发 2,048 题 |
| --- | ---: | ---: | ---: |
| 共同入口 $R_8$ | 0.01753 | 0.01780 | 0.10419 |
| LGR $R_9$ | 0.02355 | 0.15818 | 0.34563 |
| 合并方向 $R_9$ | 0.03007 | 0.16018 | 0.34832 |
| 按样本分组 $R_9$ | 0.01944 | 0.14580 | 0.31503 |
| 输出回放 $R_9$ | 0.00594 | 0.04752 | 0.18494 |
| 逐任务 LoRA $R_9$ | 0.71925 | 0.63140 | 0.76905 |
| InfLoRA $R_9$ | 0.02594 | 0.02411 | 0.12722 |

在 LGR 的 isomorphic_strings 上，缓存、同项其他训练题和开发题的平均 $R_9$ 依次为 0.000456、0.283140、0.408183。rotate_matrix 的相应均值为 0.000140、0.013283、0.018156。[八组结果、逐项数据与局部敏感度](experiments/lgr/report/coverage.md)

**缓存批次复核。** 以上共同起点实验的 256 道缓存题在每项退出时按 12、12、8 题保存教师，上表以每批 8 题读取入口和出口。改用保存教师时完全相同的批次与题序，LGR 缓存的平均 $R_8$ 为 0.01746，$R_9$ 为 0.02342，超额题数从 103 变为 105，有 10 题改变分组。isomorphic_strings 与 rotate_matrix 两项的 64 道缓存题仍均未超额。其余训练题和开发题的各次读出均使用相同的 8 题分批。

**完整流的旧题预测距离。** 对完整流的前九项，沿同一道题的参考答案前缀，比较该项刚学完和第十项结束时的末轮分布。每种方法使用自己的历史教师。14,400 道旧训练题按是否参与后续任务的缓存分为三组。另取全部旧任务开发题。先在各项内按题平均，再对任务等权。第九项没有题目移出缓存，移出列只取前八项。InfLoRA 仅按同一题号分组，训练未使用缓存。

| 方法 | 保留 256 题 | 移出 466 题 | 从未入缓存 13,678 题 | 开发 2,304 题 |
| --- | ---: | ---: | ---: | ---: |
| LGR | 0.01840 | 0.34103 | 0.37345 | 0.54284 |
| 合并方向 | 0.01482 | 0.32740 | 0.35928 | 0.53596 |
| 按样本分组 | 0.01975 | 0.31785 | 0.38975 | 0.54600 |
| 输出回放 | 0.00211 | 0.05547 | 0.09242 | 0.23392 |
| InfLoRA | 0.02971 | 0.02651 | 0.02731 | 0.13804 |

逐项比较保留题和从未入缓存题，四种使用缓存的方法在九项上均为保留题的平均距离较小。InfLoRA 按相同题号分组时有五项符合这一关系。将四列都限定在前八项后，LGR 在保留、移出、从未入缓存和开发四组的平均距离依次为 0.01900、0.34103、0.39745 和 0.56659。InfLoRA 的相应读数为 0.03189、0.02651、0.02902 和 0.14970。[五种方法的前八项对照](experiments/lgr/report/coverage.md#完整流中统一只取前八项) · [逐项读数](experiments/lgr/report/stream-memory-tasks.csv)

读出时对齐两次前向的题序、填充和每批最多 12 题的布局，五种方法重复读取同一模型的最大自距离均为 0。固定教师并将另一端改成每批 8 题，LGR 在开发题上的最大自距离为 0.786939，终点距离均值由 0.54284 变为 0.54277，按 $R>0.01$ 划分时有 19 题改变组别。

在 LGR 刚学完时答对的 1,142 道旧开发题中，终点 $R>0.01$ 的 523 题失答 279 题，其余 619 题失答 5 题。在 LGR 与 InfLoRA 起初都答对的 1,042 题上，按题等权的终点平均距离分别为 0.23776 和 0.01383。其中 792 题终点均答对，235 题仅 LGR 失答，10 题仅 InfLoRA 失答，5 题终点均答错。该分组使用训练结束后的预测。[完整流和逐任务分组](experiments/lgr/report/coverage.md#从各任务学完到第十项终点) · [同题统计](experiments/lgr/report/common-memory.csv) · [两种轨迹下的预测距离](experiments/lgr/report/figures/memory.pdf)

#### 固定 Adam 步长的跨轮更新几何

在第八至第九项切换的原 LGR 轨迹上，逐步固定参数、批次和动量，以同状态的 Adam 提议 $s_0=\sum_{d=1}^4 u_d$ 为参照。候选空间 $\mathcal S=\operatorname{span}\{u_1,\ldots,u_4\}$ 只含四轮方向，去掉 §2.4 的历史修复方向。步长 $r=\|s_0\|_2$ 在可训练 LoRA 因子坐标中度量。记 $g$ 为当前批末轮交叉熵的梯度，$g_\parallel$ 为其在 $\mathcal S$ 上的正交投影。

固定步长时，最大一阶下降量为 $m=r\|g_\parallel\|_2$。再令 $-g^\top s=-g^\top s_0$，可行更新沿 $-g_\parallel$ 的投影固定。设 $c=-g^\top s_0/m$，正交分量的范数为 $r\sqrt{1-c^2}$。将正交分量反向可达到最大夹角 $2\arccos c$。

1,600 步中有 1,599 步的 Adam 一阶下降量为正。对这些步骤，最大相对提升 $1/c-1$ 的中位数为 **1.66%**，最大可行转角的中位数为 **20.74°**，最大相对步差的中位数为 35.99%。三者均为同一个 $c$ 的函数。

在固定步长和一阶下降量的条件下，用 §2.4 的探针估计各旧题残差变化的平方范数，只用二次项选方向。下表报告局部平方扰动相对同状态 Adam 的变化。总量先求和再计算相对变化，任务等权列先对每一项分别计算比例。

| 选方向时使用的探针 | 有效步数 | 总量变化 | 八项等权 | 最后 400 步总量变化 |
|---|---:|---:|---:|---:|
| 当步八项，原探针计分 | 1,599 | −28.25% | −19.90% | −21.87% |
| 当步另七项，留出项计分 | 1,599 | −2.54% | −0.87% | +5.70% |
| 截至上一步的最近至多 32 步，当步计分 | 1,598 | −7.55% | −2.61% | +4.98% |

第一行使用同一组随机探针选方向和计分。第二行每步分别求出八个方向，留出仅限该步。第三行另排除无先前记录的首步。最后 400 步含 399 个有效步。候选均未写回模型，该诊断没有测量改变方向后的真实损失或长期遗忘。[几何推导与对照](experiments/lgr/report/geometry.md) · [逐任务图](experiments/lgr/report/figures/geometry.pdf) · [逐步记录](experiments/lgr/report/geometry-steps.csv)

### 4.18 Ouro 在 CRG 上的跨轮优化器

[方法 §2.5](#25-固定步长与一阶下降量的跨轮优化器) · [预算与复现](experiments/loop_adam/README.md) · [结果汇总](experiments/loop_adam/report/README.md) · [阶段矩阵](experiments/loop_adam/report/matrices.md) · [逐任务结果](experiments/loop_adam/report/tasks.md) · [逐题配对区间](experiments/loop_adam/report/paired.md) · [训练日志与成本](experiments/loop_adam/report/training.md) · [实验图](experiments/loop_adam/report/figures/README.md)

Ouro-1.4B 按 CRG 原顺序学习十项，种子 101。每项 1,600 道训练题各重复 16 次，全程 256,000 题次、4,616,784 个监督 token、16,000 次更新。仅在末轮计算任务交叉熵。每个阶段结束时，以 vLLM 在原生四轮下贪心生成全部十项各 256 道开发题。推理时不提供任务编号。各组独立训练，组间不共享后续检查点。

顺序 LoRA 全程更新同一组秩 8 因子，连续保留 AdamW 状态，学习率为 0.0003。InfLoRA 每项建立至多秩 8 的分支，按原协议冻结输入基、重置 AdamW 并使用 0.0005 的学习率。两种方法各自重跑原生 AdamW 对照，下文简写为 Adam。启用历史响应的组离开前九项时各对当期训练池做一次无梯度前向，额外计 14,400 题次。InfLoRA 自身的输入基标定另计 2,560 题次。

**同机配对。** 同一宿主下，原生 Adam 与跨轮组的首项逐步交叉熵、梯度范数、更新范数、结束因子及全部 2,560 道生成结果相同。与 §4.17 的原生记录相比，两种宿主各自的 16,000 个训练批次和监督 token 数相同，第一次更新前的批损失分别为本轮 4.678844、历史 4.689050。所有优化器分差均在本轮同机训练中计算。[原生复跑核验](experiments/loop_adam/README.md#本机原生复跑与历史记录)

**主比较。** $A$ 为各任务刚学完时的十项均分，$P$ 为终点十项均分，$F$ 为前九项从刚学完到终点的平均净下降。三者满足 $P=A-0.9F$。失答和新答对按前九项的 2,304 道题计数。

| 宿主 | 更新 | 即时 $A$ | 终点 $P$ | 净遗忘 $F$ | 失答 | 新答对 |
|---|---|---:|---:|---:|---:|---:|
| 顺序 LoRA | Adam | 55.55 | 28.32 | 30.25 | 742 | 45 |
| 顺序 LoRA | 跨轮 | 55.04 | 26.91 | 31.25 | 755 | 35 |
| InfLoRA | Adam | 51.02 | 50.94 | 0.09 | 32 | 30 |
| InfLoRA | 跨轮 | 51.41 | 51.29 | 0.13 | 35 | 32 |

下表为跨轮减同一宿主的 Adam，单位为百分点。括号中是按任务分层、同题配对重抽 10,000 次得到的 95% 区间。训练种子、任务顺序与模型均固定，区间只度量开发题抽样差异。

| 宿主 | 即时差 $\Delta A$ | 净遗忘差 $\Delta F$ | 保留贡献 $-0.9\Delta F$ | 终点差 $\Delta P$ |
|---|---:|---:|---:|---:|
| 顺序 LoRA | −0.51 [−1.60, +0.59] | +1.00 [−0.56, +2.56] | −0.90 | −1.41 [−2.46, −0.35] |
| InfLoRA | +0.39 [−0.82, +1.56] | +0.04 [−0.87, +0.95] | −0.04 | +0.35 [−0.90, +1.56] |

**按任务和阶段分解。** 顺序 LoRA 的跨轮组刚学完合计少答对 13 题，之后的旧题净变化比 Adam 少 23 题，终点少 36 题。binary_alternation 刚学完少 23 题，终点少 33 题。jugs 刚学完多 4 题，终点少 29 题。跨轮组在第 7 至 10 阶段的 jugs 答对数依次为 84、59、0、0，格式有效数为 256、249、6、0。Adam 同期答对数为 80、49、52、29，格式有效数为 255、256、256、256。两组在这四个阶段的 jugs 均无输出达到长度上限。[逐格计数](experiments/loop_adam/report/cells.csv) · [逐阶段任务曲线](experiments/loop_adam/report/figures/scores-lora.pdf)

InfLoRA 的跨轮组刚学完合计多答对 10 题，旧题净变化比 Adam 少 1 题，终点多 9 题。binary_alternation 多 15 题，binary_matrix 少 9 题，string_manipulation 少 7 题。固定全部训练过程、每次去掉一个评测任务后，九项终点均分差在顺序 LoRA 上为 −2.04 至 −0.13，在 InfLoRA 上为 −0.26 至 +0.78 个百分点。[分差来源](experiments/loop_adam/report/path.md) · [InfLoRA 任务曲线](experiments/loop_adam/report/figures/scores-inflora.pdf)

在前九项刚学完时双方都答对的题目中，顺序 LoRA 的共同题为 1,076 道，跨轮与 Adam 在终点分别保留 385 和 405 道，其中 332 道双方都保留。InfLoRA 的共同题为 955 道，终点各保留 933 道，双方都保留 915 道，仅一方保留的各有 18 道。这里允许中途失答后恢复。[共同答对与旧题去向](experiments/loop_adam/report/retention.md) · [逐题交集](experiments/loop_adam/report/path.md)

**实际更新。** 在有历史信息的 14,400 步中，顺序 LoRA 采用 12,546 次跨轮提议，InfLoRA 采用 13,432 次。实际采用的提议与同状态 Adam 步的距离除以 Adam 步长，中位数分别为 0.303 和 0.328。顺序 LoRA 在第八阶段有 876 步未通过写入精度复核，沿用 Adam，合计占该阶段原生提议步长之和的 0.483%。[更新复核](experiments/loop_adam/README.md#小步长时的写入复核) · [各阶段统计](experiments/loop_adam/report/steps.csv)

**机制对照。** 全空间转向在当前可训练因子的整个空间内计算历史响应梯度，将其与 Adam 步投影到当前任务梯度的正交补，在两者张成的平面内转向。与跨轮方法使用相同的历史统计规则、单步范数和梯度内积约束。历史正则使用相同的历史统计规则，直接将正则梯度与任务梯度相加，联合裁剪后由 AdamW 更新，无转向步骤。第一项只用末轮交叉熵，其余各项使用

$$
\mathcal L_k=\mathrm{CE}_4+\frac{\mathcal R(M)}{\max(B_{<k},10^{-12})},\qquad
B_{<k}=\frac{1}{k-1}\sum_{i<k,\ell}\left\|M_{i\ell} C_{i\ell}^{1/2}\right\|_F^2.
$$

按样本分组的对照把同一批次的样本按行切成连续四组。在 15、16、17 题的批次中，四组的大小依次为 (4,4,4,3)、(4,4,4,4)、(5,4,4,4)。每组都用全批监督 token 数作分母。一次前向后，先求交叉熵对 logits 的梯度，再按样本组做四次从 logits 到参数的向量雅可比乘积，替代 §2.5 中按轮拆分的四个梯度。原生 Adam 步、二阶矩和当前梯度约束仍使用独立的全批反传。两种分组均以历史响应误差选向，训练轨迹独立。

各组的底座始终冻结。表中学习增益为第 2 至 10 项刚学完与学前的得分差均值。按原生 Adam、跨轮重组、按样本分组的顺序，顺序 LoRA 单卡累计训练时间为 3.54、3.73、12.36 小时，InfLoRA 为 3.55、3.59、12.14 小时。计时含标定与保存，不含开发集生成。[各组成本](experiments/loop_adam/report/costs.csv)

| 宿主 | 更新 | 即时 $A$ | 终点 $P$ | 净遗忘 $F$ | 学习增益 | 失答 | 新答对 |
|---|---|---:|---:|---:|---:|---:|---:|
| 顺序 LoRA | 全空间转向 | 39.57 | 16.56 | 25.56 | 38.28 | 635 | 46 |
| 顺序 LoRA | 历史正则 | 53.83 | 36.64 | 19.10 | 51.30 | 501 | 61 |
| 顺序 LoRA | 按样本分组 | 37.23 | 23.32 | 15.45 | 32.99 | 473 | 117 |
| InfLoRA | 全空间转向 | 2.50 | 2.34 | 0.17 | 1.95 | 4 | 0 |
| InfLoRA | 历史正则 | 52.19 | 52.23 | −0.04 | 56.81 | 30 | 31 |
| InfLoRA | 按样本分组 | 34.34 | 34.18 | 0.17 | 37.28 | 18 | 14 |

**分组与转角。** 按轮和按样本分组的已接受步均有三维可动空间。顺序 LoRA 的两组分别接受 12,546 和 14,256 次转向，实际写入的更新与同状态 Adam 提议的夹角中位数为 17.41° 和 73.56°。InfLoRA 对应的接受次数为 13,432 和 14,137，夹角中位数为 18.87° 和 76.22°。按样本分组相对各自的原生 Adam，顺序 LoRA 刚学完少答对 469 题，终点少 128 题。InfLoRA 刚学完少答对 427 题，终点少 429 题。[逐阶段转角](experiments/loop_adam/report/turns.csv) · [各阶段与已见任务的均分](experiments/loop_adam/report/figures/stages.pdf)

四份按样本分组的预条件方向之和与原生 Adam 提议的相对范数误差，在顺序 LoRA 最初两步和 InfLoRA 各项第一步超过 0.01，最大值为 2.17755。该范围内，顺序 LoRA 未转向，InfLoRA 的实际调整距离除以原生步长最大为 0.000525。分组方向用于构造可动空间，两种分组的实际转角没有匹配。[梯度与方向误差](experiments/loop_adam/report/reconstruction.csv)

**历史正则与同宿主 Adam 的事后比较。** 顺序 LoRA 刚学完少答对 44 题，之后旧题的净变化多 257 题，终点多答对 213 题，均分差 +8.32 个百分点。终点增量中 binary_matrix 和 rotate_matrix 分别占 88 和 84 题。前九项刚学完时共同答对 1,060 题，历史正则组在终点保留 604 题，Adam 保留 404 题，其中 342 题两组均保留。InfLoRA 刚学完多答对 30 题，之后旧题的净变化多 3 题，终点多答对 33 题，均分差 +1.29 个百分点。binary_alternation 贡献 23 题。[同一宿主下的配对差](experiments/loop_adam/report/adam.md) · [逐项拆分](experiments/loop_adam/report/adam-tasks.csv)

**八个终点分差的事后同时区间。** 将两种宿主的四种更新分别与本宿主 Adam 比较。每次按任务分层、同题配对重抽样，计算八个终点分差各自偏离原估计的绝对值，取其中的最大值。10,000 个最大值的第 95 百分位数为 1.836 个百分点。下表给出终点差及用此共同半宽得到的近似 95% 同时区间。该范围只覆盖列出的八个终点分差，不包括训练随机性和顺序变化。[单项区间及同时区间](experiments/loop_adam/report/adam.md)

| 更新相对 Adam | 顺序 LoRA 终点差 | InfLoRA 终点差 |
|---|---:|---:|
| 跨轮重组 | −1.41 [−3.24, +0.43] | +0.35 [−1.48, +2.19] |
| 历史正则 | +8.32 [+6.48, +10.16] | +1.29 [−0.55, +3.12] |
| 全空间转向 | −11.76 [−13.59, −9.92] | −48.59 [−50.43, −46.76] |
| 按样本分组 | −5.00 [−6.84, −3.16] | −16.76 [−18.59, −14.92] |

在两条历史正则轨迹的第 2 至 10 项，每一步用正则梯度范数除以任务与正则相加后的总梯度范数。顺序 LoRA 的 14,400 个比值中位数为 7.942%，InfLoRA 为 0.0338%。测量在梯度裁剪和 AdamW 预处理之前进行。两项梯度可能部分抵消，顺序 LoRA 有 313 步的比值超过 100%。[各阶段梯度分位数](experiments/loop_adam/report/penalty.csv)

顺序 LoRA 在必须改变输入的 233 道 binary_matrix 题中，Adam 和历史正则刚学完分别答对 232 和 229 题，学完下一项后为 68 和 223 题，终点为 0 和 80 题。相应的 192 道 rotate_matrix 题中，刚学完分别答对 191 和 178 题，学完下一项后为 46 和 103 题，终点为 5 和 89 题。两个子集在终点合计有 164 题只有历史正则答对，其中 160 题两组的输出均格式有效且未到长度上限。Adam 在这 160 题中有 75 题原样返回输入，85 题输出其他错误矩阵。没有只由 Adam 答对的题。[矩阵题逐阶段曲线](experiments/loop_adam/report/figures/matrices.pdf) · [同题计数](experiments/loop_adam/report/errors-matrix-pairs.csv)

**阶段内的位移。** 事后对每项的 1,600 个实际因子更新 $s_t$ 计算 $D=\|\sum_t s_t\|$ 和 $S=\sqrt{\sum_t\|s_t\|^2}$。由 $D^2-S^2=2\sum_{t<u}\langle s_t,s_u\rangle$，$D/S<1$ 表示各对更新的内积和为负。第 2 至 10 阶段，两种宿主的全空间转向均有 9 个阶段满足此条件，原生 Adam 与跨轮重组均为 0 个。按 Adam、跨轮、全空间的顺序，顺序 LoRA 的九阶段 $D/S$ 中位数为 4.012、3.792、0.363，InfLoRA 为 4.768、4.278、0.042。按样本分组在两个宿主上分别有 2、4 个阶段满足此条件，九阶段中位数分别为 1.358、1.270。各轨迹独立演化，单步约束在同一状态内核对。[逐阶段训练损失、位移与即时得分](experiments/loop_adam/report/motion.md) · [净位移比与学习增益图](experiments/loop_adam/report/figures/motion.pdf)

**相邻更新的内积。** 对两种宿主各自的原生 Adam、跨轮、全空间三组，从第 15,600 步的重启文件恢复独立副本，事后重放末项 ab 的最后 400 步。六组各 400 行日志均与原训练记录逐字段相同，末项因子摘要一致。每组包含 399 个相邻步对。按原生 Adam、跨轮、全空间的顺序，顺序 LoRA 的实际更新中相邻内积为负的步对数为 1、26、386，InfLoRA 为 0、51、399。全空间组中，顺序 LoRA 和 InfLoRA 的相邻实际步余弦中位数分别为 −0.852 和 −0.934。在这两条轨迹的相同状态下，转向前的相邻 Adam 提议余弦中位数分别为 +0.852 和 +0.996。重放只覆盖末项最后四分之一。[内积与净位移分解](experiments/loop_adam/report/adjacent.md) · [逐步余弦图](experiments/loop_adam/report/figures/adjacent.pdf)

**输出的事后核对。** 保持原评分不变，另取四个任务检查输出。顺序 LoRA 跨轮组的终点 jugs 在只补全 JSON 封装、允许逗号和换行分隔动作时答对 8 题。加入分号、空白、末尾分隔符和成对双引号后，256 题的动作均可解析。9 题达到目标，101 题的动作数低于最短解，其余 146 题长度足够但未解出。原生 Adam 终点的 29 道正确答案均符合原格式。

binary_alternation 有 1 道开发题的答案为 10。顺序 LoRA 的跨轮组与 Adam 在终点分别有 159、65 次输出 10。binary_matrix 有 233 道题必须变换输入。上述两组在这个子集上刚学完时分别答对 231、232 题，终点均为 0。rotate_matrix 的相应子集有 192 题，刚学完时分别答对 190、191 题，终点为 14、5 题。[格式与内容的逐项计数](experiments/loop_adam/report/errors.md)

**给定首个符号的条件生成。** 冻结上述四条主训练流在第 7 至 10 项结束时的权重，分别在倒水题上预填原生成的首 token 或统一预填 JSON 字符串数组的起始符号 `["`，再贪心续写。顺序 LoRA 跨轮组在第 9、10 阶段预填原首 token 后均答对 0 题。指定起始符号后，两阶段各有 256 题格式有效，分别答对 29、18 题。预填可改变后续动作。四组共 4,096 题次中，预填原首 token 重放与原生成有 326 次序列不同，正确转错误和错误转正确各 34 次。条件生成分数单独报告，主成绩保持不变。[逐阶段条件生成及重放核验](experiments/loop_adam/report/jug-prefix.md)

**固定状态下的一步更新。** 在跨轮组学习第 2 至 10 项时，各保存完成 400、800、1,200 步的训练状态。两种宿主各有 27 个状态，重放下一步的训练日志均与原记录相符。从同一状态分别执行一步 Adam、跨轮重组和全空间转向。每阶段将每项已见任务的 256 道开发题不重叠地分成 86、85、85 题，分配给三个状态。每种更新在每种宿主上共测量 2,304 个当前任务题次和 11,520 个旧题次。评测结果不写回训练。

表中前三列数值为同状态 Adam 更新后的损失减候选更新后的损失，单位为 $10^{-4}$ nat/token，正值表示候选损失较低。训练批内按监督 token 加权，开发题先对题内答案 token 取平均，再按题平均。旧任务等权。三个数值列均在阶段内按开发题分片大小 86、85、85 对状态加权，九个阶段等权。最后一列按状态计数，分母包含回退到 Adam 的状态。[损失与方向导数](experiments/loop_adam/report/transfer.md) · [逐状态散点图](experiments/loop_adam/report/figures/transfer.pdf)

| 宿主 | 候选 | 训练批 | 新题 | 旧题 | 新旧题损失均降低 |
|---|---|---:|---:|---:|---:|
| 顺序 LoRA | 跨轮 | −4.078 | +4.370 | +4.350 | 8/27 |
| 顺序 LoRA | 全空间转向 | +24.250 | +10.004 | +61.070 | 13/27 |
| InfLoRA | 跨轮 | −1.677 | −17.175 | +7.172 | 7/27 |
| InfLoRA | 全空间转向 | +10.055 | +23.885 | +17.267 | 11/27 |

事后将每种宿主的 27 个训练批按全部 8,262 个监督 token 合并，顺序 LoRA 和 InfLoRA 的跨轮训练批损失差分别为 +0.435 和 +0.415，单位同表。此时各阶段的权重随监督 token 数变化。开发题的权重保持不变。[四种汇总口径](experiments/loop_adam/report/transfer.md#训练批损失的汇总口径)

另将全空间提议与 Adam 步的距离设为跨轮提议与 Adam 步的距离，允许误差为 Adam 步长的 $2\times 10^{-5}$。两种宿主各有 23 个状态满足距离匹配且两个提议均通过约束复核。跨轮提议相对该全空间提议同时降低新旧题损失的状态分别为 5 个和 4 个。上述读数采用跨轮训练轨迹上的给定状态，独立训练的终点分数见本节主比较与机制对照。

**同一状态的单步生成。** 将上述单步更新以主实验的合并顺序部署到 vLLM，在相同开发题分片上贪心解码。相同参数共用生成结果。计入同弦长对照和回退前的原始提议后，两种宿主合计执行 100,359 次生成，其中 99,679 次进入至少一组比较。下表为候选减同一状态 Adam 的 pass@1 差，单位为百分点。每阶段内旧任务等权，九个阶段等权。最后两列为相对于 Adam 从错到对和从对到错的题次数，直接累加，后期阶段包含更多旧题。[逐状态数据和同弦长对照](experiments/loop_adam/report/transfer-generation.md)

| 宿主 | 候选 | 新题分差 | 旧题分差 | 新题新增答对 / 失答 | 旧题新增答对 / 失答 |
|---|---|---:|---:|---:|---:|
| 顺序 LoRA | 跨轮 | −0.130 | −0.130 | 8 / 11 | 16 / 32 |
| 顺序 LoRA | 全空间转向 | +0.174 | −0.117 | 24 / 20 | 27 / 33 |
| InfLoRA | 跨轮 | +0.043 | +0.137 | 10 / 9 | 43 / 29 |
| InfLoRA | 全空间转向 | +0.738 | +0.144 | 32 / 15 | 39 / 35 |

**固定历史输入上的累计偏移。** 事后读取每个旧任务刚学完时的模型，在该任务全部训练题上记录 Q/V 的输入二阶矩。每个宿主内，令 $C_i^\star$ 为 Adam 与跨轮两组退出任务 $i$ 时的输入二阶矩均值。在阶段 $k>i$，对方法 $m$ 的每个投影 $\ell$ 计算

$$
D^m_{ik}=\sum_\ell\left\|(M^m_{k\ell}-M^m_{i\ell})(C^\star_{i\ell})^{1/2}\right\|_F^2,\qquad
E_i^\star=\tfrac12\sum_{m\in\{\mathrm{Adam},\mathrm{loop}\}}\sum_\ell
\left\|M^m_{i\ell}(C^\star_{i\ell})^{1/2}\right\|_F^2.
$$

下表的相对偏移为 $100\sum_{i<10}D^m_{i,10}/\sum_{i<10}E_i^\star$，可以超过 100。历史正则组另作补充测量，只替换分子中的适配权重。旧题净保留是终点分数减各项刚学完时的分数，在前九项上等权平均，等于 $-F$。每种宿主额外使用 27,200 个无梯度训练题次，全部测量在相关模型训练结束后进行。

| 宿主 | Adam 相对偏移 | 跨轮相对偏移 | 历史正则相对偏移 | Adam 净保留 | 跨轮净保留 | 历史正则净保留 |
|---|---:|---:|---:|---:|---:|---:|
| 顺序 LoRA | 187.3303 | 130.2629 | 1.7326 | −30.25 | −31.25 | −19.10 |
| InfLoRA | 1.4485 | 1.1647 | 1.8147 | −0.09 | −0.13 | +0.04 |

每个宿主有 45 个旧任务与后续阶段的组合。顺序 LoRA 的跨轮组在 45 个组合中相对偏移小于 Adam，净保留在 18 个组合中提高、15 个持平、12 个降低。InfLoRA 在 44 个组合中偏移更小，净保留在全部 45 个组合中分别有 20 个提高、16 个持平、9 个降低。同一任务跨阶段复用开发题。该偏移固定了历史输入，未包含上游隐状态在后续训练中的变化。[各阶段与旧任务结果](experiments/loop_adam/report/cumulative.md) · [逐项图](experiments/loop_adam/report/figures/cumulative.pdf)

**历史输入的来源。** 事后保持三种方法的权重和分母 $E_i^\star$ 不变，仅替换上式分子中的输入二阶矩。分别使用 Adam 退出输入、跨轮退出输入和未加载适配器的冻结底座输入。冻结底座在同样的九个旧任务训练池上各做一次前向，额外使用 14,400 个无梯度题次，两个宿主共用。下表为 Adam 减跨轮的终点相对偏移差，单位为百分点，括号中为跨轮偏移更小的组合数。

| 宿主 | 仅 Adam 输入 | 两组各半 | 仅跨轮输入 | 冻结底座输入 |
|---|---:|---:|---:|---:|
| 顺序 LoRA | +60.9824 (45/45) | +57.0674 (45/45) | +53.1524 (45/45) | +57.8582 (45/45) |
| InfLoRA | −0.7989 (9/45) | +0.2838 (44/45) | +1.3665 (45/45) | +1.3080 (44/45) |

将两组历史输入的二阶矩按 $\alpha C_i^{\rm Adam}+(1-\alpha)C_i^{\rm loop}$ 混合，终点偏移差对 $\alpha$ 为线性函数。InfLoRA 的两条轨迹在 $\alpha=0.631066$ 时偏移相同。对共同首项以外的 36 个组合，InfLoRA 在 $\alpha=0$ 与 $\alpha=1$ 时偏移差的符号均相反。改变输入来源不改变任何生成分数。[各阶段的输入来源对照](experiments/loop_adam/report/input-sources.md) · [终点偏移差曲线](experiments/loop_adam/report/figures/input-sources.pdf)

### 4.19 旧状态续算与首次失答

[完整结果](experiments/loop_continuation/report/README.md) · [测量方法](experiments/loop_continuation/README.md) · [固定的预警模型与留出规则](experiments/loop_continuation/forecast.md) · [八幅图](experiments/loop_continuation/report/figures/README.md) · [开发集](experiments/loop_continuation/report/tasks-dev.md) · [训练池](experiments/loop_continuation/report/tasks-train.md)

复用 §4.18 中两种宿主各自的原生 AdamW 和历史响应正则轨迹，种子 101。每条轨迹考察前九项各 256 道开发题。以旧任务 $i$ 刚学完时的模型为旧模型 $o$，学完第 $k$ 项后的模型为新模型 $n$。退出时整题答对，完成十项后答错，计为终点失答。首次失答按退出后第一次整题答错计数，之后恢复仍保留该事件。整题判分均用原 vLLM 贪心生成。

在同一参考文本前缀上，第三轮唯一首选 $c$ 有误、第四轮唯一首选为参考词 $y$、之前的答案位置第四轮均严格选对，定义为纠错位置。每题有多个位置时用提示摘要和固定种子抽取一个用于预警。下表中的“首偏离”统计终点失答中生成首次偏离参考答案落在任意原纠错位置的题数。“原错词”还要求此处输出 $c$。参考偏离单独不决定整题判分。

| 训练轨迹 | 退出答对 | 首次失答 | 终点失答 | 终点失答中有纠错位置 | 首偏离 | 原错词 | 抽中位置且为原错词 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA | 1,182 | 853 | 742 | 187 | 85 | 35 | 27 |
| LoRA + 历史响应 | 1,129 | 586 | 501 | 262 | 195 | 116 | 103 |
| InfLoRA | 1,063 | 49 | 32 | 13 | 10 | 7 | 7 |
| InfLoRA + 历史响应 | 1,087 | 44 | 30 | 14 | 10 | 9 | 9 |

令 $m_{ab}=z_4[y]-z_4[c]$ 为前三轮使用 $a$、末轮使用 $b$ 时相对原对手的优势。原生 Ouro 按调用切换全部 Q/V，保留完整状态。四种前向满足

$$
m_{nn}-m_{oo}=(m_{no}-m_{oo})+(m_{on}-m_{oo})+I,\qquad
I=m_{nn}-m_{no}-m_{on}+m_{oo}.
$$

对 $i<k<10$、有抽中位置且退出至 $k$ 持续答对的题，预测 $k+1$ 首次失答。基础模型使用退出与当前完整模型的优势、对原对手的优势及其是否仍是最强非目标词、第三轮读出、参考前缀可达性、位置与长度、任务及相隔阶段数。扩展模型增加 $m_{on}-m_{oo}$。两者均为 L2 逻辑回归，只从训练池已知结果的更早转移拟合，排除全部开发提示。下表按共同可评分转移汇总。$\Delta\mathrm{LL}$ 为基础减扩展的平均对数损失，$\Delta\mathrm{AP}$ 为扩展减基础的平均精确率。区间固定预测，按提示整簇配对重抽样 2,000 次。

| 训练轨迹 | 开发集转移 | 其中首次失答 | $\Delta\mathrm{LL}$ [95% 区间] | $\Delta\mathrm{AP}$ |
|---|---:|---:|---:|---:|
| LoRA | 75 | 53 | +0.00971 [−0.03490, +0.05563] | +0.01205 |
| LoRA + 历史响应 | 793 | 157 | −0.02290 [−0.03203, −0.01420] | +0.00030 |
| InfLoRA | 464 | 16 | +0.00208 [−0.00169, +0.00600] | −0.00133 |
| InfLoRA + 历史响应 | 708 | 14 | −0.07064 [−0.09640, −0.04669] | −0.00071 |

退出后紧接的一项训练中首次失答的题数依表序为 509、200、15、19。此时尚无 $i<k$ 的预警时点。预警的可评分范围还受选位和历史正反例数量限制。在每个 $k$ 用与逻辑回归相同的历史拟合行重新计算失答比例，赋给该时点所有开发题，开发集对数损失依次为 0.62083、0.50212、0.15218、0.09722。基础模型对应为 0.86888、0.58852、0.28518、0.28447。

四条开发轨迹的 $\Delta\mathrm{LL}$ 区间均未完全落在零以上，两条带历史响应的轨迹均落在零以下。区间条件于固定预测和单一任务顺序，未校正多重比较。相同预测器在训练池按提示分组留出时，$\Delta\mathrm{LL}$ 分别为 −0.03647、−0.02303、+0.00052、−0.02299。完整模型仍胜过原竞争词且 $m_{on}\le0$ 的终点位置分别为 34/357、27/595、2/338、7/412，若加上整题退出至终点每次均答对的条件，分别为 2/14、7/74、0/202、2/250。[预警分解](experiments/loop_continuation/report/prediction.md) · [交叉前向](experiments/loop_continuation/report/summary/interventions.csv)

#### 在实际失答位置逐轮替换

补充分析取开发集整题失答后生成首次偏离参考的位置。要求退出时实际生成该参考词、原生前向到此处逐词严格选对，失答时两个后端首次偏离的词和位置相同且原生首选无并列。固定参考前缀，对每轮的 Q/V 分别使用退出或失答时的权重。在每条轨迹内按旧任务、题号和阶段去重，合计 2,370 个（轨迹、旧任务、题号、阶段）组合，各测 16 种配置。下表按终点失答的可比位置计数，D1 至 D4 表示只换回对应一轮时，参考词严格超过所有竞争词的位置数。各列可重叠。混合配置未重新生成整题。

| 轨迹 | 终点可比 | D1 | D2 | D3 | D4 | D4 恢复中原两轮均对 | D4 恢复中原纠错 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA | 694 | 78 | 116 | 232 | 345 | 315 | 24 |
| LoRA + 历史响应 | 447 | 98 | 184 | 267 | 173 | 121 | 50 |
| InfLoRA | 16 | 3 | 4 | 5 | 6 | 3 | 2 |
| InfLoRA + 历史响应 | 14 | 3 | 4 | 5 | 2 | 1 | 1 |

原第三轮并列的位置未计入最后两列。对普通 LoRA，二进制矩阵与矩阵旋转合计有 427 题终点失答，其中 15 题的首次偏离在原纠错位置。两任务各自单换 D4 恢复 76/241、155/178 个可比参考词。穷举全部组合后，至少要换回两轮才能恢复的分别有 165/241、15/178 个。[逐轮替换及同一位置的配对](experiments/loop_continuation/report/switches.md)

普通 LoRA 由单换 D4 恢复且原第三、四轮均对的 315 个位置中，失答时第三轮仍严格选对 26 个，首选并列 5 个，唯一首选错误 284 个。在这 284 个位置中，252 个第三轮错误词与第四轮相同，32 个不同。若保留失答时的第四轮、只换回旧前三轮，其中 242 个也可恢复参考词。[第三轮读出与两种替换](experiments/loop_continuation/report/summary/third.csv)

再对实际偏离处的完整词表向量计算 $z_{\rm add}=z_{on}+z_{no}-z_{oo}$。对每个词分别相加再确定首选。两种单独替换均能恢复的可比终点失答数依表序为 286、143、3、1，$z_{\rm add}$ 仍将参考词列为唯一首选的分别为 79、54、1、0。普通 LoRA 上述 242 个位置中，参考词、实际错误词、其他词为唯一首选的分别为 59、133、46 个，另有 4 个首选并列。其中二进制矩阵 68 个位置均复现实际错误词，同构字符串 17 个中有 15 个仍将参考词列为唯一首选。LoRA 加历史响应相同筛选条件下有 66 个位置，四类计数依次为 33、31、2、0。[逐词相加对照](experiments/loop_continuation/addition.md) · [各任务结果](experiments/loop_continuation/report/summary/addition.csv)

#### 各轮梯度、累计历史与精度

对每个入选位置，用相同的有效 Q/V 增量位移 $\Delta M$ 和退出模型第 $d$ 次调用对末轮优势的梯度贡献 $G_d$，计算 $u_d=\langle G_d,\Delta M\rangle_F$。四轮都变用 $\sum_d u_d$ 预测优势变化，旧前三轮接新末轮用 $u_4$。相对 RMSE 为预测残差的二范数除以真实变化的二范数。下表的开发集位置包含局部条件成立但退出时整题未通过的题。「抵消」按退出至终点的 $2\sum_{a<b}u_a u_b<0$ 计数。

| 轨迹 | 开发集位置 | 抵消 | 四轮相对 RMSE，下一项 → 终点 | 只变末轮，下一项 → 终点 |
|---|---:|---:|---:|---:|
| LoRA | 357 | 173 | 1.193 → 2.429 | 0.855 → 1.342 |
| LoRA + 历史响应 | 595 | 195 | 0.813 → 1.068 | 0.603 → 0.716 |
| InfLoRA | 338 | 183 | 0.475 → 0.516 | 0.507 → 0.392 |
| InfLoRA + 历史响应 | 412 | 223 | 0.459 → 0.457 | 0.499 → 0.371 |

将每个位置的优势消耗表示为 $1-m_{ab}/m_{oo}$。完整路径用 $ab=nn$，联合路径逐题取 $nn$ 与 $on$ 两种消耗的较大值。以最坏 10% 概率质量的加权均值严格超过 1 计一次触发。训练池逐个旧任务各 45 个 $(i,k)$ 组合中，完整路径真实前向依次触发 43、44、20、21 次，联合路径触发 43、44、25、24 次。对第 $i$ 项后的全部历史取任务等权、任务内入选题等权，完整路径与联合路径的真实前向在四条轨迹均触发 45/45 次。[尾部、矩上界与固定容量估计](experiments/loop_continuation/report/gradients.md)

对各组原训练的第 15,600 至 15,601 步，在独立副本复算原日志中的一步。以下补充检验固定入选开发题、批次和参考位置。步前局部梯度作用于各模式下实际合并权重的前后差。A 沿用合并后的 BF16 权重和 BF16 计算，B 保持相同权重数值改用 FP32 计算，C 在同一冻结底座上用 FP32 合并 Q/V 并计算。各模式相对自身实测的完整路径变化计分。

| 轨迹 | 单步相对 RMSE，A | B | C |
|---|---:|---:|---:|
| LoRA | 0.9988 | 0.0170 | 0.0098 |
| LoRA + 历史响应 | 0.9784 | 0.0128 | 0.0124 |
| InfLoRA | 1.0005 | 0.0079 | 0.0319 |
| InfLoRA + 历史响应 | 1.0003 | 0.0090 | 0.0365 |

额外标定使用前九项各 1,600 道当期训练题。每条轨迹前向 351 个微批，含入选位置的微批各反传一次，共 321、341、335、344 次，训练池标定分别用时 711、749、730、740 秒，含离线方向核验。全部四组标定与离线诊断进程合计 6.73 单卡小时，其中逐词相加对照占 543 秒。训练池题次未计入主监督量。本节未新增持续学习训练轨迹。[精度与重新分批](experiments/loop_continuation/report/approximation/precision.csv) · [开销与后端核验](experiments/loop_continuation/report/compute.md)

### 4.20 相邻阶段的逐轮 Q/V 混合

使用 §4.18 的 Ouro-1.4B 顺序 LoRA + AdamW 轨迹，CRG、种子 101、总呈现量 256k。令 $M_k=B_kA_k$ 表示刚学完第 $k$ 个任务时某个 Q 或 V 投影的完整适配增量。对 $k=2,\ldots,10$，在第 $d$ 轮使用

$$
W_{k,d}=W_0+(1-\alpha_d)M_{k-1}+\alpha_d M_k.
$$

四轮依次使用同一项任务切换对应的两套检查点。每组系数跨样本、生成位置及 24 个物理层固定。K 和其余底座权重冻结，输入从提示开始，隐状态逐轮连续计算。前向计算不接收任务编号。混合只作用于本阶段的推理，下一阶段仍读取原始训练轨迹。§4.19 使用旧题所属任务刚结束时的检查点，本节的旧检查点对所有旧任务和新任务统一取 $k-1$。

N 表示 $\alpha_d=1$，O 表示 $\alpha_d=0$，从左到右为第 1 至第 4 轮。16 种二值组合包括全新 NNNN 和全旧 OOOO。另设四轮均用同一系数的 U25、U50、U75，分别取 0.25、0.50、0.75。先在 FP32 计算两个低秩乘积的加权和，再加冻结权重并转换为 BF16。设 $D=M_k-M_{k-1}$。在 BF16 舍入之前，当前轮数占比为 $\lambda$ 的硬切换和系数为 $\lambda$ 的均匀插值，相对全新的四轮位移平方和分别为 $4(1-\lambda)\lVert D\rVert_F^2$ 与 $4(1-\lambda)^2\lVert D\rVert_F^2$。

令 $s_{ki}$ 为第 $k$ 阶段在第 $i$ 项上以 vLLM 贪心生成的 pass@1，每格 256 题。分别统计九次切换的新任务得分和旧任务均分

$$
A_{2:10}=\frac{1}{9}\sum_{k=2}^{10}s_{kk},\qquad
R_{2:10}=\frac{1}{9}\sum_{k=2}^{10}\frac{1}{k-1}\sum_{i<k}s_{ki}.
$$

上一项取 $s_{k,k-1}$ 的均值。更早项从阶段 3 起先在 $i<k-1$ 内取平均，再对八个阶段等权。终点十项为第 10 阶段十项平均。新题保留的分母是上一阶段答错、当前阶段答对的 1,237 道新任务题。

| 安排 | 新任务 $A_{2:10}$ | 旧任务 $R_{2:10}$ | 上一项 | 更早项 | 终点十项 | 新题保留数 |
|---|---:|---:|---:|---:|---:|---:|
| NNNN | 61.11 | 15.41 | 31.03 | 12.17 | 28.32 | 1,237 |
| NNNO | 43.84 | 19.92 | 40.67 | 15.19 | 22.70 | 802 |
| NNON | 39.97 | 21.34 | 41.49 | 16.39 | 21.21 | 709 |
| NONN | 52.95 | 20.10 | 39.32 | 15.67 | 27.34 | 1,003 |
| ONNN | 57.55 | 17.19 | 34.11 | 13.71 | 27.70 | 1,115 |
| U75 | 57.90 | 20.20 | 40.23 | 15.73 | 26.76 | 1,120 |
| NNOO | 20.53 | 23.44 | 49.18 | 15.71 | 19.18 | 314 |
| NONO | 25.65 | 23.06 | 47.83 | 16.47 | 20.51 | 388 |
| NOON | 23.31 | 22.80 | 46.31 | 16.62 | 19.53 | 319 |
| ONNO | 35.24 | 21.08 | 43.45 | 15.87 | 20.86 | 591 |
| ONON | 31.08 | 22.53 | 43.88 | 17.52 | 20.43 | 509 |
| OONN | 38.80 | 20.96 | 40.80 | 16.22 | 23.36 | 680 |
| U50 | 37.80 | 23.55 | 47.70 | 17.49 | 21.25 | 655 |
| NOOO | 10.63 | 23.51 | 51.48 | 14.76 | 19.41 | 77 |
| ONOO | 15.19 | 24.07 | 50.39 | 16.31 | 19.88 | 205 |
| OONO | 20.83 | 23.85 | 48.09 | 17.39 | 19.65 | 285 |
| OOON | 19.57 | 23.16 | 47.35 | 16.74 | 18.98 | 245 |
| U25 | 21.88 | 24.39 | 50.26 | 16.87 | 19.80 | 297 |
| OOOO | 8.20 | 23.39 | 51.30 | 14.70 | 19.34 | 0 |

19 种安排共用第 1 阶段的评测，其余 9 个阶段分别对全部 10 项生成。共计 1,720 个单元，440,320 次生成，复用同一批 2,560 道开发题。NNNN 含共用第 1 阶段的十项即时均分为 55.55%。[19 张逐阶段矩阵](experiments/depth_mix/report/README.md) · [新旧任务得分图](experiments/depth_mix/report/figures/tradeoff.png)

相对 NNNN，14 种非端点硬切换和 3 种均匀插值的 $A_{2:10}$ 均下降，$R_{2:10}$ 均上升，终点十项均分均下降。按相同新权重平均系数配对，14 种硬切换中有 12 种的两项均值都低于对应的均匀插值。例外是 NNON 相对 U75 的新旧得分差为 −17.93、+1.15 个百分点，OONN 相对 U50 为 +1.00、−2.60 个百分点。这些计数使用点估计。[等占比与跨占比的逐项比较](experiments/depth_mix/report/placement.md)

以 NNNN 为参照，NNNO 的新旧任务分差分别为 −17.27 [−18.88, −15.67] 和 +4.51 [+3.88, +5.12] 个百分点，ONNN 分别为 −3.56 [−4.64, −2.47] 和 +1.78 [+1.39, +2.16] 个百分点。区间以任务为层各重抽 256 个题号，同题在各阶段和各安排下共享抽样次数。使用种子 101，10,000 次配对重采样，报告逐项 95% 区间。训练轨迹和任务顺序固定。

固定另外三轮，把指定轮从上一阶段的 O 改为当前阶段的 N，分别计算八种背景下的分差后等权平均。下表给出百分点差及同一配对方法的区间。[各轮的八种对照](experiments/depth_mix/report/figures/marginal.png)

| 第几轮从 O 改为 N | Δ新任务 | Δ旧任务 | Δ上一项 | Δ更早项 |
|---|---:|---:|---:|---:|
| 1 | +6.44 [+5.96, +6.93] | −0.83 [−0.99, −0.67] | −1.51 [−1.89, −1.13] | −0.68 [−0.87, −0.49] |
| 2 | +13.07 [+12.41, +13.74] | −1.98 [−2.19, −1.77] | −4.79 [−5.31, −4.27] | −0.71 [−0.98, −0.44] |
| 3 | +20.94 [+20.18, +21.69] | −2.84 [−3.12, −2.54] | −7.01 [−7.72, −6.31] | −0.76 [−1.08, −0.43] |
| 4 | +18.03 [+17.16, +18.89] | −2.35 [−2.65, −2.06] | −7.26 [−8.02, −6.49] | −0.17 [−0.47, +0.12] |

第 4、5 项在两个端点上的新题得分均为 0/256。事后单列其余七次切换，NNNN、NNNO、ONNN、U75 的新任务均分依次为 78.57、56.36、74.00、74.39，旧任务均分依次为 14.27、16.72、15.29、16.79。上述七次切换中，OONN 的新任务得分均高于 NNOO。14 种硬切换在 9 个阶段分别与 NNNN 比较，共 126 次。其间，只有第 6 阶段的 ONNN 两项都严格提高，新任务由 91.41% 到 91.80%，旧任务由 5.08% 到 8.83%。[逐阶段新旧任务与终点分差](experiments/depth_mix/report/figures/transitions.png)

第 10 阶段，NNNN 答对 725/2,560 题。在 14 种非端点二值安排中，ONNN 的终点十项均分最高，答对 709 题。相对 NNNN，前九项由错变对 39 题，由对变错 17 题，最后一项由 240/256 降至 202/256。U75 在旧九项由错变对 59 题、由对变错 58 题，最后一项答对 199/256 题。[全部安排的终点逐任务结果](experiments/depth_mix/report/terminal.md)

前九项中有 742 道题在各自任务刚学完时答对、在第 10 阶段 NNNN 下答错。其中 103 道在第 9 阶段仍答对，639 道在第 9 阶段已答错。事后在 14 种非端点硬切换和 3 种均匀插值中，按题统计至少一种安排答对的数量，分别为 97/103 和 74/639。后一组中有 565 道题在这 17 种安排下均答错，包括二进制矩阵的全部 241 道此类失答。并集仅用于统计回答覆盖范围。单独采用 NNNO 时，在这两组中分别恢复 36 道和 22 道，同时将 71 道在刚学完时和第 10 阶段全新模型下均答对的旧题改错。在同一统计口径下，ONNN 恢复 34 道、改错 10 道，U75 恢复 51 道、改错 51 道。[分任务覆盖图](experiments/depth_mix/report/figures/coverage.png) · [计数](experiments/depth_mix/report/support.csv)

九次切换共有 11,520 个旧题题次。以全旧、全新和混合三次判分配对，在全旧对、全新错的 1,151 个旧题题次中，NNNO 恢复了 377 个。另有 253 个在两个端点都错、在 NNNO 下答对。全新答对的旧题中有 225 个被 NNNO 改错。题次直接求和与九次切换等权的 $R_{2:10}$ 使用不同权重。[逐题分解](experiments/depth_mix/report/answers.md)

NNNO 丢失了 435 道从上一阶段答错到当前阶段答对的新题。其中 430 道输出通过格式检查，435 道均未触及长度上限。U75 丢失 117 道，全部输出通过格式检查且均未触及长度上限。

对上一项退出时答对、紧接着学完下一项时答错的 509 道题，有 465 道满足 §4.19 的可比条件。这些题在两项实验中使用相同的两个检查点。NNNO 在原生参考前缀下有 299 道的首个偏离词重新严格排第一。vLLM 从提示生成时有 301 道与原正确序列一致至该位置，其中 198 道最终答对，103 道仍答错。另有 1 道在该位置或更早分叉但最终被判对，共 199 道整题答对。[词级与完整生成的对应](experiments/depth_mix/report/prefix.md) · [干预定义与计分](experiments/depth_mix/README.md) · [对照设计](docs/superpowers/specs/2026-12-28-depth-mix-design.md)

**均匀插值的秩 8 补充对照。** 在已取得 NNNO、ONNN 和 U75 的首组分数后，追加 U75-r8。两端点在每个 Q/V 投影的适配增量秩各为 8。以最大奇异值的 $10^{-6}$ 为相对阈值，在加底座及 BF16 舍入前，9 次切换、48 个投影和 3 个均匀系数对应的 1,296 个插值矩阵数值秩均为 16。对 U75 逐投影保留前八个奇异分量，四轮共用，无额外缩放或训练。第 2 至第 10 阶段补测 90 个单元，共 23,040 次完整生成。主面板与补测共 463,360 次生成。

| 补充对照 | 新任务 | 旧任务 | 终点十项 |
|---|---:|---:|---:|
| U75-r8 | 57.29 | 19.86 | 26.72 |
| U75-r8 减 U75（百分点） | −0.61 [−1.26, +0.04] | −0.34 [−0.58, −0.11] | −0.04 [−0.43, +0.35] |
| U75-r8 减 NNNN（百分点） | −3.82 [−4.90, −2.73] | +4.45 [+3.90, +5.00] | −1.60 [−2.50, −0.70] |

相对 U75，截断后在 13,824 个已见任务题次中有 80 个由错变对，115 个由对变错。该对照只补测 U75，未进入上文的 17 种混合覆盖统计。单独在两组终点失答上，U75-r8 分别恢复 25/103 和 27/639。若将它也加入事后的回答并集，两组覆盖数分别为 97/103 和 75/639。[秩 8 的完整矩阵和逐阶段差异](experiments/depth_mix/report/rank/README.md) · [生成与复测核验](experiments/depth_mix/report/audit.md)

### 4.21 逐轮复用历史子空间

[方法 §2.6](#26-逐轮复用历史子空间) · [实验设置](experiments/depth_reuse/README.md) · [离线预测逐次切换](experiments/depth_reuse/report/forecast/README.md)

Ouro-1.4B 使用相同物理层循环四轮。CRG 采用十项原顺序，共 16,000 次更新，4,616,784 个监督 token。TRACE 采用官方顺序 1 的八项，共 16,163 次更新，15,981,753 个监督 token。两者均为 256,000 题次，种子 101，任务损失为末轮交叉熵。基础 InfLoRA 在各任务开始和结束时各使用 128 条训练记录标定。逐轮复用及两个方向对照在每次切换时在离开当前任务前额外使用 128 条该任务训练记录做前向统计，另在下一任务上使用 128 条训练记录做一次梯度估计。进入下一任务后不回放旧题。

#### 一阶预测与实际交叉熵

CRG 使用 §4.18 的同机静态 InfLoRA 8，TRACE 使用本节去补齐训练的静态 InfLoRA 8。每次切换从刚学完前一任务的模型出发，临时加入下一任务的候选分支。每个投影分配的代价等于历史输出能量乘以给定比例。预测使用当前任务的 128 条训练标定题。实测使用与各自标定题分离的固定训练题，当前任务至多 64 题，每个旧任务至多 16 题。旧题曾参与顺序训练。下降量为更新前减更新后的末轮 CE，单位为 nat/监督 token，包含 EOS。每次切换内旧题按所有旧任务的监督 token 合并加权，随后各次切换等权平均。临时更新在打分后移除。完整训练时新增输出因子以零初始化。

| CRG 预算比例 | 方向与统计 | 预测新题下降 | 实测新题下降 | 实测旧题下降 | 新题下降次数 | 旧题下降次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $10^{-5}$ | 共享方向 | 64.9166 | 0.5503 | −0.7386 | 6/9 | 0/9 |
| $10^{-5}$ | 合并二阶矩 | 91.4217 | 0.4724 | −1.0980 | 6/9 | 0/9 |
| $10^{-5}$ | 逐轮复用 | 131.6394 | 0.1112 | −1.1458 | 4/9 | 0/9 |
| $10^{-4}$ | 共享方向 | 205.2844 | −0.4234 | −3.2656 | 4/9 | 0/9 |
| $10^{-4}$ | 合并二阶矩 | 289.1007 | −0.8844 | −3.3040 | 3/9 | 0/9 |
| $10^{-4}$ | 逐轮复用 | 416.2804 | −1.7057 | −3.8990 | 3/9 | 0/9 |

CRG 的 9 次切换共核对 432 个 Q/V 投影的 DualGPM 子空间摘要，均与训练检查点相同。[逐次切换](experiments/depth_reuse/report/forecast/ouro-crg.md)

| TRACE 预算比例 | 方向与统计 | 预测新题下降 | 实测新题下降 | 实测旧题下降 | 新题下降次数 | 旧题下降次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $10^{-5}$ | 共享方向 | 44.5434 | −0.9026 | −2.0748 | 3/7 | 0/7 |
| $10^{-5}$ | 合并二阶矩 | 69.8033 | −0.9423 | −2.4615 | 4/7 | 0/7 |
| $10^{-5}$ | 逐轮复用 | 79.4429 | −1.0689 | −2.7500 | 3/7 | 0/7 |
| $10^{-4}$ | 共享方向 | 140.8585 | −2.9109 | −5.6103 | 1/7 | 0/7 |
| $10^{-4}$ | 合并二阶矩 | 220.7374 | −2.8423 | −5.6245 | 1/7 | 0/7 |
| $10^{-4}$ | 逐轮复用 | 251.2206 | −3.0183 | −5.9194 | 1/7 | 0/7 |

TRACE 的 7 次切换共核对 336 个 Q/V 投影的 DualGPM 子空间摘要，均与训练检查点相同。[逐次切换](experiments/depth_reuse/report/forecast/ouro-trace.md)

#### 小步长补测

每次切换使用同一能量比例，将三种方向中最大的标定预测降幅限定为 $c$。各方向固定后，另用独立新题计算同一更新的一阶预测。每个基准的第二张表统计逐轮复用相对两种对照的实测下降量严格更大的次数。[正负扰动、误差分解和逐次比较](experiments/depth_reuse/report/forecast/locality/README.md)

| CRG 上限 c | 方向与统计 | 标定预测 | 独立新题预测 | 实测新题下降 | 实测旧题下降 | 新题下降次数 | 旧题下降次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 共享方向 | 0.0480 | 0.0482 | 0.0048 | 0.0007 | 7/9 | 3/9 |
| 0.1 | 合并二阶矩 | 0.0695 | 0.0694 | 0.0107 | 0.0006 | 7/9 | 4/9 |
| 0.1 | 逐轮复用 | 0.1000 | 0.0996 | 0.0160 | 0.0005 | 8/9 | 3/9 |
| 0.5 | 共享方向 | 0.2398 | 0.2412 | 0.0903 | 0.0010 | 9/9 | 6/9 |
| 0.5 | 合并二阶矩 | 0.3473 | 0.3472 | 0.1632 | 0.0015 | 9/9 | 6/9 |
| 0.5 | 逐轮复用 | 0.5000 | 0.4980 | 0.2372 | 0.0013 | 9/9 | 5/9 |
| 2.0 | 共享方向 | 0.9594 | 0.9648 | 0.5511 | 0.0008 | 9/9 | 3/9 |
| 2.0 | 合并二阶矩 | 1.3891 | 1.3889 | 0.7660 | 0.0005 | 9/9 | 4/9 |
| 2.0 | 逐轮复用 | 2.0000 | 1.9922 | 1.0030 | 0.0016 | 9/9 | 3/9 |

| CRG 上限 c | 新题优于共享 | 新题优于合并 | 新旧均优于共享 | 新旧均优于合并 |
| --- | ---: | ---: | ---: | ---: |
| 0.1 | 7/9 | 7/9 | 3/9 | 3/9 |
| 0.5 | 9/9 | 9/9 | 4/9 | 5/9 |
| 2.0 | 9/9 | 8/9 | 3/9 | 5/9 |

[逐项与预算比例](experiments/depth_reuse/report/forecast/locality/ouro-crg.csv) · [三档步长的预测与实测图](experiments/depth_reuse/report/crg/figures/locality.pdf)

| TRACE 上限 c | 方向与统计 | 标定预测 | 独立新题预测 | 实测新题下降 | 实测旧题下降 | 新题下降次数 | 旧题下降次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 共享方向 | 0.0551 | 0.0510 | 0.0169 | 0.0009 | 7/7 | 6/7 |
| 0.1 | 合并二阶矩 | 0.0873 | 0.0834 | 0.0272 | 0.0015 | 6/7 | 6/7 |
| 0.1 | 逐轮复用 | 0.1000 | 0.0959 | 0.0357 | 0.0017 | 6/7 | 5/7 |
| 0.5 | 共享方向 | 0.2754 | 0.2551 | 0.1502 | 0.0018 | 7/7 | 5/7 |
| 0.5 | 合并二阶矩 | 0.4363 | 0.4169 | 0.2419 | 0.0015 | 7/7 | 3/7 |
| 0.5 | 逐轮复用 | 0.5000 | 0.4794 | 0.2790 | 0.0019 | 7/7 | 4/7 |
| 2.0 | 共享方向 | 1.1015 | 1.0204 | 0.5784 | −0.0049 | 7/7 | 2/7 |
| 2.0 | 合并二阶矩 | 1.7450 | 1.6676 | 0.7337 | −0.0195 | 7/7 | 2/7 |
| 2.0 | 逐轮复用 | 2.0000 | 1.9178 | 0.7623 | −0.0245 | 7/7 | 2/7 |

| TRACE 上限 c | 新题优于共享 | 新题优于合并 | 新旧均优于共享 | 新旧均优于合并 |
| --- | ---: | ---: | ---: | ---: |
| 0.1 | 6/7 | 6/7 | 4/7 | 3/7 |
| 0.5 | 7/7 | 7/7 | 3/7 | 4/7 |
| 2.0 | 6/7 | 5/7 | 2/7 | 0/7 |

[逐项与预算比例](experiments/depth_reuse/report/forecast/locality/ouro-trace.csv) · [三档步长的预测与实测图](experiments/depth_reuse/report/trace/figures/locality.pdf)

#### 完整训练后的生成评测

以下只列出已经完成全部预定训练和生成的配置。原生 vLLM 四轮贪心生成，CRG 取严格 pass@1，TRACE 按任务评分，均为百分制。即时 A 为刚学完各任务的对角线均值，终点 P 为末行均值。旧项净降 F 排除最后一项。学习增量对第二项起的每项计算刚学完减去学习前的分差，再取均值。下降量、回升量对逐题即时与终点的差分别取正部和负部的绝对值，再按任务等权平均，两者之差为 A−P。混合训练只评终点。各列用未舍入数值计算。

CRG 使用原生补齐训练。TRACE 主表采用独立序列的变长注意力，保留训练顺序、监督 token 和优化器更新边界。TRACE 原生补齐复核单列。两种 TRACE 路径的微批、注意力内核及浮点归约有差异。Multi-depth Fisher、混合训练与历史 InfLoRA 的训练机器和本次实验不同，均在本机按相同推理协议计分。CRG 的历史 InfLoRA 8 与 InfLoRA 8 加历史响应正则为补充参照。[全部结果和来源](experiments/depth_reuse/report/README.md)

[两个基准的即时得分、保留贡献与终点得分对照图](experiments/depth_reuse/report/comparison.pdf) · [相对同机 InfLoRA 8 的分差](experiments/depth_reuse/report/comparison.csv)

##### CRG · 原生训练

[阶段 × 任务矩阵](experiments/depth_reuse/report/crg/matrices.md) · [逐任务得失](experiments/depth_reuse/report/crg/tasks.md) · [配对差值](experiments/depth_reuse/report/crg/paired.md) · [训练与评测开销](experiments/depth_reuse/report/crg/training.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 55.55 | 28.32 | 27.23 | 30.25 | 52.91 | 28.98 | 1.76 |
| InfLoRA 8 | 51.02 | 50.94 | 0.08 | 0.09 | 55.16 | 1.25 | 1.17 |
| InfLoRA 10 | 53.95 | 53.59 | 0.35 | 0.39 | 52.95 | 1.25 | 0.90 |
| 共享方向 | 55.27 | 40.66 | 14.61 | 16.23 | 60.33 | 16.95 | 2.34 |
| 合并二阶矩 | 53.12 | 43.63 | 9.49 | 10.55 | 57.73 | 11.72 | 2.23 |
| 逐轮复用 | 55.23 | 46.45 | 8.79 | 9.77 | 60.07 | 10.39 | 1.60 |
| Multi-depth Fisher 8 | 55.62 | 54.22 | 1.41 | 1.56 | 51.69 | 2.03 | 0.62 |
| Mixed LoRA | — | 55.47 | — | — | — | — | — |
| 历史 InfLoRA 8 | 55.20 | 54.92 | 0.27 | 0.30 | 56.99 | 1.09 | 0.82 |
| InfLoRA 8 + 历史响应正则 | 52.19 | 52.23 | -0.04 | -0.04 | 56.81 | 1.17 | 1.21 |

以混合训练终点 M 为参照，顺序 LoRA 的终点差 M−P 为 +27.15，其中 M−A 为 -0.08，A−P 为 +27.23。按任务分数的净降事后排序，binary_matrix 和 rotate_matrix 占各任务正净降之和的 61.3%。[各方法分解](experiments/depth_reuse/report/crg/mixed-gaps.md) · [分项图](experiments/depth_reuse/report/crg/figures/mixed-gaps.pdf)

逐题比较逐轮复用和同机 InfLoRA 8。以双方刚学完时得分的较小值为共同部分，将终点得分依次分为共同部分中仍达到的分数、各自即时领先部分中仍达到的分数、超过自身即时成绩的新增分数。连续评分取对应分数区间的长度。三项按任务等权的分差分别为 -6.88、+1.95、+0.43，用未舍入值合计为 -4.49。[逐题分解与区间](experiments/depth_reuse/report/crg/overlap.md) · [分项图](experiments/depth_reuse/report/crg/figures/overlap.pdf)

[两条 InfLoRA 8 训练记录的逐任务差值](experiments/depth_reuse/report/crg/reference.md)

逐轮复用完成十项训练后，按各任务即时至终点的得分下降量选取两项作事后分析。学习第 8 项 rotate_matrix 前后，binary_matrix 的整题正确数从 248 题降至 121 题。两次的 256 份输出均格式合法，均未触及生成长度上限。在 5,906 个矩阵元素中，错误数从 12 格增至 266 格。后者有 154 格将至少为 2 的距离写成 1，有 69 题只错一格。binary_alternation 从第 2 项结束时的 204 题正确降至终点的 140 题，有解且非负计数相差 1 的题数从 13 增至 75。[逐组错误计数](experiments/depth_reuse/report/crg/errors.md)

在第 8 项训练后的同一检查点上，仅切换该任务新增的秩 2 分支。从关闭到开启，rotate_matrix 的正确数从 117 增至 254。binary_matrix 从 246 降至 121。前七项一共 171 题由对变错，34 题由错变对，八项总正确数变化为 0 题。[全部九次切换](experiments/depth_reuse/report/crg/interventions.md)

三种方向的训练和静态 InfLoRA 的 forecast 在第 2 项具有相同的起点权重和方向标定样本。[五档临时扰动、十段训练 CE 与第 2 项生成成绩](experiments/depth_reuse/report/crg/first-switch.md)

[训练结束后的逐轮响应能量](experiments/depth_reuse/report/crg/response.md)

**CRG 补充训练**　在获得逐轮复用的两个开发集结果后，额外做一次 256k 训练。从第二项开始，在每次 AdamW 更新后为每个 Q/V 投影确定一个缩放系数。保持共享输出不变，取满足四轮约束的最大系数。每轮新增分支自身的响应能量与联合响应相对共享响应增加的能量均不超过该轮共享能量的 1/4。[逐步约束与对照数据](experiments/depth_reuse/report/crg/projected.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐步约束复用 | 51.41 | 49.45 | 1.95 | 2.17 | 55.47 | 3.48 | 1.52 |

**补空间对照**　获得原逐轮复用的开发结果后，固定共享八维与额外两维的结构，将两维的逐轮搜索范围改为历史保护方向和当前共享输入行的共同正交补。沿用原始优化器和末轮监督。[补空间维数、入口梯度占比与逐项得失](experiments/depth_reuse/report/crg/orthogonal.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 补空间逐轮增量 | 52.93 | 50.16 | 2.77 | 3.08 | 57.07 | 4.77 | 1.99 |

逐轮复用的事后测量固定实际输入方向和各投影提交时含岭项的四轮合计响应代价。计算新增输出的实际一阶量与同代价下最优一阶量之比，最优值不加各轮上限，各次切换等权。标定组均值 +0.0948，标定外的当前任务训练题均值 +0.0936。[各次切换的方向与数值](experiments/depth_reuse/report/crg/alignment.md)

逐步约束复用的事后测量固定实际输入方向和各投影提交时含岭项的四轮合计响应代价。计算新增输出的实际一阶量与同代价下最优一阶量之比，最优值不加各轮上限，各次切换等权。标定组均值 +0.0337，标定外的当前任务训练题均值 +0.0322。[各次切换的方向与数值](experiments/depth_reuse/report/crg/alignment.md)

在原逐轮复用轨迹上，事后选取旧任务单次降幅最大的第 8 阶段。固定共享更新与往期增量，在相同已见任务上评测本期额外分支的 16 种轮次开关组合。下表按全部 24 种加入顺序平均各轮的边际分差，单位为百分点。[逐轮开关与分摊方法](experiments/depth_reuse/report/crg/depth-effects.md)

| 任务 | 全开减全关 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| rotate_matrix | +53.52 | -0.23 | +1.92 | +16.11 | +35.71 |
| binary_matrix | -48.83 | +0.13 | -2.15 | -23.50 | -23.31 |
| 旧项均值 | -7.65 | +0.15 | -0.38 | -3.78 | -3.64 |

在 binary_matrix 上将前两轮的当期额外分支关闭，后两轮全关、只开第 3 轮、只开第 4 轮和两轮同开的分数依次为 96.09、89.84、90.62、50.78。两轮同开分数减去按单轮分差相加得到的分数为 -33.59 个百分点。对前两轮四种状态等权平均，该二阶差分为 -33.98 个百分点。该组合在看到 CRG 开关结果后选取。[全部六对轮次](experiments/depth_reuse/report/crg/depth-pairs.csv)

固定前两轮关闭，binary_matrix 中有 92/256 题在后两轮全关或仅开一轮时均正确，两轮同开时错误。rotate_matrix 中有 29/256 题仅在两轮同开时正确。[四种作答的配对计数](experiments/depth_reuse/report/crg/depth-patterns.csv)

**仅末轮额外分支**　看到 CRG 的 16 组开关结果后增加一条训练轨迹，固定只有第 4 轮允许使用当前及以往任务的额外两维。共享八维的四轮前向和反向保持不变。额外输入行按四轮均方归一，末轮非零行的范数为 2。[入口梯度、对照与阶段分数](experiments/depth_reuse/report/crg/last-call.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅末轮额外分支 | 51.64 | 49.92 | 1.72 | 1.91 | 56.42 | 3.44 | 1.72 |

该轨迹第 7、第 8 和第 10 项结束时，binary_matrix 分别答对 252、251 和 249 题。rotate_matrix 在第 8 和第 10 项结束时分别答对 255 和 253 题。每项共 256 题。

##### TRACE · 去补齐训练

[阶段 × 任务矩阵](experiments/depth_reuse/report/trace/matrices.md) · [逐任务得失](experiments/depth_reuse/report/trace/tasks.md) · [配对差值](experiments/depth_reuse/report/trace/paired.md) · [训练与评测开销](experiments/depth_reuse/report/trace/training.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 57.28 | 45.91 | 11.37 | 13.00 | 34.31 | 16.71 | 5.34 |
| InfLoRA 8 | 56.17 | 53.60 | 2.57 | 2.93 | 34.13 | 5.42 | 2.86 |
| InfLoRA 10 | 54.94 | 50.26 | 4.68 | 5.35 | 41.07 | 7.27 | 2.59 |
| 共享方向 | 56.87 | 46.89 | 9.98 | 11.40 | 32.67 | 14.81 | 4.84 |
| 合并二阶矩 | 55.40 | 51.16 | 4.24 | 4.84 | 32.68 | 9.28 | 5.04 |
| 逐轮复用 | 55.45 | 50.38 | 5.08 | 5.80 | 32.16 | 9.46 | 4.38 |
| Multi-depth Fisher 8 | 56.03 | 53.13 | 2.90 | 3.32 | 32.37 | 5.96 | 3.05 |
| Mixed LoRA | — | 55.64 | — | — | — | — | — |

以混合训练终点 M 为参照，顺序 LoRA 的终点差 M−P 为 +9.73，其中 M−A 为 -1.64，A−P 为 +11.37。按任务分数的净降事后排序，MeetingBank 和 FOMC 占各任务正净降之和的 69.9%。[各方法分解](experiments/depth_reuse/report/trace/mixed-gaps.md) · [分项图](experiments/depth_reuse/report/trace/figures/mixed-gaps.pdf)

逐题比较逐轮复用和同机 InfLoRA 8。以双方刚学完时得分的较小值为共同部分，将终点得分依次分为共同部分中仍达到的分数、各自即时领先部分中仍达到的分数、超过自身即时成绩的新增分数。连续评分取对应分数区间的长度。三项按任务等权的分差分别为 -2.66、-2.08、+1.53，用未舍入值合计为 -3.22。[逐题分解与区间](experiments/depth_reuse/report/trace/overlap.md) · [分项图](experiments/depth_reuse/report/trace/figures/overlap.pdf)

按去补齐组终点分差事后选取 MeetingBank。逐轮复用减同机 InfLoRA 8 的分差在第 3 项结束时为 -0.18，第 4 项 Py150 结束时为 -12.94，第 8 项结束时为 -11.36。终点两边均未因长度上限停止的 194 题对总分差的贡献为 -7.84，分母为所有 256 题。[各停止条件的贡献](experiments/depth_reuse/report/trace/lengths.md)

三种方向的训练和静态 InfLoRA 的 forecast 在第 2 项具有相同的起点权重和方向标定样本。[五档临时扰动、十段训练 CE 与第 2 项生成成绩](experiments/depth_reuse/report/trace/first-switch.md)

[训练结束后的逐轮响应能量](experiments/depth_reuse/report/trace/response.md)

**补空间对照**　获得原逐轮复用的开发结果后，固定共享八维与额外两维的结构，将两维的逐轮搜索范围改为历史保护方向和当前共享输入行的共同正交补。沿用原始优化器和末轮监督。[补空间维数、入口梯度占比与逐项得失](experiments/depth_reuse/report/trace/orthogonal.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 补空间逐轮增量 | 56.44 | 52.32 | 4.13 | 4.72 | 33.42 | 8.28 | 4.16 |

逐轮复用的事后测量固定实际输入方向和各投影提交时含岭项的四轮合计响应代价。计算新增输出的实际一阶量与同代价下最优一阶量之比，最优值不加各轮上限，各次切换等权。标定组均值 +0.0410，标定外的当前任务训练题均值 +0.0390。[各次切换的方向与数值](experiments/depth_reuse/report/trace/alignment.md)

在原逐轮复用轨迹上，事后选取旧任务单次降幅最大的第 4 阶段。固定共享更新与往期增量，在相同已见任务上评测本期额外分支的 16 种轮次开关组合。下表按全部 24 种加入顺序平均各轮的边际分差，单位为百分点。[逐轮开关与分摊方法](experiments/depth_reuse/report/trace/depth-effects.md)

| 任务 | 全开减全关 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Py150 | +5.54 | -0.89 | -0.16 | -0.52 | +7.10 |
| MeetingBank | -14.49 | -0.01 | -0.19 | -2.16 | -12.13 |
| 旧项均值 | -5.09 | -0.11 | +0.20 | -1.02 | -4.15 |

在 MeetingBank 上将前两轮的当期额外分支关闭，后两轮全关、只开第 3 轮、只开第 4 轮和两轮同开的分数依次为 49.80、45.36、34.73、34.68。两轮同开分数减去按单轮分差相加得到的分数为 +4.39 个百分点。对前两轮四种状态等权平均，该二阶差分为 +4.15 个百分点。该组合在看到 CRG 开关结果后选取。[全部六对轮次](experiments/depth_reuse/report/trace/depth-pairs.csv)

**仅末轮额外分支**　看到 CRG 的 16 组开关结果后增加一条训练轨迹，固定只有第 4 轮允许使用当前及以往任务的额外两维。共享八维的四轮前向和反向保持不变。额外输入行按四轮均方归一，末轮非零行的范数为 2。[入口梯度、对照与阶段分数](experiments/depth_reuse/report/trace/last-call.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 仅末轮额外分支 | 55.67 | 47.14 | 8.53 | 9.75 | 31.70 | 11.14 | 2.61 |

仅末轮补测第 7 阶段的开发结果可见后，对 MeetingBank 的生成长度作追加统计。该方案在阶段 3、7、8 的得分依次为 50.51、10.03、4.74，首个生成 token 即 EOS 的题数依次为 0、32、160，各阶段均为 256 题。[各方法的停止情况和分差](experiments/depth_reuse/report/trace/lengths.md)

在获得全部开发结果后，按原逐轮复用的同阶段开关方案，对补空间和仅末轮两个检查点序列各增加 13,464 题次的生成。只关闭当期新增的两维，保留共享列与所有先前提交。下表取第 8 项 20Minuten 学完时的检查点。列中的差为开启减关闭，旧项差对前七项取等权均值。[全部开关及逐阶段分解](experiments/depth_reuse/report/trace/switches.md)

| 方案 | MeetingBank 开启 | 关闭 | 开启首步 EOS | 关闭首步 EOS | 20Minuten 差 | 旧项差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐轮复用 | 29.05 | 27.81 | 0 | 0 | +0.89 | +0.71 |
| 补空间逐轮增量 | 25.69 | 34.05 | 0 | 0 | +0.11 | -0.22 |
| 仅末轮额外分支 | 4.74 | 9.81 | 160 | 50 | +1.48 | -3.37 |

在第 4 项 Py150 结束的检查点上，按表中方案顺序，开启当期两维对 Py150 的分差依次为 +5.54、+2.16、+11.75，对 MeetingBank 的分差依次为 -14.49、-11.52、-29.22。分差只对应同一检查点的生成。

补空间和仅末轮两项训练均在最后一项训练期间并行评测前七项。两个方案另在新 vLLM 进程中连续复评阶段 7、8。共 6,732 题次，逐题 token 序列、停止原因和分数均与分卡结果一致。[核验记录](experiments/depth_reuse/report/throughput.md#trace-分卡解码复核)

##### TRACE · 原生补齐复核

[阶段 × 任务矩阵](experiments/depth_reuse/report/trace-native/matrices.md) · [逐任务得失](experiments/depth_reuse/report/trace-native/tasks.md) · [配对差值](experiments/depth_reuse/report/trace-native/paired.md) · [训练与评测开销](experiments/depth_reuse/report/trace-native/training.md)

| 方法 | 即时 A | 终点 P | 净降 A−P | 旧项净降 F | 学习增量 | 下降量 | 回升量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐轮复用 | 55.05 | 49.93 | 5.12 | 5.85 | 40.63 | 9.07 | 3.95 |
| 历史 InfLoRA 8 | 53.03 | 51.36 | 1.66 | 1.90 | 38.32 | 4.71 | 3.04 |
| Multi-depth Fisher 8 | 53.88 | 53.57 | 0.31 | 0.35 | 30.07 | 4.88 | 4.58 |
| Mixed LoRA | — | 57.25 | — | — | — | — | — |

[训练结束后的逐轮响应能量](experiments/depth_reuse/report/trace-native/response.md)

#### 解码时改变已学分支

各次任务切换等权，单位为百分点。开启当期分支取原模型减去仅关掉当期额外分支的模型。按响应上限缩放取校正后减去原模型。新项为刚学完的任务，旧项对更早的任务等权，已见对当期及所有更早的任务等权。同一阶段的两次解码共用训练检查点。两项干预均不参与后续训练。

| 基准 | 干预 | 新项差 | 旧项差 | 已见差 |
| --- | ---: | ---: | ---: | ---: |
| [CRG](experiments/depth_reuse/report/crg/interventions.md) | 开启当期分支 | +27.04 | -1.97 | +4.14 |
| [CRG](experiments/depth_reuse/report/crg/interventions.md) | 按响应上限缩放 | -2.91 | -5.01 | -5.20 |
| [TRACE](experiments/depth_reuse/report/trace/interventions.md) | 开启当期分支 | +13.15 | -1.36 | +2.49 |
| [TRACE](experiments/depth_reuse/report/trace/interventions.md) | 按响应上限缩放 | +0.38 | +0.26 | +0.38 |

### 4.22 同一 FFN 通道的跨轮读出

[方法与推导](docs/studies/ffn-trajectory/method.md) · [实验协议](experiments/ffn_trajectory/README.md) · [逐任务试步与图表](experiments/ffn_trajectory/report/probe.md)

本节使用 §4.21 的 Ouro-1.4B、四轮循环、种子 101 和 256k 训练顺序。CRG 有 9 次切换，TRACE 有 7 次切换。第 $k$ 次任务训练的入口取原 Multi-depth Fisher 秩 8 在第 $k-1$ 项结束时的模型。冻结入口参数。在每个物理层的 SwiGLU 输出中选择 4 个通道。对相同序列位置，记第 $j$ 个通道四次激活组成的向量为 $z_j\in\mathbb R^4$，在末轮的 down 投影后、归一化前写入

$$
\Delta y=b\sum_{j\in S} v_j a_j^\top z_j,\qquad v_j\in\mathbb R^{2048}.
$$

$b$ 为历史末轮 down 输出的均方根。通道选择使用每项旧任务在各自出口的训练样本二阶矩，以及当前任务两组各 64 道训练题上的末轮梯度。Final 仅读第四轮。Mean 等权读四轮。Trajectory 对每个通道求四维广义特征向量后选取通道。Matched 固定 Trajectory 选中的通道，使用第四轮重算方向和代价。Shuffled 对前三轮从同序列更早位置有放回地抽样，首位不变，第四轮读取当前位置。

#### 固定真实前缀的局部试步

每次切换按历史二阶矩约束每层的名义写入量，在独立于标定提示的训练题上重算末轮输出。每项旧任务 16 题，当前任务 64 题，NumGLUE-cm 作当前任务时为 26 题。新 CE 降为入口交叉熵减去试步后的交叉熵。旧 KL 以入口分布为第一参数，二者单位均为 nat/监督 token。旧 RMS 为有效输入位置上实际写入相对于历史层尺度的均方根。先按旧任务等权，再按切换等权。下表列出主预算 0.01 和原始网格的最小正预算 0.001。

| 基准 | 预算 | 读出 | 新 CE 降 | 旧 KL | 旧 RMS |
| --- | ---: | --- | ---: | ---: | ---: |
| CRG | 0.01 | Final | -1.14156 | 0.27263 | 0.01047 |
| CRG | 0.01 | Mean | -1.43349 | 1.25492 | 0.01055 |
| CRG | 0.01 | Trajectory | -1.55444 | 1.25393 | 0.01268 |
| CRG | 0.01 | Matched | -1.08327 | 0.25820 | 0.01030 |
| CRG | 0.01 | Shuffled | -1.27601 | 0.93933 | 0.01071 |
| CRG | 0.001 | Final | 0.67654 | 0.00644 | 0.00098 |
| CRG | 0.001 | Mean | 0.66759 | 0.03332 | 0.00104 |
| CRG | 0.001 | Trajectory | 0.55328 | 0.06699 | 0.00100 |
| CRG | 0.001 | Matched | 0.68482 | 0.00642 | 0.00096 |
| CRG | 0.001 | Shuffled | 0.64190 | 0.03235 | 0.00100 |
| TRACE | 0.01 | Final | 0.97567 | 0.32582 | 0.01113 |
| TRACE | 0.01 | Mean | -0.17870 | 2.09903 | 0.01031 |
| TRACE | 0.01 | Trajectory | -0.32219 | 2.19324 | 0.01316 |
| TRACE | 0.01 | Matched | 1.00417 | 0.29733 | 0.01095 |
| TRACE | 0.01 | Shuffled | -0.34570 | 1.67732 | 0.01096 |
| TRACE | 0.001 | Final | 1.12433 | 0.00789 | 0.00098 |
| TRACE | 0.001 | Mean | 1.21246 | 0.10206 | 0.00104 |
| TRACE | 0.001 | Trajectory | 1.21363 | 0.16179 | 0.00106 |
| TRACE | 0.001 | Matched | 1.04946 | 0.00833 | 0.00096 |
| TRACE | 0.001 | Shuffled | 1.19419 | 0.06782 | 0.00104 |

在预算 0.001 上，Trajectory 的旧 KL 在 16 次切换中均高于 Final 和 Matched。按[切换与旧任务的组合](experiments/ffn_trajectory/report/old-cells.md)拆开后，这一关系在 CRG 的 45 格和 TRACE 的 28 格均成立。同一旧任务的 16 条探针在后续切换中重复使用。Trajectory 的新 CE 降幅大于 Final 的次数分别是 CRG 3/9、TRACE 6/7。

#### 固定通道的读写交换与首位干预

在原始探针之后，补测 0.00003、0.0001、0.0003、0.0006 和 −0.0003。另取原始预算 0.001 和新增预算 0.0003，固定 Trajectory 的通道，在 Matched 和 Trajectory 之间交换按历史代价归一化的读出及写入。两个预算下，分别固定两套写入，将读出从第四轮改为四轮后，16 次切换的旧任务平均 KL 均增大。预算 0.001 下固定 Matched 写入时，CRG 的旧 KL 从 0.006419 变为 0.044563，TRACE 从 0.008334 变为 0.093414。

在相同的局部更新下，分别保留全部位置、仅首位、除首位之外的第四轮 FFN 写入。首位为每条序列的起始符 BOS。所有条件保留 BOS 输入和原模型计算，未对剩余位置放大写入。下表给出 Trajectory 在固定真值前缀上的结果，单位为 nat/监督 token。

| 基准 | 预算 | 旧 KL 全部 | 旧 KL 仅首位 | 旧 KL 除首位 | 新 CE 降全部 | 新 CE 降除首位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CRG | 0.001 | 0.066987 | 0.062904 | 0.000531 | 0.553276 | 0.632930 |
| CRG | 0.0003 | 0.010443 | 0.010390 | 0.000485 | 0.630885 | 0.381733 |
| TRACE | 0.001 | 0.161787 | 0.158584 | 0.000574 | 1.213625 | 1.079020 |
| TRACE | 0.0003 | 0.019451 | 0.019159 | 0.000789 | 1.016949 | 0.616821 |

两个预算下，关闭首位写入后，73 个旧任务单元的 KL 均降低。在 0.0003 下，16 次切换的新 CE 降幅也均减小。位置干预只用于局部试步。下文的完整分支训练在所有位置写入。[追加步长](experiments/ffn_trajectory/report/local.md) · [读写交换和位置干预](experiments/ffn_trajectory/report/diagnosis.md) · [首位输入核验](docs/studies/ffn-trajectory/diagnostics.md)

#### 从同一入口独立训练的生成结果

每个物理层固定通道和读出系数，只从零开始训练 4 个 2,048 维输出向量。每个 FFN 分支有 196,608 个可训练参数。Final 和 Trajectory 使用相同的训练批次、AdamW 和第四轮 CE，按原 256k 日程运行到当期末步，学习率为 0.001。每次更新后将超出层内名义预算 0.10 的输出向量等比缩小。首任务没有历史。每种读法在 CRG 的 9 次切换和 TRACE 的 7 次切换合计 28,272 步、450,072 题次、20,403,177 个监督 token。各次切换的分支不传递至下一项。[训练曲线与各任务步数](experiments/ffn_trajectory/report/training.md)

两个训练分支各自选通道、计算读出系数及代价。按切换与物理层配对，入选通道在 CRG 重合 482/864，在 TRACE 重合 353/672。Matched 仅用于局部试步。使用四轮 vLLM 贪心生成。零增量入口在 89 个任务单元共 21,895 题次上的生成 token、文本及停止原因摘要均与原入口相同。每种 FFN 读出在相同题目上再次生成。Multi-depth Fisher 一行使用原实验当期出口，更新位置为秩 8 的 Q/V 适配器，与 FFN 分支的参数量不同。

新任务得分为刚学完该项时的开发集成绩。新任务增益 $n_k$ 和旧任务变化 $o_k$ 分别为相对该次入口的新任务分差、前 $k-1$ 项分差的均值。已见变化为 $[n_k+(k-1)o_k]/k$。旧题失分、回升分别取逐题分差的负部绝对值和正部，先在任务内平均，再在旧任务间平均。表内各列按切换等权。CRG 为百分制 pass@1，TRACE 沿用各项百分制指标。

| 基准 | 读出或参照 | 新任务得分 | 新任务增益 | 旧任务变化 | 已见变化 | 旧题失分 | 旧题回升 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CRG | Final | 52.387 | +43.229 | −9.035 | +2.113 | 11.468 | 2.433 |
| CRG | Trajectory | 49.609 | +40.451 | −10.884 | +0.077 | 13.201 | 2.317 |
| CRG | Multi-depth Fisher | 60.851 | +51.693 | −0.351 | +11.454 | 1.045 | 0.694 |
| TRACE | Final | 51.643 | +26.897 | −6.607 | +3.934 | 10.442 | 3.835 |
| TRACE | Trajectory | 53.109 | +28.363 | −6.943 | +3.419 | 12.626 | 5.683 |
| TRACE | Multi-depth Fisher | 57.119 | +32.373 | −0.571 | +9.399 | 3.585 | 3.014 |

下表为 Trajectory 减 Final。区间固定训练及任务集合，按任务内提示簇配对重采样 10,000 次，同一提示簇在各次切换中使用同一权重，取 2.5% 与 97.5% 分位数。最后一列是新任务增益更大且旧任务变化不低于 Final 的切换数。

| 基准 | 新任务增益差 [95% 区间] | 旧任务变化差 [95% 区间] | 已见变化差 [95% 区间] | 同时满足 |
| --- | ---: | ---: | ---: | ---: |
| CRG | −2.778 [−4.297, −1.215] | −1.848 [−2.686, −1.016] | −2.036 [−2.796, −1.276] | 0/9 |
| TRACE | +1.466 [−0.671, +3.709] | −0.336 [−1.475, +0.863] | −0.515 [−1.429, +0.435] | 1/7 |

TRACE 的 NumGLUE-cm 共 41 题，Final、Trajectory 和 Multi-depth Fisher 各答对 13、18 和 20 题。剔除引入该任务的切换与后续评测中的该列，保持模型权重不变，三项差值依次为 −0.322、+0.715 和 +0.005 分。两基准合计 73 个旧任务单元，Trajectory 比 Final 得分高、相同、低的分别有 16、13、44 个。与 Multi-depth Fisher 比较，Trajectory 在 16 次切换中有 14 次新任务得分更低、2 次持平，16 次旧任务变化均更低。

[两基准结果](experiments/ffn_trajectory/report/README.md) · [CRG 矩阵](experiments/ffn_trajectory/report/crg.md) · [TRACE 矩阵](experiments/ffn_trajectory/report/trace.md) · [逐旧任务变化](experiments/ffn_trajectory/report/old-answers.md)

## 5. 实验范围与重复计量

第 4.1 至 4.12 节的持续学习主实验及第 4.14、4.15 节使用训练种子 11。第 4.13、4.16、4.17、4.18、4.19、4.20、4.21、4.22 节使用种子 101，开发集与种子 11 的测试集分列。工作记忆的三种配置和 §4.15 的五种新配置各使用一档固定训练预算，未纳入第 4.13 节按训练量分档的实验。每套任务流只使用一个顺序。§4.15 中各联合组相对原方法同时改变了参数量、输入和历史约束。仅保护 SD-LoRA 组保留原适配器结构。输入侧 Fisher 将权重敏感度压缩为逐投影的低秩近似。表 2 在每个底座上列出三组启用 Fisher 的秩 8 配置。§4.10 新增三组，另复用表 2 的无 Fisher、Final Fisher 和 Multi-depth Fisher。各组在同一底座和基准内对齐标定样本、观测次数和摘要秩，前后向的总循环次数随读出集合与梯度路径而变。无 Fisher 配置跳过标定。项目早期对 TRACE 的结构与超参探索接触过官方测试集。不同底座上的结果各自对应其原生轮数、tokenizer 和评测精度。

在 Ouro 的每个基准内，表 2 中四组秩 8 配置的首阶段 LoRA 因子逐张量一致。在同一 CPU 环境下按评测代码重建的 48 个 Q/V 投影也具有相同摘要。以下列出首阶段检查点在全部任务上的平均分，以及独立 vLLM 贪心评测中与 Fisher(2,3,4) 的输出文本不同的样本数。 [逐任务计数和权重摘要](experiments/trace-native-ce-seed11/report/first-stage.json) · [核验程序](experiments/trace-native-ce-seed11/first_stage.py)

| 配置 | TRACE 首阶段 OP | 文本不同数 / 7,794 | CRG 首阶段 pass@1 | 文本不同数 / 4,000 |
| --- | ---: | ---: | ---: | ---: |
| Multi-depth Fisher（2,3,4） | 16.728 | 0 | 7.825 | 0 |
| 无 Fisher | 16.728 | 0 | 7.825 | 0 |
| Final Fisher（4） | 16.680 | 1,156 | 7.750 | 408 |
| Fisher(2,4) | 16.648 | 1,151 | 7.875 | 415 |

表 2 中 Inkling 的四组秩 8 配置在同一基准上的首阶段因子和 CPU 重建的 24 个投影摘要一致。Multi-depth Fisher 在 TRACE 和 CRG 上的首阶段宏平均分分别为 18.656 和 9.775，三组对照分别为 18.687 和 9.775。TRACE 各对照相对 Multi-depth Fisher 有 735 条文本和 50 条终止原因不同。文本差异分布于 MeetingBank（443 条）、Py150（178 条）和 20Minuten（114 条）。首阶段进入五项汇总指标的两格为 C-STANCE 的即时分数和 FOMC 的学习前分数，两者均一致。用 Multi-depth Fisher 的首阶段检查点再生成一次，7,794 条输出均与三组对照一致，代入原矩阵复算五项汇总指标均不变。CRG 4,000 条首阶段输出均一致。 [独立复测](experiments/inkling-fisher-ablation-seed11/report/retest/trace-first-stage.json) · [首阶段因子和投影摘要](experiments/inkling-fisher-ablation-seed11/preflight/main-anchors.json) · [逐组核验](experiments/inkling-fisher-ablation-seed11/report/overview.md#首阶段生成复核)

对表 2 在每个基准的四个 Inkling 末阶段检查点，另用两个独立 vLLM 进程按相反的配置顺序各复测一次。评测任务与样本顺序不变。共 94,352 条额外预测，逐题文本、终止原因和分数均与正式评测一致。两次复测使用相同的训练检查点。 [复测设置和逐组结果](experiments/inkling-fisher-ablation-seed11/report/overview.md#末阶段固定权重复测)

§4.10 的六组配置在每个底座和基准上的首阶段 LoRA 因子均相同。下表比较三组新增配置与 Multi-depth Fisher 的首阶段输出。每格为**文本不同题数 / 终止原因不同题数**。TRACE 每组 7,794 题，CRG 每组 4,000 题。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| Final Local | 0 / 0 | 408 / 4 | 735 / 50 | 0 / 0 |
| Multi-depth Local | 1,032 / 112 | 404 / 3 | 735 / 50 | 0 / 0 |
| Prediction-only | 0 / 0 | 404 / 3 | 735 / 50 | 0 / 0 |

在矩阵副本中，仅将首阶段替换为同设置下 Multi-depth Fisher 的首阶段评测行，12 条新增轨迹的最终分数均不变。即时分数和 BWT 发生变化的有两条。Ouro TRACE 的 Multi-depth Local 分别变化 −0.050 和 +0.057 个百分点，Ouro CRG 的 Final Local 分别变化 +0.025 和 −0.028 个百分点。 [首阶段替换的计算](experiments/fisher-paths-seed11/README.md#首末阶段生成差异对指标的影响) · [Ouro TRACE](experiments/fisher-paths-seed11/report/ouro-trace/overview.md#首阶段生成核验) · [Ouro CRG](experiments/fisher-paths-seed11/report/ouro-crg/overview.md#首阶段生成核验)

对 §4.10 中 24 个末阶段检查点，另起 8 个 vLLM 进程。每个底座与基准各启动两个进程，分别按正序与逆序加载六个配置，合计额外生成 283,056 条。复测在每个检查点加载后和生成结束后核对 Q/V 权重。Inkling 的 141,528 条复测结果与主评的文本、终止原因和得分均一致。Ouro 的单配置复测与主评之间，TRACE、CRG 的最终分数最大绝对差分别为 0.390、0.300 个百分点。以下差值均为同次评测中左侧配置减右侧配置。主表保留首次全量评测结果。 [全部分数、BWT 和逐题变化](experiments/fisher-paths-seed11/report/terminal.md)

复测改变的是配置的加载顺序，训练任务与测试样本的顺序不变。加载顺序、运行进程和物理卡同时改变。下表为 Ouro 最终分差，单位为百分点。

| Ouro 上的对照 | 基准 | 主评 | 正序复测 | 逆序复测 |
| --- | --- | ---: | ---: | ---: |
| Final Fisher − Final Local | TRACE | −0.304 | −0.502 | −0.653 |
| Final Fisher − Final Local | CRG | +1.975 | +2.050 | +1.850 |
| Multi-depth Fisher − Multi-depth Local | TRACE | −0.030 | +0.000082 | −0.239 |
| Multi-depth Fisher − Multi-depth Local | CRG | +0.425 | +0.125 | +0.100 |
| Multi-depth Fisher − Prediction-only | TRACE | −0.857 | −1.099 | −1.463 |
| Multi-depth Fisher − Prediction-only | CRG | +1.225 | +1.500 | +1.075 |

离线混合训练的主结果采用主评测流程在固定末步的首次全量生成。另起一个 vLLM 进程直接加载末步检查点，保持权重不变，按原顺序用相同的贪心解码配置连续生成两次。两次复测共用该进程。Inkling 的主评与复测在不同 GPU 上并行启动。表中两列文本不同数的分母为单次评测的样本数。复测沿用同一训练种子和检查点，不参与主表计分。 [逐任务核验记录](experiments/mixed-lora-seed11/report/repeats/)

| 底座与基准 | 主评 | 复测 1 | 复测 2 | 主评与复测 1 文本不同数 | 两次复测文本不同数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 57.12 | 56.89 | 56.89 | 549 / 7,794 | 0 / 7,794 |
| Ouro CRG | 46.725 | 46.750 | 46.750 | 400 / 4,000 | 0 / 4,000 |
| Inkling TRACE | 64.07 | 64.07 | 64.07 | 0 / 7,794 | 0 / 7,794 |
| Inkling CRG | 47.000 | 47.000 | 47.000 | 0 / 4,000 | 0 / 4,000 |

所有复测进程中实测的 Q/V 投影都与从冻结权重及 LoRA 因子独立计算的权重逐位一致。Ouro 的两个基准还分别用另一个新进程生成末步结果，再评测倒数第二个检查点并切回末步。该进程的末步分数为 TRACE 56.78、CRG 46.825，切换前后的末步输出逐条相同。与表中复测 1 相比，TRACE 有 573 条、CRG 有 400 条文本不同。 [复测设置与检查点切换](experiments/mixed-lora-seed11/README.md#最后一步的重复生成)

旧版 TRACE 辅助监督实验、早期硬谱分段、路由探索和多深度对照保存在独立实验归档。 [补充实验与历史记录](docs/archive.md)

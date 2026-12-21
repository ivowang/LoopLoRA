# LoopLoRA 用多深度 Fisher 约束循环语言模型的持续更新

## 摘要

LoopLoRA 在冻结循环语言模型的 Q/V 投影上为每个任务增加一组 LoRA 因子。每轮复用同一组投影权重。任务交叉熵只在原生最后一轮计算。每个任务训练结束后，从多个循环深度的预测分布抽样，估计共享投影的输入侧 Fisher 摘要。后续任务的损失包含相对各历史检查点的累计权重位移正则。推理时将各任务增量合并到共享投影。

实验使用 Ouro-1.4B 和 Inkling 2 Mini Base，在 TRACE 官方顺序 1 与 CRG Algorithmic 发布顺序上分别训练和评测。种子为 11。主实验包括秩 8 和秩 32 的 LoopLoRA 以及六个顺序训练基线。另设普通 LoRA 的离线混合训练对照。Ouro 另有三组秩 8 消融。

## 实验结果汇总

### 表 1 两个底座上的最终表现

TRACE 报告 8 项任务的平均分 OP，CRG 报告 10 项任务的平均 pass@1，均以百分制表示。每个数都来自固定训练预算最后一步的全量评测。离线混合训练从一开始就可以使用全部任务的训练样本。 [混合训练矩阵](docs/README.md#离线混合训练) · [逐阶段矩阵与实验日志](docs/README.md#主结果与阶段矩阵) · [五项指标与训练资源](experiments/trace-native-ce-seed11/report/comparison.md)

<!-- results overview -->

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 42.09 | 26.775 | 22.89 | 30.625 |
| O-LoRA | 52.23 | 24.300 | 60.42 | 35.850 |
| SD-LoRA | 20.82 | 23.550 | 20.67 | 27.250 |
| InfLoRA | 56.03 | 43.600 | 64.24 | 47.925 |
| HiDe-Prompt | 49.99 | 25.950 | 52.63 | 33.800 |
| CODA-Prompt | 29.73 | 10.175 | 29.19 | 9.075 |
| Ours，秩 8 | 56.73 | 48.300 | 65.58 | 47.850 |
| Ours，秩 32 | 57.91 | 50.000 | 66.50 | 48.575 |
| LoRA + mixed training（离线） | 57.12 | 46.725 | 64.07 | 47.000 |

### 表 2 Ouro 秩 8 的 Fisher 标定读出

四组配置使用相同的逐任务秩 8 LoRA、训练样本和末轮监督。含 Fisher 的配置每个标定批次使用六次探针观测。BWT 为旧任务最终分数减即时分数的平均值，单位为百分点。 [消融设置与逐阶段结果](#45-ouro-上秩-8-的机制消融)

<!-- results ouro-ablations -->

| 秩 8 的标定读出 | TRACE 最终 OP | TRACE BWT | CRG 最终 pass@1 | CRG BWT |
| --- | ---: | ---: | ---: | ---: |
| Ours，Fisher(2,3,4) | 56.73 | +0.29 | 48.300 | +0.056 |
| 无 Fisher | 28.47 | -34.22 | 29.175 | -19.306 |
| Fisher(4) | 56.85 | -1.16 | 44.725 | -1.278 |
| Fisher(2,4) | 58.28 | +0.20 | 48.950 | +0.111 |

## 1. 任务定义

令 $D$ 为底座的原生循环轮数，$K$ 为任务数。模型依次学习 $K$ 项任务。第 $k$ 个阶段使用当前任务的训练数据、前 $k-1$ 项任务的低秩增量和 Fisher 摘要。循环核在 $D$ 轮计算中复用相同的参数。 [Ouro](https://arxiv.org/abs/2510.25741)

每个阶段训练结束后，在全部任务的固定测试集上用第 $D$ 轮读出进行贪心解码。LoopLoRA 评测时使用全部已训练分支的增量之和，输入中不提供任务编号。

即使所有任务的数据在训练前都已可用，仍然可以选择把各项样本放在同一批中，或先集中学习一项、保留其更新后再转向下一项。这两种选择在相同样本预算下分别能学到什么？我们在第 4.9 节用 Ouro 的逐任务学习曲线考察这一问题。

## 2. 方法与基准来源

LoRA 冻结底座并以低秩因子学习矩阵增量。O-LoRA 正则化新旧任务输入因子间的重叠。InfLoRA 用 DualGPM 保存历史输入空间，并从其正交补选择当前任务的输入方向。SD-LoRA 冻结历史低秩方向并继续学习共享幅度。 [LoRA](https://arxiv.org/abs/2106.09685) · [O-LoRA](https://arxiv.org/abs/2310.14152) · [InfLoRA](https://arxiv.org/abs/2404.00228) · [SD-LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/92f43b1d33fae4aa1958f75317f0cec1-Paper-Conference.pdf)

EWC 用 Fisher 信息度量对历史任务敏感的参数变化。LoopLoRA 使用多个读出的输入侧 Fisher 摘要。HiDe-Prompt 和 CODA-Prompt 则通过可扩展的输入提示适配任务。实验使用 TRACE 的生成式持续学习任务流与 CRG Algorithmic 的逐题可验证算法任务。 [EWC](https://doi.org/10.1073/pnas.1611835114) · [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [TRACE](https://arxiv.org/abs/2310.06762) · [CRG Algorithmic](https://arxiv.org/html/2608.18574v3#A1)

## 3. 方法

### 3.1 逐任务共享 LoRA

在阶段 $k$，循环核每轮对投影 $\ell$ 使用同一个有效权重

$$
W_{k,\ell}=W_{0,\ell}+\sum_{j=1}^{k} B_{j,\ell}A_{j,\ell}.
$$

$W_{0,\ell}$ 是冻结投影。每项任务使用一组秩 $r$ 的普通因子，取 $\alpha=r$。$A_{k,\ell}$ 用 Kaiming-uniform 初始化，$B_{k,\ell}$ 置零。每个阶段只更新当前分支，旧分支冻结。各轮对相同因子求导，输入状态和影响输出的路径随循环深度变化。

### 3.2 共享权重的多读出 Fisher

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
R_o=H_o^\top\sum_{z=1}^{N_o}G^{(d_o)}(z),\qquad
C_{i,\ell}C_{i,\ell}^\top\ \approx\
\frac{\sum_o R_o^\top R_o}{p\sum_o N_o}.
$$

式中 $G^{(d_o)}(z)$ 是位置 $z$ 的共享权重梯度。实现按批次拼接 $R_o$ 的行，累积到至少 $2q$ 行时压缩为前 $q$ 个主方向，保留对应的奇异值尺度。最后一次压缩与归一化得到至多 $q$ 列的摘要 $C_{i,\ell}$。 [推导](docs/studies/shared-fisher-lora/method.md) · [探针与标定](looplora/shared_fisher.py) · [行压缩](looplora/fisher.py)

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

每个基准固定样本划分和种子 11。持续学习实验使用固定的任务顺序。设底座的原生轮数为 $D$。所有方法均在原生最后一轮计算任务监督交叉熵，并在同一底座上对齐训练样本、主监督训练步数、目标 token 数、测试样本及逐任务生成上限。方法各自的标定与回放计算另计。有效训练批量为 16，文本上限为 2,048 个 token。评测始终在该底座的第 $D$ 轮做贪心生成，逐阶段覆盖该任务流的全部固定测试样本。

| Benchmark | 任务流 | 每阶段监督训练 | 损失读出 | 每阶段测试 |
| --- | --- | --- | --- | --- |
| TRACE | 官方顺序 1，8 项任务 | 至多 1,000 条，5 个 epoch | $\mathrm{CE}_D$ | 全部 7,794 条 |
| CRG Algorithmic | 发布顺序，10 项任务 | 1,600 条，3 个 epoch | $\mathrm{CE}_D$ | 每任务 400 条，共 4,000 条 |

低秩方法只在冻结底座的循环核 Q/V 投影上加适配器。Ours 并列名义秩 8 与 32，后者每任务使用前者四倍的 LoRA 参数。两档均使用学习率 $3\times10^{-4}$、历史强度 $\lambda=0.1$、摘要秩上限 $q=24$ 和探针宽度 $p=8$。Fisher 每任务标定至多 128 条样本，每批做六次探针观测。中间读出用于 Fisher 标定，任务监督统一在最终读出。TRACE 的标定样本从训练源单独留出，CRG 的标定样本来自当前任务训练集。CRG 沿用原研究的算法任务顺序，使用固定的 Reasoning Gym 生成实例做监督微调与贪心评测。 [TRACE 数据](docs/studies/spectral-looplora/protocol.md) · [CRG 划分与校验器](experiments/crg-algorithmic-seed11/README.md)

| 底座 | 原生轮数 $D$ | 循环核 Q/V 投影数 | Ours 的等权 Fisher 读出 | 评测后端 |
| --- | ---: | ---: | --- | --- |
| Ouro-1.4B | 4 | 48 | 第 2、3、4 轮 | vLLM 0.18.0 |
| Inkling 2 Mini Base | 3 | 24 | 第 2、3 轮 | vLLM 0.35.0 |

### 4.2 对比基线

顺序 LoRA 在每个 Q/V 投影上维护一组秩 8 的因子，第一次以 Kaiming-uniform 初始化输入因子，输出因子置零。取 $\alpha=r$，每轮使用同一个 $BA$ 增量。各阶段从上一阶段的适配器权重开始，在当前任务上继续更新同一组因子。 [LoRA](https://arxiv.org/abs/2106.09685) · [顺序训练设置](docs/studies/spectral-looplora/baselines.md#顺序-lora)

**LoRA + mixed training** 使用与顺序 LoRA 相同的秩 8 因子、初始化和学习率。在各基准内将全部任务的训练样本分层混合，每轮无放回采样。TRACE 每轮 7,047 条，5 轮共 35,235 次样本使用、2,220 个优化步。每轮 444 个有效批中，290 批覆盖七项任务，154 批覆盖全部八项任务。CRG 每轮 16,000 条，3 轮共 48,000 次样本使用、3,000 个优化步，每批均覆盖十项任务。两套底座共享样本分组。先混合任务构造有效批，再按长度拆成微批累积梯度。单个微批可只含一项任务。每步按有效批内全部答案 token 数归一化交叉熵。联合训练始终保留 AdamW 状态，顺序 LoRA 在切换任务时重建优化器。 [分批与预算](experiments/mixed-lora-seed11/README.md)

O-LoRA 保存每个任务的输入、输出因子，训练当前任务时冻结已归档分支。每个投影在所有轮次使用各分支之和 $\sum_{i\le k}(32/8)B_{i,\ell}A_{i,\ell}$。采用发布实现的输入 dropout 0.1，并对新旧输入因子的交叉积加入逐元素 L1 损失，系数为 0.5。历史损失按旧任务与投影求和。发布版使用 L1，论文 Eq. 8 写为平方形式。 [O-LoRA 论文](https://arxiv.org/abs/2310.14152) · [发布版损失](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/uie_trainer_lora.py#L90-L109)

SD-LoRA 采用论文式（4）的自回归移植。对每个任务 $i$ 和投影 $\ell$ 学习单位 Frobenius 范数的方向 $\widehat Z_{i,\ell}=B_{i,\ell}A_{i,\ell}/\|B_{i,\ell}A_{i,\ell}\|_F$。配置为每任务每投影秩 8。在阶段 $k$，每个投影的增量为 $\sum_{i=1}^{k}\alpha_i \widehat Z_{i,\ell}$，在所有轮次复用。每任务用一个跨全部 Q/V 投影共享的实数幅度 $\alpha_i$。当前方向以非零因子初始化，新增幅度初始化为零，阶段起点保持既有函数。训练更新当前方向和全部已见任务的幅度，历史方向固定。方向和幅度的学习率分别为 $10^{-3}$ 和 $8\times10^{-3}$。监督目标使用共同的冻结词表头。静态增量在推理前合并至底座投影。作者发布的视觉版采用不同的方向归一化、初始化与训练设置。 [SD-LoRA 原文](https://arxiv.org/html/2501.13198v3#S3.SS2) · [移植与核验](docs/studies/spectral-looplora/sd-lora-audit.md)

InfLoRA 在阶段开始时采集当前任务标定样本在各原生轮次的非 padding 投影输入。对输入 Gram 矩阵 $C$ 计算 $PCP$，其中 $P$ 投影到 DualGPM 未保护的空间。取主特征方向构成冻结的输入因子，只优化零初始化的输出因子。阶段结束后合并增量，再以当前阶段模型重估标定激活及历史空间。采用论文的激活迹能量定义，阈值为 $0.95+0.05(i-1)/K$。 [InfLoRA 论文](https://arxiv.org/html/2404.00228v3#S3.SS2.SSS2) · [移植细节](docs/studies/spectral-looplora/baselines.md)

四个顺序训练的低秩基线和离线混合 LoRA 的名义秩均为 8。顺序 LoRA、混合 LoRA 和 O-LoRA 使用 $3\times10^{-4}$ 的学习率，InfLoRA 使用 $5\times10^{-4}$。InfLoRA 只训练 $B$，在 Ouro 上每阶段训练参数数目是秩 8 Ours 的一半。 [各方法参数量](experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters) · [末轮监督实验配置](experiments/trace-native-ce-seed11/README.md)

两个提示基线各使用 32 个连续输入位置，保留原始文本和解码预算。路由查询取冻结底座原生最终读出在最后一个有效指令位置的状态。评测路由只依赖待解指令。两个移植版本均采用自回归输入和词表预测。 [提示方法移植说明](experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro)

CODA-Prompt 对各已引入分量计算 $w_i=\cos(q\odot A_i,K_i)$ 并组合 $\sum_iw_iP_i$。TRACE 和 CRG 每项任务分别新增 12 和 10 个分量。新分量相对历史空间正交初始化，正交惩罚系数为 0.1。历史分量冻结，仍参与组合。每个阶段以 $2\times10^{-3}$ 的学习率起步，逐步按余弦退火。 [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [监督训练](looplora/prompt_train.py)

HiDe-Prompt 首阶段直接训练新提示。后续阶段用上一个提示初始化新提示，按固定权重 0.9 和 0.1 组合可训练的新提示和冻结的历史提示均值。主监督训练采用因果交叉熵和源位置对比正则。提示学习率在 TRACE 和 CRG 上分别为 $2\times10^{-3}$ 和 $10^{-2}$，秩 8 词表残差的学习率为 $3\times10^{-4}$。

从第二个阶段起，HiDe-Prompt 在主监督训练结束后从冻结查询的高斯分布回放特征，拟合任务路由器（TII）。每个阶段还按目标 token 回放带提示的隐状态，校准共享词表残差（TAP）。两项学习率分别为 $10^{-2}$ 和 $10^{-3}$。每个底座在 TRACE 上额外执行 448 步 TII 和 576 步 TAP，在 CRG 上额外执行 576 步 TII 和 880 步 TAP。 [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [校准步数与实现](experiments/trace-native-ce-seed11/README.md#hide-prompt-校准更新)

### 4.3 指标与矩阵

在持续学习实验中，每学完一项任务，用该阶段的检查点评测全部任务，包括序列中尚未训练的任务。矩阵的第 $k$ 行对应训练完第 $k$ 项任务的检查点，第 $i$ 列对应第 $i$ 项任务的固定测试集。阶段 0 是同一底座、同一任务流各方法共享的冻结参照。

离线混合训练在相同累计优化步数保存检查点，逐次评测全部测试任务。各任务从训练开始即可访问，因此联合训练只报告各检查点的逐任务分数和宏平均，不计算即时表现、净习得、BWT 和 FWT。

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

两套基准都只在第 4 轮计算任务交叉熵。TRACE 的两档 Ours 和六条顺序训练基线均从冻结 Ouro 重新训练，在 64 个训练阶段检查点上合计评测 498,816 条输入。CRG 的八条持续学习轨迹沿用原有的末轮监督，合计评测 320,000 条输入。 [CRG 主结果和资源统计](experiments/trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [TRACE 末轮监督的复现设置](experiments/trace-native-ce-seed11/README.md)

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
| Ours，秩 8 | 56.73 | 56.48 | +34.46 | +0.29 | +13.88 |
| Ours，秩 32 | 57.91 | 58.30 | +36.20 | -0.45 | +13.98 |
| LoRA + mixed training（离线） | 57.12 | — | — | — | — |

在这一顺序与种子上，秩 8 Ours 的最终 OP 比 InfLoRA 高 0.70 个百分点。即时分差和后续阶段的任务保持分别贡献 0.42 和 0.28 个百分点。 [Ours 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) · [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/inflora.md)

秩 32 Ours 比秩 8 的最终 OP 高 1.18 个百分点，即时分数高 1.82 个百分点，BWT 低 0.73 个百分点。 [秩 32 Ours 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank32.md)

顺序 LoRA 在四项整串匹配任务上去除预测与参考的首尾空白后，最终 OP 为 46.24，BWT 为 -13.21 个百分点。 [LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/lora.md)

严格计分下，O-LoRA 的即时分数比顺序 LoRA 低 1.05 个百分点，BWT 提高 12.80 个百分点。两种计分下，O-LoRA 的最终 OP 均为 52.23，BWT 均为 -5.15 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/o-lora.md)

SD-LoRA 学完 20Minuten 后，前七项任务的均分由 52.78 降至 18.14。去除首尾空白后，八项任务的最终 OP 为 30.31，BWT 为 -31.31 个百分点。同一阶段中，七个历史方向逐位一致，合计历史增量的 Frobenius 范数由 11.47 降至 4.37。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md) · [训练检查点核验](docs/studies/spectral-looplora/sd-lora-audit.md#原生第四轮监督重跑)

HiDe-Prompt 在最后阶段为 7,794 条测试样本中的 7,764 条选中了对应任务的提示，样本准确率为 99.62%。与 HiDe-Prompt 相比，秩 8 Ours 的最终 OP 高 6.74 个百分点，其中即时分数相差 5.76 个百分点，后续变化贡献 0.98 个百分点。 [HiDe-Prompt 完整矩阵与任务路由](experiments/trace-native-ce-seed11/report/ouro-trace/hide-prompt.md)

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
| Ours，秩 8 | 48.300 | 48.250 | +39.425 | +0.056 | +9.806 |
| Ours，秩 32 | 50.000 | 50.250 | +41.825 | -0.278 | +9.361 |
| LoRA + mixed training（离线） | 46.725 | — | — | — | — |

CRG 上，秩 8 和秩 32 LoopLoRA 与 InfLoRA 的最终 pass@1 分差分别为 +4.700 和 +6.400 个百分点，即时分差分别为 +4.325 和 +6.325 个百分点。秩 8 LoopLoRA 在 `ab` 和 `binary_alternation` 上相对 InfLoRA 的分差分别为 +35.50 和 +15.25 个百分点。 [CRG 八张完整矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md)

前九个任务共 3,600 道题。秩 8 LoopLoRA 即时答对 1,581 道，其中 52 道在最终阶段答错，另有 54 道从错变对。InfLoRA 即时答对 1,550 道，其中 29 道在最终阶段答错，另有 16 道从错变对。 [CRG 逐题比较](experiments/trace-native-ce-seed11/report/crg-pairs.md)

### 4.5 Ouro 上秩 8 的机制消融

四组配置均在第 4 轮计算任务交叉熵，每项任务单独增加一个秩 8 分支。启用正则时，当前任务的 Fisher 在该任务训练结束后标定，从下一项任务起参与历史约束。表中列出每个标定批次的探针观测次数。

| 配置 | $\lambda$ | 第 2 轮 | 第 3 轮 | 第 4 轮 | 每批累计循环次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fisher(2,3,4) | 0.1 | 2 | 2 | 2 | 18 |
| 无 Fisher | 0 | 0 | 0 | 0 | 0 |
| Fisher(4) | 0.1 | 0 | 0 | 6 | 24 |
| Fisher(2,4) | 0.1 | 3 | 0 | 3 | 18 |

[表 2](#表-2-ouro-秩-8-的-fisher-标定读出)列出四组配置的最终分数与 BWT。

在 TRACE 上，Fisher(2,3,4) 减去 Fisher(4) 的即时分差为 −1.383 个百分点，后续变化项为 +1.264 个百分点，最终 OP 分差为 −0.118 个百分点。NumGLUE-cm 共 81 题，Fisher(4) 的即时和最终答对数分别为 45 和 39，Fisher(2,3,4) 均为 37。 [末轮 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md)

在 TRACE 上，Fisher(2,4) 减去 Fisher(2,3,4) 的最终 OP 分差为 +1.545 个百分点。NumGLUE-cm 上，两个配置的最终答对数分别为 50 / 81 和 37 / 81。按八项任务等权计算，NumGLUE-cm 对应的分差为 +2.006 个百分点，另七项合计 −0.461 个百分点。 [两读出 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/fisher24.md)

在 TRACE 上，三读出 LoopLoRA 与无 Fisher 的首阶段 LoRA 参数和 7,794 条测试生成完全一致。加入 Fisher 后，平均即时分数低 1.94 个百分点，旧任务后续变化的贡献高 30.20 个百分点，最终 OP 高 28.26 个百分点。 [无 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/without-fisher.md)

学完 20Minuten 后，无 Fisher 在四项整串匹配任务上以换行结尾的预测从 0 条增至 2,297 条，共 2,902 条。去掉预测与参考的首尾空白后，无 Fisher 的最终 OP 从 28.47 变为 49.35，BWT 从 −34.22 变为 −10.37 个百分点。三读出版本的两项分数均未变化，去除首尾空白后的最终分差为 7.38 个百分点。 [计分敏感性](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

秩 8 下，三读出 Ours 相对无 Fisher 在 CRG 上的最终分差为 19.13 个百分点。按第 4.3 节的分解，后续阶段的分数变化贡献 17.43 个百分点。以 CRG 的 binary_matrix 为例，无 Fisher 从学完该任务时的 96.75% 降至最后阶段的 16.75%，Ours 从 94.00% 变为 91.25%。

在 CRG 上，Fisher(2,4) 的最终分数比 Fisher(4) 高 4.225 个百分点，比 Fisher(2,3,4) 高 0.650 个百分点。 [CRG 消融指标与耗时](experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic) · [CRG 对照矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

### 4.6 Inkling 2 Mini Base 跨底座比较

Inkling 2 Mini Base 在第 6 至 17 层之间执行原生三轮循环，层号从 0 开始。前六层和末六层各执行一次。两档 Ours、四个顺序低秩基线和离线混合 LoRA 均适配循环核的 24 个 Q/V 投影，两个提示基线使用 32 个连续输入位置。Ours 等权标定第 2、3 轮，每批各三组探针观测，摘要秩、探针宽度和历史强度沿用 Ouro 配方。每个读出经过底座的末六层和词表头。 [模型配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/blob/b733a3f3232b24bf3f8015d80ca16705d972d40a/config.json)

16 条持续学习轨迹和两条离线混合训练轨迹采用同一冻结 Inkling 快照作为起点，使用第 4.1 节的样本划分、种子 11、有效训练批量 16 和逐任务生成上限。监督 token 由各底座的原生 tokenizer 编码，并在同一底座的各方法之间对齐。Inkling 训练采用官方专家权重的 BF16 反量化值，评测加载发布时的 NVFP4 与 MXFP8 打包权重。所有方法在 vLLM 中按输入长度稳定排序，每批至多提交 64 条请求。 [末轮监督配方](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg) · [冻结权重和训练一致性检查](experiments/trace-native-ce-seed11/inkling-storage.md)

两个基准的 144 个持续学习阶段使用相同的末轮监督规则。TRACE 上八种持续学习配置各完成 2,220 次主监督更新，监督 2,049,440 个目标 token。CRG 上各完成 3,000 次主监督更新，监督 859,530 个目标 token。两种秩的 LoopLoRA 均使用 TRACE 独立标定集上的 53,038 个目标位置和 CRG 训练集上的 23,192 个目标位置来估计 Fisher。八种持续学习配置在 TRACE 和 CRG 上分别生成并核验了 498,816 和 320,000 条阶段预测。 [统一监督的复现设置](experiments/trace-native-ce-seed11/README.md) · [CRG 真权重预检](experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json) · [TRACE 分阶段训练统计](experiments/trace-native-ce-seed11/report/efficiency.md#inkling-trace-的两种秩与训练耗时)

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
| Ours，秩 8 | 65.58 | 65.44 | +48.93 | +0.16 | +6.93 |
| Ours，秩 32 | 66.50 | 66.34 | +49.13 | +0.19 | +7.71 |
| LoRA + mixed training（离线） | 64.07 | — | — | — | — |

顺序 LoRA 在严格匹配下的最终 OP 为 22.89，BWT 为 -48.50 个百分点。学完最后一个任务 20Minuten 后，四个整串匹配任务中有 2,850 / 2,902 条生成以换行结尾，前一阶段为 0 条。去除这四项任务预测与参考的首尾空白后，最终 OP 为 53.90，BWT 为 -13.06 个百分点。 [完整阶段矩阵和逐任务计数](experiments/trace-native-ce-seed11/report/inkling-trace/lora.md)

秩 8 LoopLoRA 的最终 OP 在两种计分下均为 65.58，BWT 均为 +0.16 个百分点。去除首尾空白后，它比顺序 LoRA 的即时分数高 0.12 个百分点，最终分数高 11.68 个百分点。其中 11.56 个百分点来自旧任务在后续训练中的分数变化。 [秩 8 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) · [计分敏感性分析](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

O-LoRA 与秩 8 LoopLoRA 都为每项任务增加可训练的输入和输出因子，各更新 835,584 个参数。LoopLoRA 的最终分数高 5.16 个百分点，即时分差贡献 0.58，后续训练中的变化贡献 4.58。O-LoRA 在 Py150 和 MeetingBank 上从即时到最终分别下降 12.85 和 11.21 个百分点，LoopLoRA 分别上升 0.27 和 0.03 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/o-lora.md)

SD-LoRA 学完 20Minuten 后，ScienceQA 的得分从 88.45 变为 0，NumGLUE-cm 从 69.14 变为 8.64，NumGLUE-ds 从 66.46 变为 0.31。去掉四项整串匹配任务预测与参考的首尾空白后，最终 OP 从 20.67 变为 26.74，BWT 从 −49.08 变为 −42.14 个百分点。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/sd-lora.md) · [两种计分的复算](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

HiDe-Prompt 在末阶段为 7,794 个样本中的 7,751 个选中对应任务的提示，按样本计算的准确率为 99.45%，按任务等权为 98.38%。43 次任务选择错误中有 37 次来自 NumGLUE-ds。ScienceQA 的 2,000 个样本在末阶段均选中对应提示，该任务的即时分数和最终分数分别为 81.70 和 54.95。 [HiDe-Prompt 完整矩阵与路由统计](experiments/trace-native-ce-seed11/report/inkling-trace/hide-prompt.md)

CODA-Prompt 学完第 4 项任务 Py150 后，C-STANCE 上仅输出单个合法选项的比例从 99.90% 变为 8.35%，FOMC 从 92.54% 变为 0.60%。最后阶段这两个比例分别为 52.90% 和 5.04%。去掉四项整串匹配任务预测与参考的首尾空白后，最终 OP 从 29.19 变为 29.47。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/coda-prompt.md) · [逐阶段的合法选项输出率](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

相比同秩 InfLoRA，秩 8 LoopLoRA 在八个任务中有七个最终分数更高，Py150 低 0.10 个百分点。最终 OP 高 1.34 个百分点，其中即时分数贡献 +1.45 个百分点，旧任务的后续变化贡献 −0.11 个百分点。NumGLUE-cm、C-STANCE 和 NumGLUE-ds 的即时分差分别为 +4.94、+2.95 和 +2.46 个百分点。两种方法的最终 OP 与 BWT 均不受去除首尾空白影响。 [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/inflora.md) · [逐阶段变化](experiments/trace-native-ce-seed11/report/stage-transfer.md#trace)

将 LoopLoRA 的秩从 8 提升到 32，最终 OP 从 65.58 升至 66.50，即时分数提高 0.89 个百分点。最终分数在四项任务上升、四项下降。NumGLUE-cm 有 81 个样本，两个版本分别答对 60 和 65 题。由于 OP 对任务等权，这五题的差距对总体分数贡献了 0.77 个百分点。 [秩 32 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank32.md)

学完 C-STANCE、尚未学习 FOMC 时，秩 8 LoopLoRA 和 InfLoRA 各自的 496 条 FOMC 输出均以空格开头，严格得分均为 0。去除首尾空白后分别答对 277 和 311 题。学完 FOMC 后，两者的输出均不再以空格开头，分别答对 340 和 337 题。 [两种计分下的即时分数、净习得和 FWT](experiments/trace-native-ce-seed11/report/trace-whitespace.md#学习前的输出格式影响净习得和前向迁移)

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
| Ours，秩 8 | 47.850 | 48.175 | +38.175 | -0.361 | +11.111 |
| Ours，秩 32 | 48.575 | 48.325 | +38.500 | +0.278 | +10.917 |
| LoRA + mixed training（离线） | 47.000 | — | — | — | — |

顺序 LoRA 和秩 8 LoopLoRA 的即时分数分别为 48.275 和 48.175。两者最终分数分别为 30.625 和 47.850。在前九项任务中，顺序 LoRA 有 849 道题从对变错，143 道从错变对。在 `binary_matrix` 的 400 道题中，它刚学完时答对 375 道，最后答对 30 道。 [顺序 LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/lora.md)

O-LoRA 和秩 8 LoopLoRA 每阶段各训练 835,584 个参数。LoopLoRA 减去 O-LoRA 的即时分差为 +4.025 个百分点，旧任务后续变化项为 +7.975 个百分点，最终分差为 +12.000 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/o-lora.md)

SD-LoRA 在前九项任务的 3,600 道题中，有 650 道从学完该任务时答对变为最终答错，89 道从错变对。学习 `ab` 前后，前九项任务的方向保持不变，合计历史增量的 Frobenius 范数从 6.78 变为 5.94。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/sd-lora.md) · [两个底座的历史增量核验](docs/studies/spectral-looplora/sd-lora-audit.md#两个底座的历史增量)

HiDe-Prompt 在末阶段选对任务提示的样本数为 3,950 / 4,000，答对题数为 1,352 / 4,000。最后一项任务 `ab` 共 400 道题，其中 351 道选中对应提示，55 道答对。 [HiDe-Prompt 完整矩阵与路由统计](experiments/trace-native-ce-seed11/report/inkling-crg/hide-prompt.md)

CODA-Prompt 在前九项任务中有 637 道题从对变错，145 道从错变对。`rotate_matrix` 的即时分数和最终分数分别为 53.50 和 12.75，`string_manipulation` 分别为 41.00 和 0.25。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/coda-prompt.md) · [逐题计数](experiments/trace-native-ce-seed11/report/crg-pairs.md)

与同秩 InfLoRA 相比，秩 8 Ours 的即时分数高 0.125 个百分点，最终分数低 0.075 个百分点，对应 4,000 道题中少答对 3 道。Ours 在 `ab` 上高 12.25 个百分点，InfLoRA 在 `binary_alternation`、`binary_matrix` 和 `jugs` 上分别高 5.75、3.00 和 3.00 个百分点。 [Ours 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) · [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/inflora.md)

秩 8 Ours 与 InfLoRA 在 341 道题上的对错不同，其中 169 道仅 Ours 答对，172 道仅 InfLoRA 答对。前九个任务从学完该任务到最终阶段，Ours 有 50 道题从对变错、37 道从错变对，InfLoRA 分别为 26 道和 21 道。 [逐题计数与复算](experiments/trace-native-ce-seed11/report/crg-pairs.md)

秩 32 Ours 的最终 pass@1 为 48.575%，比秩 8 Ours 高 0.725 个百分点，比秩 8 InfLoRA 高 0.650 个百分点。相对 InfLoRA，最后一项任务 `ab` 多答对 58 道，前九项任务合计少答对 32 道。秩 32 Ours 在前九项任务上有 39 道题从对变错、49 道从错变对，因而 BWT 为 +0.278 个百分点。 [秩 32 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank32.md) · [逐任务配对](experiments/trace-native-ce-seed11/report/crg-pairs.json)

### 4.7 同秩的 LoopLoRA 与 InfLoRA

两种方法的单任务更新秩均为 8。按第 4.3 节的恒等式，对每组实验分别用 LoopLoRA 减去 InfLoRA，得到下表。单位为百分点，各列使用未舍入的分数独立计算。

| 底座与基准 | 最终分差 $\Delta A$ | 即时分差 $\Delta I$ | 旧任务后续变化 $(K-1)\Delta\mathrm{BWT}/K$ |
| --- | ---: | ---: | ---: |
| Ouro TRACE | +0.697 | +0.421 | +0.277 |
| Ouro CRG | +4.700 | +4.325 | +0.375 |
| Inkling TRACE | +1.338 | +1.448 | −0.109 |
| Inkling CRG | −0.075 | +0.125 | −0.200 |

按任务分数计算时，各任务权重为 $1/K$。 [逐任务矩阵](docs/README.md#主结果与阶段矩阵) · [各阶段的影响](experiments/trace-native-ce-seed11/report/stage-transfer.md)

InfLoRA 固定输入因子，LoopLoRA 同时学习输入、输出因子。单任务更新秩均为 8。Ouro 上两者每阶段分别训练 786,432 和 1,572,864 个参数，Inkling 上分别训练 393,216 和 835,584 个参数。

若要在最后一项任务后继续学习，需保留适配器及其历史状态。按检查点中这些张量的字节数计算，在 TRACE 上，秩 8 LoopLoRA 和 InfLoRA 分别占用 120.0 和 108.4 MiB（Ouro）、66.0 和 55.1 MiB（Inkling）。在 CRG 上，分别为 150.0 和 233.1 MiB（Ouro）、82.5 和 106.4 MiB（Inkling）。该统计包含历史摘要，排除底座与文件元数据。推理时两种方法都可以将更新合并到冻结投影。

### 4.8 普通 LoRA 的离线混合训练

混合训练和顺序训练的普通 LoRA 全程各使用一组秩 8 因子。Ours 的秩按单任务计算，推理时合并所有已学分支。四种配置在同一底座和基准上使用相同的主监督样本、目标 token 数和优化步数。下表用混合训练的最终分数减去对照方法的最终分数，单位为百分点，各列在舍入前计算。 [最后一步逐任务分差](experiments/mixed-lora-seed11/report/comparison.md)

| 底座与基准 | 混合 − 顺序 LoRA | 混合 − Ours 秩 8 | 混合 − Ours 秩 32 |
| --- | ---: | ---: | ---: |
| Ouro TRACE | +15.03 | +0.38 | -0.80 |
| Ouro CRG | +19.950 | -1.575 | -3.275 |
| Inkling TRACE | +41.18 | -1.51 | -2.43 |
| Inkling CRG | +16.375 | -0.850 | -1.575 |

混合训练的两个 TRACE 运行各评测 8 个检查点，两个 CRG 运行各评测 10 个，共 36 个检查点、328 个逐任务分数、204,704 条生成记录。图中第 0 步为冻结底座，每个点均为全部测试任务的宏平均，包括顺序训练尚未学习的任务。横轴按累计优化步数对齐，各检查点已经接触的训练任务和监督 token 组成可以不同。 [四张完整矩阵](docs/README.md#离线混合训练)

![混合与顺序 LoRA 及两档 LoopLoRA 的全测试集分数随优化步数的变化](experiments/mixed-lora-seed11/report/performance-by-step.svg)

两种训练均按有效批中的答案 token 数归一化交叉熵。在 Ouro TRACE 中，ScienceQA 和 FOMC 各使用 5,000 条次样本。顺序 LoRA 中两项各占 14.19% 的优化步。混合训练中，两项在每步监督 token 中的占比对所有步取平均后分别为 47.58% 和 0.48%。该占比描述交叉熵的归一化权重。 [两套底座上的逐任务监督量](experiments/mixed-lora-seed11/report/supervision.md)

在相同主监督预算下，批内样本长度分布随分组改变。计入提示、答案和填充后，混合训练处理的 token 数在 Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 上分别为顺序 LoRA 的 1.640、1.950、1.157、1.303 倍。 [有效批和微批统计](experiments/mixed-lora-seed11/report/supervision.md#有效批和微批)

### 4.9 混合训练与串行训练的数据量曲线

在每个预算下都学完全部十项任务后，两种方案的相对表现如何随训练量变化？我们在 Ouro-1.4B Base 上另做一组 CRG 开发集实验。训练和贪心生成均固定在第四轮，训练种子为 101。每个模型评测相同的十项任务，每项 256 题，报告开发集宏平均 pass@1。第 4.8 节与表 1 中 Ouro 的 CRG 混合训练使用种子 11，在 48k 次样本暴露后评测 4,000 道测试题。两套结果分开报告。

混合组连续训练一组秩 8 的 LoRA，每批均包含十项任务，在指定预算读取检查点。串行组在每个预算从同一底座独立训练 LoopLoRA，每项任务新增一个秩 8 分支、使用总预算的十分之一，完成全部十项后评测。两组逐项对齐样本及其顺序、监督 token 数和全局更新数。重复训练的样本重复计数，16k 为一遍。

![Ouro 在 CRG 上随监督样本暴露量变化的十项开发集分数](experiments/ouro_peft_scaling/report/paper.png)

**相同监督样本预算下的逐任务表现。** 横轴每格翻倍，纵轴为开发集 pass@1（%）。左图连接同一次混合训练的检查点，右图连接各次串行训练的终点。两图颜色与任务一一对应。

| 总暴露量 | 1k | 2k | 4k | 8k | 16k | 32k | 64k | 128k | 256k | 512k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 混合 LoRA | 18.44 | 20.98 | 26.99 | 32.27 | 42.54 | 46.52 | 49.06 | 50.98 | 55.20 | 56.05 |
| 串行 LoopLoRA | 13.28 | 14.38 | 16.84 | 22.19 | 34.88 | 46.68 | 49.88 | 53.52 | 54.14 | 54.73 |
| 串行减混合（百分点） | −5.16 | −6.60 | −10.16 | −10.08 | −7.66 | +0.16 | +0.82 | +2.54 | −1.05 | −1.33 |

两组的相对表现随预算改变。差值按原始答对题数计算。训练一遍及以内的五档均为混合组得分较高。一遍时，混合组在 AB 和 Binary Matrix 上分别多答对 108 和 86 题，十项合计多答对 196 题。在 32k、64k 和 128k，串行组分别多答对 4、21 和 65 题。增至 256k 和 512k（16 遍和 32 遍），混合组分别多答对 27 和 34 题。

128k 时串行组只在两项上得分更高。事后按任务分解，Binary Alternation 一项多答对 99 题，其余九项合计少答对 34 题。到 256k，混合组在该项的答对数从 91 增至 183，串行组仍为 190。其余九项的净差保持不变。因此从 128k 到 256k，宏平均分差的变化全部来自这一项。到 512k，混合组在该项答对 206 题，串行组答对 198 题。中间三档的均值优势没有延续到更大的预算。

任务内样本数相同仍会带来不同的损失占比。以 128k 为例，Binary Alternation 在两组均提供 26,952 个监督 token。按每批有效监督 token 数归一交叉熵后，该任务的平均占比在混合组为 1.21%，在串行组为 10%。两组的累计适配器容量、优化器切换、历史正则和计算开销也不同。这组单种子曲线比较两种完整训练方案，无法将分差单独归因于训练顺序、Fisher 约束或循环深度。 [逐题计数与实验记录](docs/studies/crg-peft-scaling/README.md)

为核对推理缓存的影响，我们对 Ouro × CRG 的 20 份原始权重使用 Transformers 内置的 `dynamic_full` 重新评测。主评与独立合并后的重放逐题 token 一致。与先前使用仓库预分配缓存的 51,200 条记录相比，回答文本、生成长度、终止原因、格式和正误均未变化。历史记录未保留完整 token 序列。十档逐任务分数与宏平均全部复现。[逐检查点核验](experiments/peft_replication/diagnostics/ouro-crg-dynamic/comparison.csv)

**更换底座后的 CRG 结果。** Inkling 2 Mini Base 使用三轮原生训练与贪心生成。沿用 Ouro 的十档预算、每批样本、开发题与种子 101。两种模型分别用自己的分词器编码，同一模型内两组的监督 token 数逐档相同。20 份评测权重共生成 51,200 条回答，均与独立合并后的重放逐题 token 一致。[原生执行与存储设置](experiments/peft_replication/README.md#inkling-的正式执行路径)

![Inkling 2 Mini Base 在 CRG 上随监督样本暴露量变化的十项开发集分数](experiments/peft_replication/report/inkling-crg/curves.png)

| 总暴露量 | 1k | 2k | 4k | 8k | 16k | 32k | 64k | 128k | 256k | 512k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 混合 LoRA | 20.39 | 22.89 | 32.27 | 36.17 | 45.08 | 47.27 | 51.09 | 52.03 | 52.89 | 52.27 |
| 串行 LoopLoRA | 1.80 | 12.97 | 22.62 | 35.43 | 43.32 | 47.81 | 49.26 | 51.72 | 51.99 | 51.33 |
| 串行减混合（百分点） | −18.59 | −9.92 | −9.65 | −0.74 | −1.76 | +0.55 | −1.84 | −0.31 | −0.90 | −0.94 |

Inkling 只在 32k 时串行均分更高。该档两个底座的串行模型在 Binary Alternation 上都多答对 16 题，其余九项合计在 Ouro 上少答对 12 题，在 Inkling 上少答对 2 题。Ouro 在 64k、128k 的串行均分优势未在 Inkling 上复现。逐一剔除单项后，只有去掉 Binary Alternation 时，两个底座的十档结果才全部为混合均分较高。该项敏感性分析保留原训练过程和各任务输出，表中正式均分仍纳入全部十项。[同档对照与逐项剔除](experiments/peft_replication/report/comparison-crg/README.md)

**在 TRACE 上复核同一问题。** 保持 Ouro-1.4B Base、四轮训练与推理、种子 101 及十个预算不变。TRACE 的八项任务共 7,047 条训练样本，每档按各项训练集大小分配样本。两种方案逐项使用相同的样本前缀，更新数、有效批大小分布和监督 token 总数相同。混合组在每个有效批内混合任务。串行组在每档从底座重新开始，完成八项任务后评测。开发集固定为 1,683 题，OP 为八项原生指标的等权平均，按百分制报告。

这一对照的正式训练和 Fisher 标定都使用官方 Ouro 模型及原生补齐 SDPA。推理直接调用官方贪心生成，使用 Transformers 内置的 `dynamic_full` 缓存，逐题比对独立重放生成的 token。[缓存与掩码核验](experiments/peft_replication/README.md#原生生成与缓存核验)

![Ouro-1.4B Base 在 TRACE 上随监督样本暴露量变化的八项开发集分数](experiments/peft_replication/report/ouro-trace/curves.png)

| 总暴露量 | 1k | 2k | 4k | 8k | 16k | 32k | 64k | 128k | 256k | 512k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 混合 LoRA | 47.02 | 47.23 | 49.31 | 54.31 | 55.06 | 56.48 | 57.20 | 56.75 | 57.30 | 57.96 |
| 串行 LoopLoRA | 38.70 | 41.63 | 48.16 | 53.37 | 54.32 | 55.13 | 55.70 | 53.56 | 52.67 | 54.98 |
| 串行减混合（百分点） | −8.32 | −5.61 | −1.15 | −0.94 | −0.74 | −1.34 | −1.50 | −3.18 | −4.64 | −2.98 |

Ouro 在 TRACE 上十档均为混合组 OP 较高。两组最接近的一档是 16k，相差 0.74 个百分点。逐一去掉八项中的任一项，只有在 8k 和 16k 去掉 NumGLUE-cm 后，剩余七项的均分才转为串行更高。512k 时两组各有四项得分更高，但各项的分差大小不同。MeetingBank 和 NumGLUE-cm 合计使串行 OP 低 3.28 个百分点，其余六项合计使串行 OP 高 0.30 个百分点。[十档成绩与逐项剔除](experiments/peft_replication/report/ouro-trace/README.md)

同一模型在不同任务上，哪种训练方式以更少的样本达到相同分数？我们用两个例子说明，每项都取两组实测最高分中较低的一个作参照。FOMC 在十档中有九档是串行组得分更高。要在 256 题中至少答对 178 题，串行组在 8k 首次达到，混合组在 32k 首次达到。NumGLUE-cm 的十档均为混合组得分更高。要在 41 题中至少答对 22 题，混合组在 64k 首次达到，串行组在 512k 首次达到。首次达到不保证后续档位维持该分数。例如 FOMC 的串行分数在 16k、64k 和 128k 都低于这一参照。所有比较均限于实际测量的十档。[各任务所有实测分数的首次达到和后续回落](experiments/peft_replication/report/ouro-trace/thresholds.csv)

早期的实现对照使用去补齐的变长注意力、融合投影和自定义算子。两条路径在相同初始化下抽查的四个实际批次中，LoRA 梯度余弦相似度为 0.6019 至 0.9985。实现对照的十档分数单独归档，不进入原生训练表。各次串行训练只评最终状态，曲线无法直接测量先前任务的遗忘量。[跨模型实验记录](docs/studies/peft-scaling-replication/README.md) · [实现对照及十档成绩](docs/studies/peft-scaling-replication/packed-ouro.md) · [计算路径核对](experiments/peft_replication/README.md#初始数值核对)

## 5. 实验范围与重复计量

主实验每套任务流使用一个顺序和一个训练种子。第 4.9 节在独立设置下使用另一种子，未对主实验做多种子重复。输入侧 Fisher 将权重敏感度压缩为逐投影的低秩近似。Ouro 上三组启用 Fisher 的秩 8 配置对齐标定样本、观测次数和摘要秩，前后向的总循环次数随标定深度而变。无 Fisher 配置跳过标定。项目早期对 TRACE 的结构与超参探索接触过官方测试集。不同底座上的结果各自对应其原生轮数、tokenizer 和评测精度。

在 Ouro 的每个基准内，四组秩 8 配置的首阶段 LoRA 因子逐张量一致。在同一 CPU 环境下按评测代码重建的 48 个 Q/V 投影也具有相同摘要。以下列出首阶段检查点在全部任务上的平均分，以及独立 vLLM 贪心评测中与 Fisher(2,3,4) 的输出文本不同的样本数。 [逐任务计数和权重摘要](experiments/trace-native-ce-seed11/report/first-stage.json) · [核验程序](experiments/trace-native-ce-seed11/first_stage.py)

| 配置 | TRACE 首阶段 OP | 文本不同数 / 7,794 | CRG 首阶段 pass@1 | 文本不同数 / 4,000 |
| --- | ---: | ---: | ---: | ---: |
| Fisher(2,3,4) | 16.728 | 0 | 7.825 | 0 |
| 无 Fisher | 16.728 | 0 | 7.825 | 0 |
| Fisher(4) | 16.680 | 1,156 | 7.750 | 408 |
| Fisher(2,4) | 16.648 | 1,151 | 7.875 | 415 |

离线混合训练的主结果采用主评测流程在固定末步的首次全量生成。另起一个 vLLM 进程直接加载末步检查点，保持权重不变，按原顺序用相同的贪心解码配置连续生成两次。两次复测共用该进程。Inkling 的主评与复测在不同 GPU 上并行启动。表中两列文本不同数的分母为单次评测的样本数。复测沿用同一训练种子和检查点，不参与主表计分。 [逐任务核验记录](experiments/mixed-lora-seed11/report/repeats/)

| 底座与基准 | 主评 | 复测 1 | 复测 2 | 主评与复测 1 文本不同数 | 两次复测文本不同数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 57.12 | 56.89 | 56.89 | 549 / 7,794 | 0 / 7,794 |
| Ouro CRG | 46.725 | 46.750 | 46.750 | 400 / 4,000 | 0 / 4,000 |
| Inkling TRACE | 64.07 | 64.07 | 64.07 | 0 / 7,794 | 0 / 7,794 |
| Inkling CRG | 47.000 | 47.000 | 47.000 | 0 / 4,000 | 0 / 4,000 |

所有复测进程中实测的 Q/V 投影都与从冻结权重及 LoRA 因子独立计算的权重逐位一致。Ouro 的两个基准还分别用另一个新进程生成末步结果，再评测倒数第二个检查点并切回末步。该进程的末步分数为 TRACE 56.78、CRG 46.825，切换前后的末步输出逐条相同。与表中复测 1 相比，TRACE 有 573 条、CRG 有 400 条文本不同。 [复测设置与检查点切换](experiments/mixed-lora-seed11/README.md#最后一步的重复生成)

旧版 TRACE 辅助监督实验、早期硬谱分段、路由探索和多深度对照保存在独立实验归档。 [补充实验与历史记录](docs/archive.md)

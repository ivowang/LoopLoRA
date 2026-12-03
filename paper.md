# LoopLoRA: Continual Low-Rank Adaptation for Looped Models

> **研究定位**　研究预训练循环语言模型中的无回放持续适配。给定相同的共享循环核和低秩方向预算，循环步调制能否改善新任务学习与旧任务保持之间的权衡？训练深度以外是否仍有收益？

## 核心摘要（TL;DR）

LoopLoRA 为每项任务学习低秩更新方向，并用两个共享的阻尼时间基调节每个方向在循环步上的强度。训练时以旧任务刚学完时的模型为参考，用循环基系数空间的 Fisher 迹 Gram 正则约束**合并权重的总变化**，覆盖新增方向和旧系数调整。参考统计在任务结束时用当期数据估计，后续训练只读取模型和统计量。部署时可精确合并为一个稳态权重和一个瞬态矩阵。增量存储和逐步开销与任务数及训练深度无关，整次推理的循环计算随实际步数增长。

经验主张需要满足两个可检验条件。两基调制应当在相近的新任务表现下减少旧任务遗忘。Fisher 加权应当相对于同强度的等步正则降低旧分布漂移，并在实测训练深度以外保持收益。

## 1. 研究动机与问题定义（Motivation & Problem Formulation）

### 1.1 设定

任务按 $\mathcal D_1,\ldots,\mathcal D_K$ 顺序到达，训练时知道任务边界。任务 $k$ 的训练与标定只访问当期数据，可读取以前的低秩因子和统计量。独立评测器保留各任务的测试集。所有任务用同一个模型生成，模型根据文本指令预测，无需任务 ID 或按任务选适配器。

冻结底座和循环核外的参数。记循环核中被适配的线性投影为 $\ell\in\{1,\ldots,L\}$，底座权重为 $W_{\ell,0}$。一次前向在训练时执行固定 $T$ 步，在评测时执行指定的 $d$ 步。

$$
h^{(t)}=f_t\big(h^{(t-1)},x_{\rm inj};\{W_{\ell,0}+\Delta W_\ell(t)\}_{\ell=1}^L\big),
\qquad
z^{(d)}=\operatorname{Head}(h^{(d)}).
$$

下标 $t$ 允许底座自身具有步相关操作。$h^{(0)}$ 和 $x_{\rm inj}$ 由底座给定。主实验使用固定深度和最终步输出，可以在同一检查点上显式改变 $d$。自适应退出另行评估。

### 1.2 三个可检验的机制假设

- **跨步输入子空间。** 令 $X_{i,\ell,t}$ 为旧任务 $i$ 在第 $t$ 步送入目标投影的实际输入。静态更新在这些输入上逐步零响应的充分条件是 $\Delta W_\ell X_{i,\ell,t}=0$ 对所有 $i,t$ 成立。合并各步的样本张成空间只会增大，谱能量有效秩和实际可用的近似零空间由样本与谱决定。InfLoRA 的激活统计与 O-LoRA 的适配器方向正交约束需要分别解释。
- **扰动沿循环传播。** 在固定深度 $d$ 的同一参考轨迹上，记 $J_t=D_h f_t$、$B_{\ell,t}=D_{W_\ell}f_t$。对各步小扰动 $E_\ell(t)$，一阶响应是

  $$
  \delta h^{(d)}
  =
  \sum_{t=1}^{d} J_d\cdots J_{t+1}\sum_\ell B_{\ell,t}[E_\ell(t)]
  + o(\|E\|).
  $$

  末步的空乘积取恒等算子。$B_{\ell,t}$ 包含目标投影在循环块内部的后续运算。同一个静态 $E_\ell$ 可在不同步产生方向不同的响应。各项可能累积、衰减或抵消。逐步敏感性及其与 $d$ 的关系由干预实验决定。递归梯度传播和共享 LoRA 的步级展开已有分析。 [Pascanu 等](https://proceedings.mlr.press/v28/pascanu13.html) · [Loop Dropout 附录 B](https://arxiv.org/html/2609.34218v3#A2)
- **跨步适配需求。** 不同任务可能需要同一方向在不同阶段发挥作用。静态幅度给所有步施加相同的更新，逐步独立 LoRA 为每步学习单独方向。LoopLoRA 在固定方向预算下学习步调制，训练范围外按同一个绝对步号公式计算。各任务的更新收益、旧任务扰动灵敏度和外推表现均需要测量。

### 1.3 与相关工作的关系

SD-LoRA 使用冻结的历史低秩方向与可更新的静态幅度。Relaxed Recursive Transformers 使用逐步独立的低秩更新，TimeLoRA 在扩散时间维度上学习低秩基的组合。Loop Dropout 已在 Ouro 上测量各循环步的 LoRA 适配收益，并通过训练期随机屏蔽和逆存活率缩放改善深度迁移。循环模型的持续学习也已有共享权重和参数正则研究。SPACE-LoRA 使用历史有效权重 Fisher 选择要保护的输入子空间。LoopLoRA 的迹运算保留的是时间基维度，并对合并增量施加软约束。本文研究的是**有效权重的时间基调制及其历史约束如何改变循环语言模型的持续学习权衡**。 [SD-LoRA](https://openreview.net/forum?id=5U1rlpX68A) · [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) · [TimeLoRA](https://openreview.net/forum?id=38P40gJPrI) · [Loop Dropout](https://arxiv.org/abs/2609.34218) · [Ehret 等](https://openreview.net/forum?id=8xeBUgD8u9) · [SPACE-LoRA](https://arxiv.org/html/2609.34453#A2)

## 2. 核心方法（LoopLoRA）

### 2.1 跨步共享方向与端点幅度

用绝对循环步定义两个基函数。令 $q_t=2^{-(t-1)/\tau}$，$\psi(t)=(q_t,1-q_t)^\top$，其中半衰期 $\tau>0$ 在开发序列上确定后固定。权重增量为

$$
D_{\ell,j}=\frac{B_{\ell,j}A_{\ell,j}}{\|B_{\ell,j}A_{\ell,j}\|_F},
\qquad
\Delta W_\ell(t)
=\sum_{j\le k}
\big[q_t c_{\ell,j,E}+(1-q_t)c_{\ell,j,\infty}\big]D_{\ell,j}.
$$

$c_{\ell,j,E}$ 与 $c_{\ell,j,\infty}$ 是第 1 步和极限步的幅度。它们按任务、投影学习，历史方向冻结而幅度可更新。共享基在所有任务和评测深度中使用相同的 $\tau$。当两个幅度绑定为同一个标量时，模型回到静态形式。原草稿的 $\{1,q_t,1-q_t\}$ 张成相同的二维空间。

学习新任务 $k$ 时暂用未归一化的 $B_{\ell,k}A_{\ell,k}$。初始化 $A$ 为随机低秩因子、$B=0$、两个端点幅度均为 1，初始函数沿用上一个模型，$B$ 可从任务梯度开始更新。任务结束时用 $\nu=\|BA\|_F$ 归一化方向，并把两个幅度同时乘 $\nu$。若 $\nu=0$，省略该零方向。因子分解和线性相关方向的系数可能有多种表示。正则定义在合并有效权重上，这次重标定严格保持函数和正则值。

### 2.2 精确折叠与推理成本

令 $m\in\{E,\infty\}$，$M=2$，并定义合并端点 $Z_{\ell,m}=\sum_{j\le k}c_{\ell,j,m}D_{\ell,j}$。训练与推理都满足

$$
W_\ell(t)
=
W_{\ell,0}+\sum_m\psi_m(t)Z_{\ell,m}
=
\underbrace{W_{\ell,0}+Z_{\ell,\infty}}_{W_{\ell,\infty}}
+
q_t\underbrace{(Z_{\ell,E}-Z_{\ell,\infty})}_{R_\ell}.
$$

折叠在实数算术下是等式。推理只需存 $W_{\ell,\infty}$ 与 $R_\ell$，按步计算 $W_{\ell,\infty}x+q_t R_\ell x$。$R_\ell$ 作为低秩更新之和可以变成稠密矩阵。相对于同等精度的底座，每个目标投影额外存一张 $d_{\ell,\rm out}\times d_{\ell,\rm in}$ 矩阵，朴素实现每次调用增加一次相应的矩阵乘法。训练阶段保留历史低秩字典和系数，成本随任务数增长。以真实投影尺寸、精度、训练显存和端到端推理延迟报告代价。

### 2.3 以历史任务为锚的 Fisher 迹正则

**约束对象。** 任务 $i$ 结束时记合并端点为 $Z^{[i]}_{\ell,m}$。学习后续任务时令 $E^{[i]}_{\ell,m}=Z_{\ell,m}-Z^{[i]}_{\ell,m}$。这是当下模型相对于参考模型的总位移，包含历史幅度的改动以及任务 $i$ 之后新增的方向。每个历史任务以它刚学完时的模型为参考，避免将已累积的漂移重置到最近一轮。

**度量。** 在任务 $i$ 的标定集上取 teacher-forced 目标前缀 $u$，让 token $y$ 从参考模型的 $p_i(\cdot\mid u)$ 抽样。两个合并端点的 score 通过全深度 $T$ 的反传获得。

$$
S^{[i]}_{\ell,m}(u,y)=\nabla_{Z_{\ell,m}}\log p_i(y\mid u),
\qquad
G_{i,\ell,mn}=\mathbb E_{u\sim\mathcal C_i,\;y\sim p_i(\cdot\mid u)}
\big[\langle S^{[i]}_{\ell,m},S^{[i]}_{\ell,n}\rangle_F\big].
$$

这里 $\mathcal C_i$ 是标定集中有效目标 token 前缀的经验分布。若把每次投影调用临时视作独立权重，记其 score 为 $g^{[i]}_{\ell,t}$，则 $S^{[i]}_{\ell,m}=\sum_t\psi_m(t)g^{[i]}_{\ell,t}$。$G_{i,\ell}$ 是该投影的 Fisher 块沿空间维取迹所得的 $M\times M$ Gram，含有不同步贡献的内积。$M=2$ 时每个任务、每个投影的原始 Gram 有 3 个独立数。该近似对投影内部的空间方向采用同一度量，主实验检验此近似保留的时间信息是否足够。 [EWC](https://www.pnas.org/doi/10.1073/pnas.1611835114) · [递归网络的曲率近似](https://openreview.net/forum?id=HyMTkQZAb)

**标定实现。** 在参考模型每个目标投影加入值为零的探针 $\sum_m \psi_m(t)U_{\ell,m}V_\ell^\top$，其中 $U_{\ell,m}=0$，$V_\ell\in\mathbb R^{d_{\ell,\rm in}\times p}$ 的元素独立且等概率取 $\pm1$，初始取 $p=8$ 个探针。同一投影的基共享 $V_\ell$，与 token 抽样独立。反传得到 $\nabla_{U_{\ell,m}}\log p_i=S^{[i]}_{\ell,m}V_\ell$。用探针梯度的内积除以 $p$ 估计 Frobenius 内积。每个 minibatch 可以独立抽样各有效位置的 token，再求 sampled log-prob 之和后反传。给定前缀的 score 均值为零，独立抽样使跨位置交叉项的期望为零。对各 batch 的 Gram 求和后除以有效目标 token 总数。标定使用参考模型的 eval 模式、全 BPTT 和 FP32 统计，之后移除探针。以小规模稠密计算验证实现和估计方差。

**训练目标。** 定义单任务正则和第 $k$ 阶段的目标为

$$
\begin{aligned}
\mathcal R_i(Z)
&=\sum_{\ell,m,n}G_{i,\ell,mn}\langle E^{[i]}_{\ell,m},E^{[i]}_{\ell,n}\rangle_F,\\
\mathcal L^{(k)}
&=\mathcal L_{\rm SFT}(\mathcal D_k;Z)
+\frac{\lambda}{\max(1,k-1)}\sum_{i<k}\mathcal R_i(Z).
\end{aligned}
$$

$\mathcal R_i$ 同时作用于新方向和历史幅度，选择 $\lambda$ 时同时看新任务拟合与保留。基于同样的权重空间范数，“只约束旧任务自己的系数”“所有步等权”“仅重视单步，不保留跨步项”均可作为对照。

### 2.4 历史正则的增量压缩

每个投影只需对历史任务累积

$$
H_{\ell,mn}=\sum_{i<k}G_{i,\ell,mn},
\qquad
C_{\ell,m}=\sum_{i<k}\sum_n G_{i,\ell,mn}Z^{[i]}_{\ell,n}.
$$

于是除去与当前参数无关的常数，有

$$
\sum_{i<k}\mathcal R_i(Z)
=
\sum_{\ell,m,n}H_{\ell,mn}\langle Z_{\ell,m},Z_{\ell,n}\rangle_F
-
2\sum_{\ell,m}\langle C_{\ell,m},Z_{\ell,m}\rangle_F
+\text{const}.
$$

保存 $C_{\ell,m}$ 在冻结低秩字典里的系数即可。新阶段在已累积的系数上加入当前参考端点的加权贡献。低秩方向的内积可由 $\operatorname{tr}[(B_a^\top B_b)(A_b A_a^\top)]$ 得到。训练用低秩因子前向与计算正则，部署时才合并成稠密矩阵。若缓存所有历史方向的两两内积，将这项随 $K^2$ 增长的可选缓存计入训练开销。用最新权重代替各历史参考的版本作为同度量的锚点消融。 [Online EWC](https://proceedings.mlr.press/v80/schwarz18a.html)

### 2.5 算法流程

~~~text
Input: frozen looped LM, fixed T and temporal basis ψ, task stream.
Initialize the low-rank dictionary and the history moments H, C as empty.

For each stage k:
  Initialize a new low-rank branch per target projection with B = 0.
  Train its factors and all amplitudes on the current task.
  Keep the history moments fixed and apply the total weight drift penalty.
  Normalize and freeze each new nonzero direction, rescaling its amplitudes.
  Estimate the Fisher trace Gram at this checkpoint on current calibration data.
  Add the Gram and its product with the current endpoints to H and C.
  Export the checkpoint to the evaluator.

Inference:
  Fold all task directions into W∞ and R per target projection.
  At loop t, apply W∞ x + q(t) R x.
~~~

## 3. 理论分析（Theory）

### 3.1 固定深度的局部输出漂移上界

对旧任务 $i$ 的固定深度 $T$，考虑参考模型与端点扰动模型在相同前缀上的 token 分布。以 $\mathbf S_\ell,\mathbf E_\ell$ 表示把各基方向的 score 与扰动矩阵展平后按列堆起来的矩阵。若参考点附近的输出分布光滑，则

$$
\begin{aligned}
\mathbb E_u\,D_{\rm KL}(p_i(\cdot\mid u)\Vert p_Z(\cdot\mid u))
&=\tfrac12\mathbb E_{u,y}\Big(\sum_\ell \operatorname{tr}(\mathbf S_\ell\mathbf E_\ell^\top)\Big)^2+o(\|E\|^2)\\
&\le \tfrac{LM}{2}\mathcal R_i(Z)+o(\|E\|^2).
\end{aligned}
$$

第一行来自模型 Fisher 的二阶展开。对每个投影，$\mathbf S_\ell\mathbf E_\ell^\top$ 的秩至多为 $M$，所以迹的平方至多为 $M\|\mathbf S_\ell\mathbf E_\ell^\top\|_F^2$。再对各投影用 Cauchy–Schwarz 不等式，并展开 Frobenius 内积，即得到第二行。上界基于总体 Gram 和局部扰动，使用低秩探针得到的经验统计、远距离权重变化与离散任务得分都需要单独检验。

### 3.2 时间调制何时增加局部可塑性

在一个固定方向的端点坐标中，令新任务局部梯度为 $g$，旧任务扰动度量为 $F\succ0$，例如旧输出 Fisher 的端点拉回加小的恒等项。固定同一预算 $v^\top Fv\le\epsilon^2$。把线性目标写到度量 $F$ 的白化坐标，应用 Cauchy–Schwarz 不等式。两基模型的最优首阶下降量为 $\epsilon\sqrt{g^\top F^{-1}g}$，静态模型限制 $v\in\operatorname{span}(\mathbf 1)$，得到 $\epsilon\,|g^\top\mathbf 1|/\sqrt{\mathbf 1^\top F\mathbf 1}$。前者至少同样大，严格增益的条件是 $F^{-1}g$ 有静态子空间之外的分量。这给出可测试的两任务干预。保持空间方向和旧任务扰动预算一致，比较可以达到的新任务下降量。

静态情形的曲率随深度变化可以用标量递推说明。对 $h^{(t)}=a h^{(t-1)}+\alpha$、$h^{(0)}=0$ 与末步平方损失，$\alpha$ 的曲率为 $(\sum_{s=0}^{T-1}a^s)^2$。$|a|<1$ 时曲率有界，$a=1$ 时为 $T^2$，$a>1$ 时指数增长。低损区域是否随深度缩窄取决于实测的响应和曲率。

### 3.3 深度外推的条件性轨迹界

用 $d$ 表示超过训练深度的评测步数。端点形式保证 $\sup_t\|W_\ell(t)-W_\ell^{[i]}(t)\|_F$ 受端点位移最大范数控制。若参考与当前轨迹处于共同不变邻域，循环映射在状态上均匀 $\rho$-收缩（$\rho<1$），对权重在同一邻域内具备一致 Lipschitz 常数 $L_W$，且初始状态一致，则

$$
\sup_{d\ge1}\|h^{(d)}-h_{[i]}^{(d)}\|
\le \frac{L_W}{1-\rho}\sup_t\|\{W_\ell(t)-W_\ell^{[i]}(t)\}_{\ell=1}^L\|.
$$

这是对循环状态扰动的条件性结论。原生模型是否满足局部条件、超过 $T$ 时的任务表现，以及学习的退出门何时改变决策，由深度扫参与早停实验测量。

## 4. 模型选型与实验蓝图（Model Selection & Experimental Plan）

### 4.1 模型、循环深度和输出

| 角色 | 检查点 | 适配深度 $T$ | 固定评测深度 $d$ |
| :--- | :--- | :---: | :--- |
| 受控诊断 | 小型共享循环 Transformer 及标量递推 | $2,4,8$ | $2,4,8,16$ |
| 主实验 | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) 基础版 | $4$ | $2,4,6,8$ |
| 跨架构复验 | [tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) | $8$ | $4,8,16,32$ |

- **Ouro。** 固定模型修订版，同步设置模型的实际循环数与缓存所读的 `total_ut_steps`，记录真实循环核调用次数。各环节都显式从末步读取 logits。SFT 在外部计算移位后的真实目标 token 交叉熵，Fisher 标定使用从参考分布抽样的 token，主评测用末步模型生成并按任务评分。发布代码在传入标签时会优先使用门控加权 logits，单独设置读出步参数也只会选择已计算的状态。开跑前用小样本校验全深度梯度及有缓存、无缓存的推理输出。Ouro 论文中基础版在第 4 步以后随任务出现退化，故保留冻结模型的完整深度曲线。 [Ouro 论文 §5.3](https://arxiv.org/html/2510.25741v1#S5.SS3) · [固定版本模型实现](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/modeling_ouro.py#L762)
- **Huginn。** 使用全 BPTT 的深度参数 $(0,T)$，校验每步梯度。标量深度在发布实现里用于无梯度迭代。对融合 QKV 中的 Q/V 行切片加适配器。固定同一样本的初始循环状态采样种子，配对比较方法和评测深度。Huginn 的原始预训练使用随机递归深度，16/32 步检验的是超出本次**适配**深度的迁移。 [固定版本模型配置](https://huggingface.co/tomg-group-umd/huginn-0125/blob/bb6621b65e90b6a4b9b29ef88dc83866d450470c/config.json) · [模型实现](https://huggingface.co/tomg-group-umd/huginn-0125/blob/bb6621b65e90b6a4b9b29ef88dc83866d450470c/raven_modeling_minimal.py#L725)
- **对齐训练。** 在同一底座上冻结相同部分，仅适配循环核 Q/V。主对照匹配每项任务的低秩方向预算 $r=8$、数据顺序、目标 token mask、优化步数和调参次数，报告端点标量及历史统计的额外成本。原方法有专属秩或特定参数更新规则时，保留规则并列出实际可训练参数、训练态总占用和部署开销。不同训练深度固定训练 token 与优化步数，单列循环 FLOPs 和时间。截断 BPTT 作为额外消融，标定仍用全 BPTT。

ARLoop 保留为范围内的可选复验。其深度注意力依赖各有效子层的查询参数，新增循环步时须明确查询初始化与评测协议。 [ARLoop](https://arxiv.org/html/2611.05234#A4.SS2)

### 4.2 数据与执行矩阵

| 实验 | 任务序列和规模 | 主要比较 |
| :--- | :--- | :--- |
| 两任务开发与机制诊断 | SNLI → TREC-coarse 及反序。每任务固定 512 条训练样本、128 条独立标定样本，从训练源确定性抽取。开发评分用官方验证或从训练源另切 256 条。 | Ouro 按 $T\in\{2,4\}$ 分开训练，各自测 $d\in\{2,4\}$，同一比较固定绝对步半衰期。锁定配置后，$T=4$ 的同一检查点另测 $d=6,8$。 |
| TRACE 主实验 | 两个已发布的顺序，每任务先从官方训练集预留 128 条标定数据，再选至多 1,000 条训练样本。 | Ouro 上的静态加 Fisher、两基加等步正则、两基加 Fisher 及 SeqLoRA 加 Loop Dropout 做两顺序的配对比较。其他核心基线和完整消融覆盖首个顺序。 |
| 跨架构复验 | Huginn 上复用 TRACE 第一顺序和数据清单。 | 静态加 Fisher、两基加等步正则、两基加 Fisher，在固定 $T=8$ 下完整扫深度。 |
| 其他标准基准 | Standard CL Long Sequence 15-task 使用 O-LoRA 公布的长序列顺序 4。在 GLUE/SuperGLUE 官方 test 标签不可用时，使用官方验证集作最终评测，从训练集留当期开发集。 | 每任务至多使用 1,000 条训练样本。Ouro 上用三个配对种子确认核心效应在分类持续学习上是否复现。 |

TRACE 第一顺序为 C-STANCE → FOMC → MeetingBank → Py150 → ScienceQA → NumGLUE-cm → NumGLUE-ds → 20Minuten。第二顺序为 NumGLUE-cm → NumGLUE-ds → FOMC → 20Minuten → C-STANCE → Py150 → MeetingBank → ScienceQA。按官方任务模板与脚本计算 Accuracy、ROUGE-L、代码编辑相似度和 SARI，不引入额外回放。报告本文使用的受限训练集大小。分类机制诊断的两项数据在上述主套件以外。 [TRACE 原稿及顺序](https://arxiv.org/html/2310.06762) · [TRACE 脚本与数据](https://github.com/BeyonderXX/TRACE) · [O-LoRA 的序列](https://aclanthology.org/2023.findings-emnlp.715.pdf#page=13) · [SNLI](https://nlp.stanford.edu/projects/snli/) · [TREC](https://cogcomp.seas.upenn.edu/Data/QA/QC/)

每个模型内固定 tokenizer、最大输入及生成长度、解码策略和评分脚本。主实验从 2,048 token 的总训练长度预算起步，固定输入的截断位置并保留目标内容。记录超过总预算且无法完整保留目标的样本及处理方式。记录各任务的截断率和保留的目标 token 数，尤其是 MeetingBank，在核实长输入影响时对所有比较方法使用同一个更长长度预算。发布数据版本、切分清单、随机种子、提示、训练和评分配置。当前阶段可用当期开发集，主评测的历史得分只供独立评测器，超参在两任务开发序列上确定。标定集在当前任务完成时用一次。记录各方法所有额外数据遍历和训练时间。

默认开发网格保留学习率 $\{5\cdot10^{-5},10^{-4},2\cdot10^{-4}\}$，候选半衰期 $\tau\in\{1,2,4\}$ 步，正则系数从 $\lambda\in\{0,10^{-4},10^{-3},10^{-2},10^{-1},1,10\}$ 开始，观察新任务拟合和保持之间的曲线。各臂在相同 AdamW 预算下比较，在开发集上从 1 或 3 遍训练中确定共同预算。锁定配置后报告实际的优化步数和有效目标 token 数。关键对比每个 TRACE 顺序预设 5 个配对种子，完整消融和跨架构复验各 3 个。逐顺序报告种子配对差值及 95% 区间，样本数以独立训练轨迹计。根据开发集上的配对方差说明可辨识的效应大小。

### 4.3 对比基线与机制消融

| 对比 | 实现与用途 |
| :--- | :--- |
| 冻结底座、SeqLoRA | 冻结底座在每个 $d$ 上评测。SeqLoRA 顺序更新一个共享低秩适配器。 |
| 单任务 LoRA、Joint LoRA | 各任务独立训练秩 $r$ 的适配器，给出当期可学性参照。联合训练访问所有任务训练数据，主设定匹配 $K$ 个任务方向的总秩预算。 |
| 同字典静态模型、SD-LoRA | 同字典静态模型绑住两个端点，保留相同空间更新和合并方式。SD-LoRA 的文本适配版跨投影共享任务幅度并冻结历史方向，明确采用论文描述的 Frobenius 归一化。 [SD-LoRA 论文](https://openreview.net/forum?id=5U1rlpX68A) · [发布实现](https://github.com/WuYichen-97/SD-Lora-CL/blob/main/backbone/lora.py#L181-L191) |
| O-LoRA、InfLoRA | O-LoRA 使用论文的平方重叠项，约束历史与新适配器的输入因子。InfLoRA 在循环核收集各步输入统计，按原 DualGPM 和投影规则冻结输入方向并训练输出因子。在相同因果 SFT 目标下实现。用仅首步统计和全步统计检验子空间假设。 [O-LoRA](https://aclanthology.org/2023.findings-emnlp.715/) · [InfLoRA](https://arxiv.org/abs/2404.00228) |
| 顺序 Loop Dropout | 主基线在 SeqLoRA 的共享适配器上使用原法的循环级随机屏蔽和逆存活率缩放。进一步做同字典对照，对静态字典的新增方向使用 Loop Dropout，历史方向照常应用。两种实现都执行每个主干循环，评测时所有步使用适配器。 [Loop Dropout](https://arxiv.org/html/2609.34218v3) · [参考实现](https://github.com/NUS-HPC-AI-Lab/loop-dropout) |
| 独立 Per-Step LoRA | 按步、按任务分配独立低秩因子，主对照各步秩总和为 $r$。另报每步秩皆为 $r$ 的容量对照。外推主规则沿用最后一个已训练步的增量，同时报告训练范围外增量取零的固定策略。 [逐步 LoRA](https://arxiv.org/abs/2410.20672) |
| ELLA、SPACE-LoRA | ELLA 是文本持续学习的近期对照。SPACE-LoRA 是使用历史 Fisher 保护输入方向的机制对照，按其空间保护规则在相同循环核采集输入统计。两者均将文本生成目标和投影预算对齐。 [ELLA](https://aclanthology.org/2026.eacl-long.84/) · [SPACE-LoRA](https://arxiv.org/html/2609.34453) |

**两项主对比。** 在相同低秩方向预算下比较静态与两基版本，同时用静态无正则和静态全量 Fisher 区分时间自由度与一般权重保护。固定两基形式，比较无正则、等步正则与完整 Fisher Gram。令 $Q=T^{-1}\sum_t\psi(t)\psi(t)^\top$，则 $\delta^\top Q\delta$ 是一个端点扰动在训练步上的平均平方。对 $T\ge2$，取

$$
G^{\rm uniform}_{i,\ell}=\frac{\operatorname{tr}(Q^{-1}G_{i,\ell})}{M}Q.
$$

该对照在步均方归一化的坐标中匹配每层的总惩罚强度，保留相同的历史参考和正则作用范围。可在同一坐标做等谱旋转对照，检验各向异性的方向信息。用 $G^{\rm step}_{i,\ell}=\sum_t\mathbb E\|g^{[i]}_{\ell,t}\|_F^2\psi(t)\psi(t)^\top$ 比较是否需要跨步相关项，并把它重标到相同的迹尺度。该消融在标定时给每个循环步单独放置零值探针，沿用相同的 $V_\ell$、抽样 token 和参考轨迹，以估计各 $g^{[i]}_{\ell,t}$ 的范数。

**作用范围与锚点。** 从同一个任务 A 的检查点分叉训练任务 B。可把一个静态检查点的两端设为相同值，以相同起点比较静态与两基更新。固定基、统计和优化设置，比较冻结与更新旧幅度、仅约束旧任务自己的方向与约束合并总增量。后一个对照用相同的 Gram 和参考时刻，仅更换对哪个权重位移施加正则。从第三阶段起比较各历史任务的原始参考与最近阶段参考，使用同一累计 Gram。用同一组开发 $\lambda$ 扫描画保留与可塑性曲线。

**时间形状。** 同样的两个幅度采用早晚分段常数作为形状对照，分界在训练前固定为 $\lfloor T/2\rfloor$，训练范围后延用晚段幅度。记录 $Q$ 的条件数和实测端点曲线，检验短训练深度是否导致稳态幅度难以辨识。在时间参数预算允许时，加入具有两个不同半衰期的三基 $\{1,q_{\tau_1},q_{\tau_2}\}$。逐秩幅度与以归一化步差为输入的收敛态基保留为扩展，需用相同任务协议重新测量成本与轨迹效应。

### 4.4 机制诊断

用标量递推复现可累积与可抵消的响应。合成 Transformer 使用固定参数量的两层共享循环核和键值查询序列，比较一跳查找与两跳组合两项任务。以固定生成种子构造相同长度的训练和评测输入，并加入两个任务循环响应相近的对照。Ouro 和 Huginn 复用真实任务上的输入谱和扰动诊断。

1. **共享核的输入秩。** 对同一旧任务的各步采集等数目的非 padding token，报告逐步输入谱和累积输入谱。用等总 token 数的首步、多步及随机采样对照控制样本数。画 95% 与 99% 能量有效秩、剩余子空间维度，并直接测 InfLoRA 约束下的当期拟合。零响应条件的实测代理是方向作用到旧激活的能量。
2. **逐步与跨步扰动。** 固定旧任务参考检查点和末步读出深度，让所有主干循环运行。比较单步、两步和静态扰动时匹配总注入能量 $\sum_{\ell,t}\|E_\ell(t)\|_F^2$，在旧任务的评测前缀上测输出 KL、隐藏漂移，以及对称 $\pm\varepsilon$ 的 NLL 曲率。用随机方向和学得的更新方向，扫扰动大小以识别局部范围。比较稠密与探针估计的 Gram，并检验完整 Gram 和逐步 Gram 对小扰动 KL 的相对排序预测。
3. **深度和可塑性。** 在固定空间方向的二维端点平面中，对相同旧任务 KL 预算画出静态直线与两基模型可达到的新任务损失下降。比较真实有限扰动与 §3.2 的局部预测。主模型固定训练检查点扫 $d$，开发序列额外做训练深度和评测深度的交叉试验。用冻结底座曲线、同阶段即时成绩和最终成绩判断退化来源。

### 4.5 持续学习、外推与成本指标

在训练至阶段 $k$ 后，以相同模型在任务 $i$、固定评测深度 $d$ 得到 $P_{k,i}(d)$。$P_{0,i}(d)$ 是冻结底座分数。主表对各任务的发布指标统一至 $[0,1]$，并给出原指标。报告

$$
A_K(d)=\frac1K\sum_{i=1}^K P_{K,i}(d),\qquad
\operatorname{BWT}(d)=\frac1{K-1}\sum_{i<K}\big(P_{K,i}(d)-P_{i,i}(d)\big).
$$

忘却量取 $-\operatorname{BWT}$。与 TRACE 论文数值直接比较时，同时给出以 $K$ 为分母的版本。可塑性同时看即时成绩 $P_{i,i}(d)$ 与习得增益 $P_{i,i}(d)-P_{i-1,i}(d)$。前向迁移按 $P_{i-1,i}(d)-P_{0,i}(d)$ 记录。所有差值使用相同样本。主表在主深度对冻结、习得前、习得后及最终检查点使用完整测试集。绘制各阶段和深度的额外曲线时，在所有检查点使用相同的每任务至多 256 条样本。Ouro 主深度是 $4,8$，Huginn 是 $8,32$。

以冻结底座在相同深度的变化作调整，报告

$$
\begin{aligned}
\Delta_{\rm depth}(d)
&=[A_K(d)-A_0(d)]-[A_K(T)-A_0(T)],\\
\Delta\operatorname{BWT}(d)&=\operatorname{BWT}(d)-\operatorname{BWT}(T),
\qquad A_0(d)=K^{-1}\sum_iP_{0,i}(d).
\end{aligned}
$$

同时展示原始深度曲线及模型之间的配对差值。重点检验两基能否在新任务习得接近时改善旧任务 BWT，以及 Fisher 正则相对等步正则的增益是否在较深评测点保留。分开报告输出 KL 和任务指标。若估计到的局部 KL 更小而任务表现没有提升，两种结果都进入主分析。

Ouro 的早停作为补充实验。在共同旧任务前缀上保持原门控参数，比较早停概率分布的 Jensen–Shannon 散度及平均退出步。若运行后端实际按门控提前终止，再测质量、执行步数和耗时。成本表在相同硬件、精度、提示长度和批大小下报告训练峰值显存、标定耗时、训练持久状态、部署权重与 KV 缓存字节数、预填充和解码速度。验证逐方向和折叠实现的 logits 一致性并给出数值容差。

## 5. 审稿人可能追问的证据

- **增益是否只是减小步长或更新范数？** 用同强度等步正则、静态加 Fisher、相同检查点的正则分叉及同等新任务性能下的旧任务对比回答。附上合并更新范数和开发集上的超参曲线。
- **Fisher 近似会不会压制对旧任务无影响的方向？** 空间取迹会让这些方向也受到惩罚。用早期阶段的精确小模型或稠密标定验证局部预测。如果时间信息有效但可塑性受限，可以对固定低秩输入子空间及其正交余量各估一个 Gram，评估方向精度与训练开销的取舍。
- **何处需要适配循环核？** 在 Huginn 用同总参数预算对比仅 Prelude/Coda、仅循环核和全位置。按在循环深度上实际共享的投影解释结果。
- **更深循环如何影响结论？** 给出冻结底座、同检查点外推和重新训练到该深度的对照。主张以观察到的固定深度任务保持和实际推理代价为准。

## 6. 推进节奏

- **原型与诊断。** 以小模型验证零初始化、折叠等价、探针 Gram、历史矩聚合和局部 KL。搭通 Ouro 固定步前向与两任务分叉，对照新任务习得、旧任务忘却和循环扰动。
- **主实验与复验。** 锁定开发配置，按两条 TRACE 顺序跑主要对比和消融，复验 Huginn 与 Standard CL，并记录真实部署成本。
- **论文成稿。** 根据数据确定三项机制假设的适用范围，给出端点调制何时有效、历史正则的独立增益与外推失效案例。

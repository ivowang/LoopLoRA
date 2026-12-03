# LoopLoRA: Continual Low-Rank Adaptation for Looped Models

> 当前实验采用[有序谱分段方案](docs/spectral-method.md)，在 Ouro-1.4B 上沿 TRACE 官方顺序 1 与 SD-LoRA 比较。参见[实验方案](docs/spectral-experiments.md)和[八任务正式结果](docs/results/spectral-trace-order1-seed11.md)。下文记录此前的双端点方案及其诊断。

> **研究定位**　研究预训练循环语言模型中的无回放持续适配。给定相同的共享循环核和低秩方向预算，循环步调制能否改善新任务学习与旧任务保持之间的权衡？训练深度以外是否仍有收益？

## 核心摘要（TL;DR）

LoopLoRA 为每项任务学习低秩方向，并以固定的两维衰减基调节各方向在循环步上的幅度。学习后续任务时，使用历史任务的跨步 Fisher 迹 Gram 约束**合并权重的总变化**，覆盖新增方向和旧方向幅度的调整。统计量在当期任务结束时估计，部署可以使用折叠后的稳态权重和一个额外的瞬态项。

核心问题是，在相近的新任务习得水平下，第一，循环步调制能否改善旧任务保持，第二，跨步 Fisher 相关项能否进一步改善这个权衡。在 Ouro 的同一训练检查点上，把增加推理循环作为独立的压力测试。首轮 TRACE 是一个任务顺序和一个配对种子下的结果。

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

**循环步适配。** Relaxed Recursive Transformers 和 Ekbote 等的 Loop LoRA 使用逐步独立的低秩更新。Ekbote 等的 Loop Matrix 学习各循环步对共享低秩成分的自由混合。若第 $t$ 行是 $\psi(t)^\top$，我们的混合表可以写为 $\Psi C$，时间维秩至多为 2。CoReLoop 也用学习的步标量调制共享 LoRA。Loop Dropout 在 Ouro 上用循环级随机屏蔽和缩放改善共享更新的跨步适配。LoopLoRA 暂作项目名，投稿命名需与文献中的 Loop LoRA 区分。 [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) · [Loop Matrix 和 Loop LoRA](https://arxiv.org/html/2610.40325#S3.SS3) · [CoReLoop](https://arxiv.org/html/2609.19818#A1.SS3) · [Loop Dropout](https://arxiv.org/html/2609.34218v3)

**持续学习和权重保护。** SD-LoRA 学习冻结的低秩方向及可更新的静态幅度。EWC-LoRA 在有效权重空间使用对角 Fisher，每阶段合并低秩增量并更新参考。HLoRA 也从合并参数空间定义 LoRA 正则。SPACE-LoRA 用历史有效权重 Fisher 选择需要保护的激活子空间，再投影新更新。递归模型已有在线 EWC 和包含时间交叉项的曲率近似。Ouro 的共享权重扰动与输出 KL 也已有跨步诊断。我们的待验证贡献是**在共享方向的持续学习中，使用跨步联合敏感度保护两个合并端点的历史参考**，并识别它在什么条件下改善保持–可塑性。 [SD-LoRA](https://openreview.net/forum?id=5U1rlpX68A) · [EWC-LoRA](https://arxiv.org/html/2602.17559#S3.SS2) · [HLoRA](https://aclanthology.org/2026.emnlp-main.1104/) · [SPACE-LoRA](https://arxiv.org/html/2609.34453#S4) · [递归持续学习](https://arxiv.org/html/2006.12109#A2.SS5) · [递归曲率近似](https://openreview.net/forum?id=HyMTkQZAb) · [Ouro 跨步扰动诊断](https://arxiv.org/abs/2610.41825)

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

$c_{\ell,j,E}$ 与 $c_{\ell,j,\infty}$ 是第 1 步和极限步的幅度。它们按任务、投影学习，历史方向冻结而幅度可更新。所有任务和评测深度使用同一个绝对步号公式和 $\tau$。绑定两个端点幅度给出同字典的静态子空间。在新的 $\tau$ 下继续训练一般会改变时间函数空间，保存的历史 Gram 只在原空间上定义。

学习新任务 $k$ 时暂用未归一化的 $B_{\ell,k}A_{\ell,k}$。初始化 $A$ 为随机低秩因子、$B=0$、两个端点幅度均为 1，初始函数沿用上一个模型，$B$ 可从任务梯度开始更新。任务结束时用 $\nu=\|BA\|_F$ 归一化方向，并把两个幅度同时乘 $\nu$。若 $\nu=0$，省略该零方向。因子分解和线性相关方向的系数可能有多种表示。正则定义在合并有效权重上，这次重标定严格保持函数和正则值。

**优化诊断与候选坐标。** 新分支在 $B=0$ 时的幅度梯度为零。固定方向后，两个端点分别收到以 $q_t$ 和 $1-q_t$ 加权的末步反传梯度。当前短训练配方让新幅度从 1 以 $10^{-4}$ 的学习率更新。在 63 步的默认 AdamW 设置下，每个新幅度的累计变化上界约为 0.00852，两个端点差值上界约为 0.01704。这个界针对重置优化器状态的新分支幅度，见方法审查记录。 [计算与适用范围](docs/method-review.md)

在 $T\ge 2$ 时，令 $\bar q_T$ 与 $\sigma_q$ 分别为训练步上 $q_t$ 的均值和标准差。候选坐标为 $u_t=(q_t-\bar q_T)/\sigma_q$，有效增量可等价写成

$$
\Delta W_\ell(t)=\bar Z_\ell+u_t U_\ell,\qquad
\bar Z_\ell=Z_{\ell,\infty}+\bar q_T R_\ell,\quad U_\ell=\sigma_q R_\ell,
\quad R_\ell=Z_{\ell,E}-Z_{\ell,\infty}.
$$

该坐标在训练步上满足 $\mathbb E_t u_t=0$、$\mathbb E_t u_t^2=1$，$U_\ell$ 的 Frobenius 范数就是步间调制的均方根。它保持函数族和同初始化函数，可在开发分叉中把均值幅度与残差幅度的优化尺度单独控制。当固定方向显示可塑性空间而现有训练留下很小的调制时，优先检验这个候选。换坐标时要同时变换历史参考和度量，保证已有二次型保持等价。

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

折叠在实数算术下是等式。现有评测器按步计算 $W_{\ell,\infty}x+q_tR_\ell x$，$R_\ell$ 以稠密矩阵存储，每次调用增加一次相应的矩阵乘法。对于已归一化的存储方向 $D_{\ell,j}=B_{\ell,j}A_{\ell,j}$，也可把 $R_\ell=\sum_j(c_{\ell,j,E}-c_{\ell,j,\infty})B_{\ell,j}A_{\ell,j}$ 写成拼接因子的精确乘积，秩至多 $\sum_jr_j$。每个目标投影的稠密残差开销为 $d_{\ell,\rm out}d_{\ell,\rm in}$ 个权重和乘加，因子表示的开销为 $(d_{\ell,\rm out}+d_{\ell,\rm in})\sum_jr_j$。后者随已学任务数增长，稠密表示给出固定上界。

在首轮八个任务、每任务秩 8 的设定下，Ouro 的 48 个 $2048\times2048$ 目标投影对应额外约 384 MiB 的 BF16 稠密残差。精确拼接因子的上界为 24 MiB，只计残差投影的乘加从每 token 每循环约 2.01 亿降至约 1,260 万。这是权重表示的解析开销。评测器的同时驻留权重、BF16 舍入误差、预填充与解码延迟另行测量。训练阶段保留历史低秩字典和系数。

### 2.3 以历史任务为锚的 Fisher 迹正则

**约束对象。** 任务 $i$ 结束时记合并端点为 $Z^{[i]}_{\ell,m}$。学习后续任务时令 $E^{[i]}_{\ell,m}=Z_{\ell,m}-Z^{[i]}_{\ell,m}$。这是当下模型相对于参考模型的总位移，包含历史幅度的改动以及任务 $i$ 之后新增的方向。每个历史任务以它刚学完时的模型为参考，避免将已累积的漂移重置到最近一轮。

**度量。** 在任务 $i$ 的标定集上取 teacher-forced 目标前缀 $u$，让 token $y$ 从参考模型的 $p_i(\cdot\mid u)$ 抽样。两个合并端点的 score 通过全深度 $T$ 的反传获得。

$$
S^{[i]}_{\ell,m}(u,y)=\nabla_{Z_{\ell,m}}\log p_i(y\mid u),
\qquad
G_{i,\ell,mn}=\mathbb E_{u\sim\mathcal C_i,\;y\sim p_i(\cdot\mid u)}
\big[\langle S^{[i]}_{\ell,m},S^{[i]}_{\ell,n}\rangle_F\big].
$$

这里 $\mathcal C_i$ 是标定集中有效目标 token 前缀的经验分布。若把每次投影调用临时视作独立权重，记其 score 为 $g^{[i]}_{\ell,t}$，则 $S^{[i]}_{\ell,m}=\sum_t\psi_m(t)g^{[i]}_{\ell,t}$。令 $\Gamma_{i,\ell,ts}=\mathbb E\langle g^{[i]}_{\ell,t},g^{[i]}_{\ell,s}\rangle_F$，$\Psi_{t,:}=\psi(t)^\top$，则 $G_{i,\ell}=\Psi^\top\Gamma_{i,\ell}\Psi$。这是沿空间维取迹后压缩到时间基的度量。$M=2$ 时每个任务、每个投影的原始 Gram 有 3 个独立数。该近似对投影内部的空间方向采用同一度量，方向上的精度需用实际 LoRA 方向验证。 [EWC](https://www.pnas.org/doi/10.1073/pnas.1611835114) · [递归网络的曲率近似](https://openreview.net/forum?id=HyMTkQZAb)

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

保存 $C_{\ell,m}$ 在冻结低秩字典里的系数即可。由于各 $G_{i,\ell}$ 半正定，$C_\ell$ 在端点索引上落在 $H_\ell$ 的值域。相差常数后，这等价于以 $H_\ell$ 加权的单个参考 $H_\ell^\dagger C_\ell$，伪逆在端点索引上作用。该参考是按任务快照构造的经验折中。用最近一次权重替换这些参考是单独的锚点对照。

低秩方向的内积可由 $\operatorname{tr}[(B_a^\top B_b)(A_b A_a^\top)]$ 得到。方向字典和历史矩系数随任务增长。当前实现重新计算所有有效方向的两两内积，单次正则求值的分支配对数为二次量级。缓存冻结块可以改变计算与内存权衡。 [Online EWC](https://proceedings.mlr.press/v80/schwarz18a.html) · [多锚点解释的局限](https://www.pnas.org/doi/10.1073/pnas.1717042115)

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

第一行来自模型 Fisher 的二阶展开。用 $|\operatorname{tr}(A)|\le\|A\|_*\le\sqrt{\operatorname{rank}(A)}\|A\|_F$ 和 $\operatorname{rank}(\mathbf S_\ell\mathbf E_\ell^\top)\le M$ 控制各投影的迹，再在投影间用 Cauchy–Schwarz 不等式。该界使用期望 Gram 和固定前缀下的局部扰动。有限抽样误差、自由生成的轨迹与任务得分各自需要测量。

**跨步项可以改变哪一种等能量扰动需要保护。** 考虑两个循环步、同一个空间方向，参考输出为 Bernoulli$(1/2)$。取两种参考轨迹，使 logit 的改变分别为 $v_1+v_2$ 和 $v_1-v_2$。它们的逐步 Fisher 对角都为 $(1/4,1/4)$，跨步元素分别为 $1/4$ 和 $-1/4$。同一个扰动 $(\epsilon,\epsilon)$ 在前一轨迹产生 $\log\cosh(\epsilon)$ 的精确 KL，在后一轨迹产生零 KL。逐步对角度量在两条轨迹上给出同一个值。

**空间取迹可能反转实际方向的排序。** 例如两个端点的 score 分别为 $2\xi e_1$ 和 $\xi e_2$，$\xi$ 是同一个零均值 Bernoulli score 因子，$e_1,e_2$ 是正交空间方向。迹 Gram 与 $\operatorname{diag}(4,1)$ 成比例，沿 $e_2$ 扰动的精确方向 Fisher 却与 $\operatorname{diag}(0,1)$ 成比例。这给出对实际低秩方向检验 KL 排序的理由。

### 3.2 时间调制何时增加局部可塑性

在一个固定方向的端点坐标中，令新任务局部梯度为 $g$，旧任务扰动度量为 $F\succ0$，例如旧输出 Fisher 的端点拉回加小的恒等项。固定同一预算 $v^\top Fv\le\epsilon^2$。把线性目标写到度量 $F$ 的白化坐标，应用 Cauchy–Schwarz 不等式。两基模型的最优首阶下降量为 $\epsilon\sqrt{g^\top F^{-1}g}$，静态模型限制 $v\in\operatorname{span}(\mathbf 1)$，得到 $\epsilon\,|g^\top\mathbf 1|/\sqrt{\mathbf 1^\top F\mathbf 1}$。前者至少同样大，严格增益的条件是 $F^{-1}g$ 有静态子空间之外的分量。这给出可测试的两任务干预。保持空间方向和旧任务扰动预算一致，比较可以达到的新任务下降量。

用 §2.1 的均值、残差坐标 $s,h$ 表示这一条件，平方的最优降幅之差除以 $\epsilon^2$ 等于

$$
g^\top F^{-1}g-\frac{g_s^2}{F_{ss}}
=\frac{(g_h-F_{hs}g_s/F_{ss})^2}{F_{hh}-F_{hs}^2/F_{ss}}.
$$

应测的是从静态方向的贡献中分离出的梯度 $g_h-F_{hs}g_s/F_{ss}$。直接在固定的实际 LoRA 方向上估计二维旧任务 Fisher，并用对称扰动验证这个预测。

标量递推可以展示固定旧任务读出时增加的可塑性。取 $h_t=a(x)h_{t-1}+s+b\,u_t$、$h_0=0$，旧任务取 $a(x)=1$，新任务取 $a(x)=0$。在深度 $T$，旧任务读出为 $Ts$，新任务读出为 $s+b\,u_T$。固定旧读出后，$b$ 仍能改变新任务读出。令两个任务都取 $a(x)=1$ 则得到负对照。

### 3.3 深度外推的条件性轨迹界

用 $d$ 表示超过训练深度的评测步数。对 $T\ge2$，令 $Q_T=T^{-1}\sum_{t=1}^T\psi(t)\psi(t)^\top$，把同一个历史参考下的端点位移记为 $E(t)=\sum_m\psi_m(t)E_m$，略去投影索引。矩阵 Cauchy–Schwarz 给出

$$
\|E(d)\|_F^2\le
\big(\psi(d)^\top Q_T^{-1}\psi(d)\big)
\frac{1}{T}\sum_{t=1}^T\|E(t)\|_F^2.
$$

在 $T=4,\tau=2$ 时，杠杆系数在第 8 步约为 6.17，极限约为 7.95。它描述固定基下的单步权重扰动。上节例子中，$d>T$ 时一般有 $\sum_{t=1}^d u_t\ne0$，旧任务在 $T$ 步的抵消会在额外循环后失效。若 $a(x)>1$，有界注入也可经状态递推被放大。

若参考与当前轨迹处于共同不变邻域，循环映射在状态上均匀 $\rho$-收缩（$\rho<1$），对权重在同一邻域内具备一致 Lipschitz 常数 $L_W$，且初始状态一致，则

$$
\sup_{d\ge1}\|h^{(d)}-h_{[i]}^{(d)}\|
\le \frac{L_W}{1-\rho}\sup_t\|\{W_\ell(t)-W_\ell^{[i]}(t)\}_{\ell=1}^L\|.
$$

上界的收缩假设需要独立证据。对 Ouro 的深度外推结论来自固定检查点和固定样本上的评测，早停另作补充。

## 4. 模型选型与实验蓝图（Model Selection & Experimental Plan）

### 4.1 模型、循环深度和输出

| 角色 | 检查点 | 适配深度 $T$ | 固定评测深度 $d$ |
| :--- | :--- | :---: | :--- |
| 主实验 | [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) 基础版 | $4$ | $2,4,6,8$ |

- **Ouro。** 固定模型修订版，同步设置模型的实际循环数与缓存所读的 `total_ut_steps`，记录真实循环核调用次数。各环节都显式从末步读取 logits。SFT 在外部计算移位后的真实目标 token 交叉熵，Fisher 标定使用从参考分布抽样的 token，主评测用末步模型生成并按任务评分。发布代码在传入标签时会优先使用门控加权 logits，单独设置读出步参数也只会选择已计算的状态。开跑前用小样本校验全深度梯度及有缓存、无缓存的推理输出。Ouro 论文中基础版在第 4 步以后随任务出现退化，故保留冻结模型的完整深度曲线。 [Ouro 论文 §5.3](https://arxiv.org/html/2510.25741v1#S5.SS3) · [固定版本模型实现](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/modeling_ouro.py#L762)
- **对齐训练。** 在同一底座上冻结相同部分，仅适配循环核 Q/V。主对照匹配每项任务的低秩方向预算 $r=8$、数据顺序、目标 token mask、优化步数和调参次数，报告端点标量及历史统计的额外成本。原方法有专属秩或特定参数更新规则时，保留规则并列出实际可训练参数、训练态总占用和部署开销。不同训练深度固定训练 token 与优化步数，单列循环 FLOPs 和时间。截断 BPTT 作为额外消融，标定仍用全 BPTT。

### 4.2 数据与执行矩阵

| 实验 | 任务序列和规模 | 主要比较 |
| :--- | :--- | :--- |
| 两任务开发与机制诊断 | SNLI → TREC-coarse。每任务固定 512 条训练样本、128 条独立标定样本，从训练源确定性抽取。开发评分使用独立的 256 条样本。 | 先干预已有 $T=4$ 检查点的步曲线，再从同一任务 A 参考分叉。按 §4.3 对齐度量，在相近的新任务习得下比较旧任务保持。 |
| TRACE 首轮主实验 | 官方顺序 1、配对种子 11。每任务从训练源预留 128 条标定样本，再选至多 1,000 条训练样本。 | 在同一 Ouro 底座上比较完整 LoopLoRA、SD-LoRA、O-LoRA 和 InfLoRA。冻结底座提供各深度的共同参照。 |

TRACE 首轮使用 C-STANCE → FOMC → MeetingBank → Py150 → ScienceQA → NumGLUE-cm → NumGLUE-ds → 20Minuten。按官方任务模板与脚本计算 Accuracy、ROUGE-L、代码编辑相似度和 SARI，采用无数据回放的持续学习协议。报告本文使用的受限训练集大小。分类机制诊断的两项数据在上述主套件以外。 [TRACE 原稿及顺序](https://arxiv.org/html/2310.06762) · [TRACE 脚本与数据](https://github.com/BeyonderXX/TRACE) · [O-LoRA 的序列](https://aclanthology.org/2023.findings-emnlp.715.pdf#page=13) · [SNLI](https://nlp.stanford.edu/projects/snli/) · [TREC](https://cogcomp.seas.upenn.edu/Data/QA/QC/)

固定 tokenizer、最大输入及生成长度、解码策略和评分脚本。主实验采用 2,048 token 的总训练长度预算，固定输入的截断位置并保留目标内容。记录超过总预算且无法完整保留目标的样本及处理方式。记录各任务的截断率和保留的目标 token 数，尤其是 MeetingBank，在核实长输入影响时对所有比较方法使用同一个更长长度预算。发布数据版本、切分清单、随机种子、提示、训练和评分配置。当前阶段可用当期开发集，主评测的历史得分只供独立评测器。LoopLoRA 在学习当前任务后标定 Fisher。InfLoRA 在学习当前任务前后各遍历一次同一标定集。记录各方法所有额外数据遍历和训练时间。

开发集用于选择学习率、半衰期和正则系数。已有 TRACE 队列使用 1 遍训练和 $10^{-4}$ 的共同学习率，O-LoRA 使用发布短序列的正则系数。这是一组固定训练配方，SD-LoRA 的共享零初始化幅度和其他方法的有效优化尺度可以不同。比较经过调优的方法时，各方法使用同一数量的开发试验。报告实际优化步数、有效目标 token 数和可训练参数量。

早期观察包括 C-STANCE 和 FOMC 的部分 TRACE 测试成绩，暂停的日志还含后续若干测试评测。现有结果按已接触测试集的探索性轨迹记录。方法和超参选择使用独立开发样本。开发选择时排除与官方 ScienceQA 测试提示在规范化后相同的开发记录。原官方测试清单保留。 [数据与评测审查](docs/method-review.md)

### 4.3 对比基线与机制消融

| 对比 | 实现与用途 |
| :--- | :--- |
| 冻结底座、SeqLoRA | 冻结底座在每个 $d$ 上评测。SeqLoRA 顺序更新一个共享低秩适配器。 |
| 单任务 LoRA、Joint LoRA | 各任务独立训练秩 $r$ 的适配器，给出当期可学性参照。联合训练访问所有任务训练数据，主设定匹配 $K$ 个任务方向的总秩预算。 |
| SD-LoRA | Ouro 文本适配版采用论文的方向 Frobenius 归一化。每任务在所有 Q/V 投影共享一个幅度，学习当前方向和新旧幅度，固定历史方向。初始化当前方向为非零，初始幅度为零以保留上一阶段的权重。 [SD-LoRA 论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/92f43b1d33fae4aa1958f75317f0cec1-Paper-Conference.pdf#page=3) |
| O-LoRA | 冻结旧任务的两个低秩因子，新增一支 LoRA。采用作者发布实现的输入因子重叠逐元素 L1 惩罚，首轮取短序列配方 $\lambda_1=0.5$、$\lambda_2=0$。保留发布实现的 LoRA $\alpha=32$ 和输入 dropout 0.1。 [O-LoRA 论文](https://aclanthology.org/2023.findings-emnlp.715/) · [发布实现](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/uie_trainer_lora.py#L81-L98) · [适配器配置](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/run_uie_lora.py#L361-L364) |
| InfLoRA | Ouro 文本适配版在共享 Q/V 收集每个循环步的非 padding 输入，把当期激活投影到 DualGPM 的可用空间后取主方向。固定输入因子，仅训练输出因子，阶段结束时合并权重并更新子空间。保护阈值从 0.95 开始，按任务顺序递增。 [InfLoRA 论文](https://arxiv.org/html/2404.00228) |
| 同字典静态模型、两基等步正则 | 静态模型绑住两个端点。等步正则保留两端点并在可比较的尺度上匹配正则强度。 |
| 顺序 Loop Dropout | 在 SeqLoRA 的共享适配器上使用循环级随机屏蔽和逆存活率缩放。额外的同字典对照只屏蔽静态字典的新增方向。两种实现都执行每个主干循环，评测时所有步使用适配器。 [Loop Dropout](https://arxiv.org/html/2609.34218v3) · [参考实现](https://github.com/NUS-HPC-AI-Lab/loop-dropout) |
| 独立 Per-Step LoRA | 按步、按任务分配独立低秩因子，主对照各步秩总和为 $r$。另报每步秩皆为 $r$ 的容量对照。外推主规则沿用最后一个已训练步的增量，同时报告训练范围外增量取零的固定策略。 [逐步 LoRA](https://arxiv.org/abs/2410.20672) |
| ELLA、SPACE-LoRA | ELLA 是文本持续学习的近期对照。SPACE-LoRA 是使用历史 Fisher 保护输入方向的机制对照，按其空间保护规则在相同循环核采集输入统计。两者均将文本生成目标和投影预算对齐。 [ELLA](https://aclanthology.org/2026.eacl-long.84/) · [SPACE-LoRA](https://arxiv.org/html/2609.34453) |

如需比较静态有效权重正则的算法整体性能，应在同一 Ouro 目标投影上忠实移植 EWC-LoRA 的逐阶段合并、最近参考和空间对角 Fisher。现有静态 Fisher 控制用的是 LoopLoRA 的空间迹度量。首轮 TRACE 队列保持上述四组。 [EWC-LoRA](https://arxiv.org/html/2602.17559#S3.SS2)

**机制分叉。** 使用一个绑定两个端点的任务 A 检查点。各臂从相同的 A 模型出发，使用同样的 B 任务训练数据、初始化、方向预算、优化步数和标定随机抽样。对 A 的同一批逐步探针梯度先计算 $\hat\Gamma$，再生成全部度量。令 $Q=T^{-1}\Psi^\top\Psi$，$m(G)=\operatorname{tr}(Q^{-1}G)$。在每个投影上构造

$$
\begin{aligned}
G_{\rm full}&=\Psi^\top\hat\Gamma\Psi,\\
G_{\rm uniform}&=\frac{m(G_{\rm full})}{M}\,Q,\\
D_0&=\Psi^\top\operatorname{diag}(\hat\Gamma)\Psi,\qquad
G_{\rm step}=\frac{m(G_{\rm full})}{m(D_0)}D_0.
\end{aligned}
$$

若逐步梯度全为零，则各度量在该层都为零。迹匹配使平均训练步扰动尺度上的总惩罚强度相同。静态臂绑定端点并使用同一个二端点度量的限制 $G^{\rm static}=\mathbf 1^\top G\mathbf 1$。仓库当前的静态等步入口在一维空间内做等步化，该运算是恒等映射。以下分叉需使用上述同一二维度量。

自由度分叉在同一个中心坐标中进行。静态与两基臂共享低秩方向和均值幅度的初始化、优化规则、学习率、更新时钟和梯度裁剪。静态臂的残差幅度固定为零，两基臂开放该幅度并预先固定其优化设置。残差的裁剪独立于共同参数组，同时记录两个组的裁剪比例。当前端点坐标配方作为独立的优化对照。

| 对照 | 可以识别的效应 |
| :--- | :--- |
| 静态等步与两基等步 | 在共同的等步度量下增加时间自由度。 |
| 两基等步与两基完整 | 在同一时间函数族内增加数据驱动的时间度量。 |
| 两基逐步与两基完整 | 在同一参考、随机抽样和迹尺度下加入跨步相关项。 |

可加入静态完整构成二维对照，估计时间自由度与度量的交互。沿同一开发 $\lambda$ 网格观察 A 的最终保持与 B 的习得曲线，优先报告在 B 的习得相近时的差异。若两臂的习得范围分离，则报告两条曲线及其实际点位。

**作用范围与锚点。** 从同一个任务 A 的检查点分叉训练任务 B。可把一个静态检查点的两端设为相同值，以相同起点比较静态与两基更新。固定基、统计和优化设置，比较冻结与更新旧幅度、仅约束旧任务自己的方向与约束合并总增量。后一个对照用相同的 Gram 和参考时刻，仅更换对哪个权重位移施加正则。从第三阶段起比较各历史任务的原始参考与最近阶段参考，使用同一累计 Gram。用同一组开发 $\lambda$ 扫描画保留与可塑性曲线。

**时间形状。** 若两基分叉给出可重复的收益，再用相同低秩字典和相同的幅度参数预算对照预先固定分界的早晚两段常数。需要区分自由步系数时，可用同字典的自由系数表作为训练深度内的对照，报告额外幅度参数并预先固定训练范围外沿用末步幅度的规则。 [Loop Matrix](https://arxiv.org/html/2610.40325#S3.SS3)

### 4.4 机制诊断

1. **同一检查点对步曲线的依赖。** 在固定 $d$ 和同一组开发提示上，将原 $q_t$ 分别替换为 $\bar q_d$ 和预定的反序 $q_{d+1-t}$。均值替换保留各步权重增量之和，反序还保留系数的多重集合。采用相同的精度和两个投影的运算顺序，只替换残差标量。测 teacher-forced 输出 KL、新旧任务分数、逐层步均方根和激活加权的残差响应。该诊断衡量现有检查点对步曲线的依赖，训练收益由同参考分叉测量。
2. **Fisher 的方向精度。** 在共同的旧任务参考与预先选定的 LoRA 方向上，用等步均方权重扰动进行 $\pm\varepsilon$ 对称测量，记录 KL 曲率及其与完整、逐步、等步度量的排序一致性。沿一次已训练的多投影总增量做联合扰动，检验投影间的抵消或强化。按方向检查小扰动区间。重复少量预设的探针抽样，区分抽样方差与空间取迹带来的方向偏差。精确方向 Fisher 用于开发诊断。
3. **训练收益与外推。** 运行 §4.3 的同参考开发分叉，报告达到相近 B 习得时的 A 任务保持。若 §3.2 的局部梯度显示额外可塑性而实际训练的残差作用很弱，再比较 §2.1 的等价坐标和单独的残差学习率。固定所有训练检查点后，在 $d>T$ 时对比原衰减与从 $q_T$ 起保持常数，两者在训练范围内相同。

标量递推提供已知效应的正负对照。若进一步研究输入子空间，使用相同非 padding token 数比较单步与多步输入谱，分别解释 InfLoRA 的激活保护和 O-LoRA 的因子正交。

### 4.5 持续学习、外推与成本指标

在训练至阶段 $k$ 后，以相同模型在任务 $i$、固定评测深度 $d$ 得到 $P_{k,i}(d)$。$P_{0,i}(d)$ 是冻结底座分数。主表对各任务的发布指标统一至 $[0,1]$，并给出原指标。报告

$$
A_K(d)=\frac1K\sum_{i=1}^K P_{K,i}(d),\qquad
\operatorname{BWT}(d)=\frac1{K-1}\sum_{i<K}\big(P_{K,i}(d)-P_{i,i}(d)\big).
$$

忘却量取 $-\operatorname{BWT}$。与 TRACE 论文数值直接比较时，同时给出以 $K$ 为分母的版本。可塑性同时看即时成绩 $P_{i,i}(d)$ 与习得增益 $P_{i,i}(d)-P_{i-1,i}(d)$。前向迁移按 $P_{i-1,i}(d)-P_{0,i}(d)$ 记录。所有差值使用相同样本。深度 $4,8$ 对冻结、习得前、习得后及最终检查点使用完整测试集。绘制各阶段和深度的额外曲线时，在所有检查点使用相同的每任务至多 256 条样本。

以冻结底座在相同深度的变化作调整，报告

$$
\begin{aligned}
\Delta_{\rm depth}(d)
&=[A_K(d)-A_0(d)]-[A_K(T)-A_0(T)],\\
\Delta\operatorname{BWT}(d)&=\operatorname{BWT}(d)-\operatorname{BWT}(T),
\qquad A_0(d)=K^{-1}\sum_iP_{0,i}(d).
\end{aligned}
$$

同时展示各任务的即时分数、最终分数、原始深度曲线和模型之间的配对差值。低习得也可能给出较小的遗忘值，因此将 $A_K$ 与 BWT 联合解释。计算 $\Delta_{\rm depth}$ 和 $\Delta\operatorname{BWT}$ 时，$d=2,6$ 均使用深度 4 的相同配对面板，$d=4,8$ 使用完整测试集。固定顺序和种子的首轮报告配对点估计。若另算测试样本的不确定性，先保存逐样本预测，并按重复的提示聚类，此区间以同一次训练为条件。独立训练轨迹间的不确定性需要额外轨迹。

Ouro 的早停作为补充实验。在共同旧任务前缀上保持原门控参数，比较早停概率分布的 Jensen–Shannon 散度及平均退出步。若运行后端实际按门控提前终止，再测质量、执行步数和耗时。成本表在相同硬件、精度、提示长度和批大小下报告训练峰值显存、标定耗时、训练持久状态、部署权重与 KV 缓存字节数、预填充和解码速度。验证逐方向和折叠实现的 logits 一致性并给出数值容差。

## 5. 证据与结论范围

- **时间调制的贡献。** 同检查点均值和反序替换显示步曲线有行为效应，再用共同参考的等步分叉验证两基训练能否在接近的新任务习得下改善旧任务保持。
- **跨步正则的贡献。** 由两基完整与两基逐步的配对结果给出。若两条保持–可塑性曲线接近，则报告跨步项在当前条件下的观测差异。时间加权的整体效应用完整或逐步度量与等步或无正则的比较衡量，同样对齐新任务习得。
- **首轮整体表现。** Ouro 固定顺序和种子的四组对照用于比较完整方法。结合固定检查点外推报告深度效应和实际开销。当前计划和限制作单独的审查记录。 [方法审查记录](docs/method-review.md)

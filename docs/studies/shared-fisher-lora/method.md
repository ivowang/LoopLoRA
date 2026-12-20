# 两种 Fisher 基线的定义与推导

Final Fisher 在原生末轮标定。Multi-depth Fisher 在第 2 轮至末轮等权标定，不含第 1 轮。两者在 [TRACE 和 CRG](../../README.md#主结果与阶段矩阵) 上均比较每任务秩 8 的配置，Multi-depth Fisher 另设秩 32 的容量对照。各方法的[归档标识](../../README.md#实验名称与归档标识)与历史记录一致。

每个训练阶段在冻结底座的循环核 Q/V 投影上增加一组普通 LoRA 因子。任务 $i$ 的增量 $D_{i,\ell}=B_{i,\ell}A_{i,\ell}$ 在底座的所有原生轮次复用。历史增量冻结。第 $k$ 阶段优化当前分支，各轮的有效权重为 $W_{k,\ell}=W_{0,\ell}+\sum_{i\le k}D_{i,\ell}$。用标准 LoRA 的零输出初始化，直接以 $A,B$ 参数化每轮实际施加的矩阵。

TRACE 与 CRG 的任务交叉熵和推理解码均使用原生末轮。下表将每批六次探针观测按读出轮次列出。对于第 $d$ 轮的单次观测，两种基线均对第 1 至 $d$ 轮的共享权重完整求导。

| 底座 | 原生轮数 | 循环核 Q/V 投影数 | Final Fisher | Multi-depth Fisher |
| --- | ---: | ---: | --- | --- |
| Ouro-1.4B | 4 | 48 | 4、4、4、4、4、4 | 2、2、3、3、4、4 |
| Inkling 2 Mini Base | 3 | 24 | 3、3、3、3、3、3 | 2、2、2、3、3、3 |

## 预测与细化的保留

设 $x$ 为固定前缀，$p_{\theta,d}(y\mid x)$ 为第 $d$ 轮的词表分布。下文省略 $x$。从固定的、与参数无关的正权重 $\pi$ 抽取一个深度，再从该深度抽一个 token，定义

$$
q_\theta(d,y)=\pi_d p_{\theta,d}(y)
=m_\theta(y)\rho_\theta(d\mid y),\qquad
m_\theta(y)=\sum_d\pi_dp_{\theta,d}(y).
$$

模型在推理时始终执行原生轮数。这里的深度分布仅规定如何比较多个读出。每次抽样只有一对 $(d,y)$，没有引入动态退出或跨轮 token 转移模型。

### 命题 1 的证明

对两个阶段 $i,k$，先用左侧因式分解展开对数比。$\pi_d$ 抵消，所以联合 KL 等于按 $\pi$ 平均的单读出 KL。再用右侧因式分解，把联合对数比分成边缘和条件两项。

$$
\begin{aligned}
J_{i,k}&=\sum_{d,y}q_i(d,y)\log\frac{q_i(d,y)}{q_k(d,y)}
=\sum_d\pi_d\,\mathrm{KL}(p_{i,d}\Vert p_{k,d})\\
&=\sum_y m_i(y)\log\frac{m_i(y)}{m_k(y)}
+\sum_y m_i(y)\sum_d\rho_i(d\mid y)\log\frac{\rho_i(d\mid y)}{\rho_k(d\mid y)}
=M_{i,k}+R_{i,k}.
\end{aligned}
$$

平均预测的漂移 $M$ 可以在深度间互相抵消。细化漂移 $R$ 为零，当且仅当对 $m_i$ 支持集内的每个候选 token，两阶段的深度后验一致。正概率下，这等价于对所有 $d,e$ 保留 $\log p_e(y)-\log p_d(y)$。两阶段同时重命名深度不会改变 $R$，因此它无法区分递增和递减的深度顺序，也不判断深层是否更准确。

两个边界情形有助于解读测量。若所有新读出的预测都相同，$\rho_k=\pi$，于是 $R_{i,k}=I_i(d;y\mid x)=\sum_d\pi_d\mathrm{KL}(p_{i,d}\Vert m_i)$。若旧读出也完全相同，则 $R=0$ 即使平均预测已改变。实验同时报告锚点和后续模型各自的深度互信息。

### 命题 2 的证明

假设词表有限、概率为正且参数邻域中模型二阶可微。以 $\theta_i$ 为锚点，对 $J(\delta)=\mathrm{KL}(q_i\Vert q_{\theta_i+\delta})$ 求导。归一化条件 $\sum_{d,y} q_\theta(d,y)=1$ 给出零阶和一阶项均为零，二阶项由下式给定。

$$
\nabla^2J(0)=-\mathbb E_{q_i}\nabla^2\log q_i
=\mathbb E_{q_i}\!\left[\nabla\log q_i\,\nabla\log q_i^\top\right]=F_i^q.
$$

$\pi$ 固定，故联合分数为 $g_d(y)=\nabla\log p_{i,d}(y)$。条件均值 $\bar g(y)=\sum_d\rho_i(d\mid y)g_d(y)=\nabla\log m_i(y)$，条件残差 $g_d-\bar g=\nabla\log\rho_i(d\mid y)$。交叉项的条件均值为零。由条件二阶矩分解和加权方差恒等式，

$$
\begin{aligned}
F_i^q&=\sum_d\pi_d F_i^{(d)}
=F_i^{\rm pred}+F_i^{\rm ref},\\
F_i^{\rm pred}&=\mathbb E_{m_i}\bar g\bar g^\top,\\
F_i^{\rm ref}
&=\mathbb E_{m_i}\sum_d\rho_i(d\mid y)(g_d-\bar g)(g_d-\bar g)^\top\\
&=\mathbb E_{m_i}\sum_{d<e}\rho_i(d\mid y)\rho_i(e\mid y)(g_e-g_d)(g_e-g_d)^\top.
\end{aligned}
$$

两项均半正定，分别是 $M$ 与 $R$ 在锚点的局部曲率。$g_e-g_d$ 使用同一个候选 token。实际标定直接估计等号左侧的深度平均，因此可对每个读出独立抽样，无需显式配对 token 或计算后验。只对 $m$ 抽样并求其 Fisher 会丢失第二项。只用末轮求 Fisher 可通过共享参数影响中间行为，但对单元素读出集有 $F^{\rm ref}=0$。

### 从展开的循环核到共享投影

令 $h_t=f_t(h_{t-1};W_t,x)$，允许每次调用有额外的固定输入，读出包含底座的后处理层。设 $A_t=\partial h_t/\partial h_{t-1}$，$B_t=\partial h_t/\partial\,\mathrm{vec}(W_t)$，$u_d=\nabla_{h_d}\log p_{i,d}(y)$。这里 $A_t,B_t$ 为局部雅可比，与 LoRA 因子无关。展开后将每个 $W_t$ 绑定到同一 $W$，则

$$
g_d^W=\sum_{t\le d}B_t^\top A_{t+1}^\top\cdots A_d^\top u_d,\qquad
F^W=J_\phi^\top F^{\rm unrolled} J_\phi,\qquad \phi(W)=(W,\ldots,W).
$$

当 $t=d$ 时雅可比连乘为空积。记第 $t$ 次使用对第 $d$ 个读出分数的矩阵梯度为 $G_t^{(d)}$。$G^{(d)}=\sum_{t\le d}G_t^{(d)}$，从而

$$
(G^{(d)})^\top G^{(d)}=\sum_{t,s\le d}(G_t^{(d)})^\top G_s^{(d)}.
$$

其中 $t\ne s$ 的项来自权重绑定。跨读出的对数概率比项来自条件协方差，这两种效应在推导中有各自的来源。雅可比乘积可放大或削弱扰动，公式本身没有给出遗忘随深度单调变化的结论。

### 从完整 Fisher 到实现中的摘要

固定一个共享投影，令 $\bar G=\sum_d\rho_i(d\mid y)G^{(d)}(y)$。把该投影的完整 Fisher 块按输出维求部分迹，即逐行提取输入坐标块并相加。部分迹是线性算子，故

$$
F_{\rm in}=\mathbb E_{x,y\sim m_i}\!\left[
\bar G^\top\bar G+\sum_{d<e}\rho_i(d\mid y)\rho_i(e\mid y)
(G^{(e)}-G^{(d)})^\top(G^{(e)}-G^{(d)})\right].
$$

上式先取标定前缀 $x$，再取 $y\sim m_i(\cdot\mid x)$。对共享权重位移 $E$，实现使用 $\|EC\|_F^2=\mathrm{tr}(E^\top E CC^\top)$。它共享输入方向度量，忽略不同输出坐标和不同投影之间的协方差，再用 $CC^\top$ 压缩 $F_{\rm in}$。完整联合 KL 具有上述局部二阶展开，有限探针和截秩后的训练目标只提供近似。对新任务仍只优化末轮交叉熵与这一个历史正则，无额外的中间监督或显式后验损失。

[论文 §3](../../../paper.md#3-两种-fisher-基线) · [全词表漂移实验的计算与统计口径](../../../experiments/refinement-drift-seed11/README.md) · [56 条训练轨迹的测量结果](../../README.md#各阶段的漂移) · [Inkling 同结构对照](../../../experiments/inkling-fisher-ablation-seed11/report/overview.md#旧任务的漂移) · [六个顺序基线的逐项比较](../../../experiments/refinement-drift-seed11/report/baselines.md)

## 标定与摘要压缩

任务 $i$ 结束后，用至多 128 条当前任务样本标定其阶段模型。在每个选定读出深度 $d$，对有效答案位置使用真实前缀，并从该深度的模型分布独立抽样 token。对每个 Q/V 有效共享权重，模型分数的梯度由该权重在前 $d$ 轮的使用共同产生。共用权重的链式法则给出 $G^{(d)}=\sum_{t\le d}G_t^{(d)}$。混合各选定读出的目标是约束历史模型在这些深度上的局部分布变化。

在同一投影的每次调用加同一个零值探针 $HM$。在一次标定观察内共享随机符号矩阵 $H$，由 $M$ 的梯度直接得到 $H^\top G^{(d)}$。累积其行的二阶统计，在共享输入空间内保留秩至多 24 的摘要 $C_{i,\ell}$。每批用宽度 8 的探针，按全部读出的有效目标 token 数和探针宽度归一化。所有读出先在完整的共享计算图上求梯度，然后把同一标定批的观察交给摘要压缩。这个输入侧近似保留共享权重的敏感方向。

设宽度为 $p$，则 $\mathbb E[HH^\top]=pI$，所以 $\mathbb E[(H^\top G)^\top(H^\top G)]/p=G^\top G$。$C_{i,\ell} C_{i,\ell}^\top$ 是该输入侧二阶矩的低秩近似。惩罚对权重输出维使用同一输入度量，并逐投影求和。完整的向量化 Fisher 还描述输出维和不同投影之间的相关性。

实现中对一个标定批中抽样 token 的对数概率求和。给定真实前缀后，各位置的抽样独立，分数梯度的条件期望为零，因此批内梯度和的二阶矩在期望上等于各位置二阶矩之和。

摘要在累积行数达到两倍预算时压缩。对短行矩阵的左 Gram 矩阵做特征分解，取最大的 $q$ 个方向并投影回输入坐标。这个算子作用于 Fisher 的行摘要，LoRA 的训练、保存与合并都直接使用普通的 $A,B$。

## 历史正则与推理

任务 $k$ 对历史锚点 $i$ 的有效权重位移为 $E_{i,k,\ell}=W_{k,\ell}-W_{i,\ell}=\sum_{i<j\le k}B_{j,\ell}A_{j,\ell}$。目标为

$$
\mathcal L_k=\mathrm{CE}_{D}+
\frac{\lambda}{k-1}\sum_{i<k}\sum_\ell\lVert E_{i,k,\ell}C_{i,\ell}\rVert_F^2.
$$

首阶段只优化 $\mathrm{CE}_{D}$。上式用于 $k>1$，历史系数 $\lambda=0.1$。标定结束后保存对应任务的因子和摘要。部署阶段把全部已学增量合入一个共享 Q/V 权重版本，vLLM 按底座的原生轮数生成。推理路径由普通低秩乘积及静态权重合并定义。

共享权重的单深度 Fisher 已依链式法则包含该读出下的跨轮相关性。多深度标定将各读出分别求得的二阶统计混合。两个底座均在秩 8 下保持逐任务分支和末轮监督。无 Fisher 对照跳过标定和历史正则。其余三组的观测数、摘要秩和探针宽度相同，标定时执行的循环次数随读出而变化。

| 底座 | Multi-depth Fisher | Final Fisher | 额外读出对照 |
| --- | --- | --- | --- |
| Ouro | 第 2、3、4 轮各 2 次 | 第 4 轮 6 次 | 第 2、4 轮各 3 次 |
| Inkling | 第 2、3 轮各 3 次 | 第 3 轮 6 次 | 第 2 轮 6 次 |

Final Fisher 保留末轮预测经过早期调用的梯度。Final Local 仅取末次调用自身的梯度。不同配置的漂移都在同一底座的相同读出集合上测量，测量集合包括第 2 轮至末轮。

[两个底座的消融结果](../../../paper.md#表-2-两个底座上秩-8-的-fisher-标定读出) · [Inkling 消融复现](../../../experiments/inkling-fisher-ablation-seed11/README.md) · [两套 TRACE 与 Inkling CRG 复现](../../../experiments/trace-native-ce-seed11/README.md) · [Ouro CRG 复现](../../../experiments/trace-crg-shared-fisher-seed11/README.md#复现)

## 循环求导路径与保留目标

[三组秩 8 机制对照](../../../experiments/fisher-paths-seed11/README.md)固定末轮监督和任务训练过程，改变标定时的参数使用范围或观测分布。对于相邻两个读出，同一个候选 token 的分数差满足

$$
G^{(d+1)}-G^{(d)}
=G_{d+1}^{(d+1)}+\sum_{t\le d}\left(G_t^{(d+1)}-G_t^{(d)}\right).
$$

第一项对应新增的权重调用，求和项来自已有调用对两次读出的贡献差异。Final Local 和 Multi-depth Local 分别在末轮标定与多读出标定中仅取各读出自身调用的梯度。Prediction-only 仍按完整图求导，使用条件均值分数的二阶矩。三者均在完整的原生循环图上测量后续预测漂移与细化漂移。 [论文 §4.10](../../../paper.md#410-循环梯度与预测保留的消融) · [四组设置的配对比较和阶段矩阵](../../../experiments/fisher-paths-seed11/report/overview.md)

在同一首任务权重上，设两种标定得到的输入侧度量为 $H_a,H_b$。用 $\mathrm{tr}(H_a)/\mathrm{tr}(H_b)$ 比较保留的尺度，用 $\langle H_a,H_b\rangle_F/(\|H_a\|_F\|H_b\|_F)$ 比较二次型方向。训练采用同一正则系数 $\lambda$，未将两个度量调整到相同的迹。 [计算细节](../../../experiments/fisher-paths-seed11/README.md#首任务摘要的尺度与方向)

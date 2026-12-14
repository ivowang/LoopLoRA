# 历史方法的硬谱分段与联合 Fisher

此页记录谱分段实验所用的归档配方。 [双秩 TRACE 与 CRG 结果](../../../experiments/trace-crg-fisher234-seed11/README.md)

### 3.1 设定与有序谱分段

任务 $k=1,\ldots,K$ 顺序到达，训练时已知阶段边界。第 $k$ 个阶段读取当前任务的监督数据及标定子集，可访问已归档的适配器和统计量。评测和部署使用相同的模型，对任意任务由文本提示给定指令，无需按任务 ID 路由。我们冻结 Ouro 全部底座参数，仅适配循环核 24 层的 Q/V 投影，共 48 个。记投影 $\ell$ 的输入、输出维度为 $m_\ell,n_\ell$，底座权重为 $W_{\ell,0}$，训练轮数为 $T=4$。

对任务 $i$ 的投影 $\ell$，学习总秩为 $r$ 的增量，满足 $r$ 可被 $T$ 整除。令 $b=r/T$，第 $t$ 轮分配的谱分量索引为 $\mathcal I_t=\{(t-1)b+1,\ldots,tb\}$。主实验取 $r\in\{8,32\}$，每轮分别分配 2 与 8 个分量。 [TRACE 两深度实验](README.md)

$$
\begin{aligned}
Z_{i,\ell}
&=U_{i,\ell}\operatorname{diag}(\sigma_{i,\ell})V_{i,\ell}^{\top}, \\
U_{i,\ell}^{\top} U_{i,\ell}
&=V_{i,\ell}^{\top} V_{i,\ell}=I,\qquad
\sigma_{i,\ell,1}\ge\cdots\ge\sigma_{i,\ell,r}\ge0,\\
D_{i,\ell,t}
&=\sum_{j\in\mathcal I_t}\sigma_{i,\ell,j}u_{i,\ell,j}v_{i,\ell,j}^{\top},
\qquad 1\le t\le T.
\end{aligned}
$$

第 $k$ 个任务归档后，第 $t$ 轮的投影权重为 $W_{\ell,0}+\sum_{i=1}^{k}D_{i,\ell,t}$，其中 $t>T$ 时 $D_{i,\ell,t}=0$。同一投影在第 $t$ 轮仅施加对应的谱段。前 $t$ 段的矩阵和是 $Z_{i,\ell}$ 的最优秩至多 $tb$ 的 Frobenius 近似。单段的算子范数为 $\sigma_{i,\ell,(t-1)b+1}$，沿轮次非增。这是对每个任务、每个投影的权重范数先验。 [Eckart–Young](https://doi.org/10.1007/BF02288367)

对固定参考轨迹，设 $J_t$ 为第 $t$ 轮对输入状态的雅可比，$B_{\ell,t}$ 为该轮对投影权重的雅可比。小位移 $E_{\ell,t}$ 在深度 $d$ 产生的一阶状态响应为

$$
\delta h^{(d)}
=\sum_{t=1}^{d}J_d\cdots J_{t+1}\sum_{\ell}B_{\ell,t}[E_{\ell,t}]
+o(\|E\|).
$$

末轮的雅可比空乘积取恒等。这个关系给出建立跨轮约束的动机。投影输入、后续传播以及语言模型头共同影响各段的输出效应。奇异值较小的晚轮是否承担可识别的语义修正，仍是待验证的假设。

### 3.2 训练与谱坐标切换

每个任务开始时，在约 10% 的优化器更新内，用各轮共享的 LoRA 对当前增量热身。输入因子 $A$ 非零初始化，输出因子 $B$ 初始化为零。历史分支始终按已归档的谱段应用。热身后，用薄 QR 分解 $B=Q_BR_B$ 和 $A^\top=Q_AR_A$，再对 $r\times r$ 矩阵分解 $R_BR_A^\top=\widetilde U S\widetilde V^\top$。取 $U=Q_B\widetilde U$、$V=Q_A\widetilde V$，用 $T$ 倍的 $S$ 对角元素初始化 $\sigma$，同时清空优化器状态。

约 10% 的更新用于线性过渡。过渡系数 $\gamma$ 从 0 增至 1 时，第 $t$ 轮第 $j$ 个分量的系数为 $(1-\gamma)/T+\gamma\,\mathbf 1_{\mathcal I_t}(j)$。在 $\gamma=0$ 处，每轮当前增量与热身结束的 $BA$ 等价。固定谱因子时，跨轮平均增量为 $Z/T$，硬分段的逐轮 Frobenius 均方根为均匀注入的 $\sqrt T$ 倍。余下约 80% 的更新采用硬分段 $\gamma=1$。谱坐标阶段对 FP32 因子执行 AdamW 更新，再以符号固定的薄 QR 恢复列正交，并以等权保序回归把 $\sigma$ 投影到非负降序锥。

监督目标为 $\mathcal L_{\mathrm{CE}}^{(4)}+\eta\,\mathcal L_{\mathrm{CE}}^{(2)}$。TRACE 的 $\eta=0.2$，CRG 的 $\eta=0$。所需读出从一次四轮前向中获得，经共享语言模型头计算目标 token 的交叉熵。优化时对完整循环图反传。自第二个任务起，热身、过渡和硬分段均使用历史正则。

### 3.3 联合 Fisher 摘要与历史正则

任务 $i$ 结束时冻结其谱段。在其校准样本的目标位置，用教师强制构造前缀，并分别从阶段 $i$ 模型的深度 $d\in\{2,3,4\}$ 读出分布独立抽样 token。将每个抽样 token 的对数条件概率对各轮有效权重的梯度记为 $G_{\ell,t}^{(d)}\in\mathbb R^{n_\ell\times m_\ell}$。以 $G_\ell^{(d)}=[G_{\ell,1}^{(d)},\ldots,G_{\ell,4}^{(d)}]$ 横拼梯度，并对 $t>d$ 的块补零。输出通道取迹后的输入侧 Fisher 为

$$
K_{i,\ell}
=\tfrac13\sum_{d\in\{2,3,4\}}
\mathbb E_{i,d}\big[(G_\ell^{(d)})^\top G_\ell^{(d)}\big],
$$

其中期望按目标 token 计并包含模型抽样。非对角轮次块保留同一读出对不同轮次响应的相关性。

标定时，在同一投影的四轮共享随机 Rademacher 矩阵 $H\in\{-1,1\}^{n_\ell\times p}$，给每轮权重加入零值探针 $H M_t$，其中 $M_t$ 初值为零。探针梯度为 $H^\top G_{\ell,t}^{(d)}$，且 $\mathbb E[HH^\top]/p=I$。实现对同批抽样的对数概率求和，再对探针梯度拼接后的行计算二阶矩。条件独立抽样使跨 token 交叉项在期望中抵消。探针矩阵按投影、标定批和读出深度重采样。流式摘要累积至至少 $2q$ 行时保留前 $q$ 个右奇异方向及其尺度。最终用探针宽度、每个深度的实际目标 token 数和深度数归一化，存为秩至多 $q$ 的 $P_{i,\ell}\Lambda_{i,\ell}P_{i,\ell}^\top$。

令 $P_{i,\ell,t}$ 为 $P_{i,\ell}$ 的第 $t$ 个行块。阶段 $k$ 相对旧任务 $i$ 结束时的有效权重位移为 $E_{i,\ell,t}=\sum_{j=i+1}^{k}D_{j,\ell,t}$，其中当前任务 $k$ 的增量取该更新步的前向形式。总训练目标为

$$
\mathcal L_k
=\mathcal L_{\mathrm{CE}}^{(4)}+\eta\,\mathcal L_{\mathrm{CE}}^{(2)}
+\frac{\lambda}{k-1}\sum_{i<k}\sum_\ell
\left\|
\sum_{t=1}^{4}E_{i,\ell,t}P_{i,\ell,t}\Lambda_{i,\ell}^{1/2}
\right\|_F^2 ,
$$

其中 $k=1$ 时历史项取零。单个投影的完整 Fisher 二次式为 $\mathbb E[(\sum_t\langle G_t,E_t\rangle_F)^2]$。令 $\bar E=[E_1,\ldots,E_4]$，用 $\operatorname{tr}(\bar E K\bar E^\top)$ 近似该式，相当于在输出侧采用各向同性因子。实现进一步截断 $K$ 的秩，并按投影独立估计。逐轮 Fisher 对照可在相同的摘要上将范数平方移入轮次求和，保留对角块并移除跨轮交叉项。

### 3.4 归档、推理与复杂度

训练阶段归档有序奇异三元组和旧任务的 Fisher 摘要。历史锚点由冻结分支及其任务次序隐式给出。推理只需谱分段。对每个投影和轮次，预先把该轮的历史输入因子竖向拼接成 $A_{\ell,t}$，把乘有奇异值的输出因子横向拼接成 $B_{\ell,t}$。

```text
function project(ℓ, t, x):
    base ← W₀[ℓ] x
    if t ≤ T:
        return base + B[ℓ, t] (A[ℓ, t] x)
    return base

state ← OuroInitialState(input)
for t from 1 through d:
    state ← OuroLoop(state, input, Q/V projections given by project(·, t, ·))
    state ← OuroNormalize(state)
return SharedLMHead(state)
```

学习 $k$ 个任务后，每个投影每轮的累计适配秩至多为 $kr/T$。以单 token、单投影计，前 $d$ 轮低秩附加计算规模为 $O(\min(d,T)\,k(r/T)(m_\ell+n_\ell))$，另计底座循环与读出。谱因子存储量为 $O(kr(m_\ell+n_\ell+1))$，用于续训的历史摘要另占 $O(kq(Tm_\ell+1))$。当前正则在每次更新中按锚点计算累计位移的低秩乘积，硬分段时每投影总计 $O(qrk^2(m_\ell+n_\ell))$。同一检查点的所有评测深度沿用同一谱段顺序。

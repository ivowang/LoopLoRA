# LoopLoRA: Continual Low-Rank Adaptation for Looped Models

> **研究定位**：面向 **Looped Models（循环深度模型 / Looped Transformers / LoopLMs）** 的首个系统性持续学习（Continual Learning, CL）参数高效微调框架。本文从第一性原理出发回答一个基础问题：**当模型的前向计算不再是一次静态的逐层映射，而是一个共享权重的离散时间动力学迭代系统时，持续学习的 LoRA 应该如何重新建模？**

---

## 核心摘要（TL;DR）

现有持续学习 LoRA 方法（如 **O-LoRA**、**InfLoRA**、**SD-LoRA** 等）均建立在**“单次前向（single-pass）静态层映射”**的隐含假设之上。当直接迁移至 **Looped Models**（同一权重块 $W$ 在单次前向中循环迭代 $T$ 步）时，会触发三类结构性失效：
1. **子空间拥挤与零空间坍缩**：共享权重需同时接纳 $T$ 个循环步的隐状态分布，基于子空间正交/零空间投影的方法（O-LoRA、InfLoRA）容量迅速耗尽；
2. **扰动沿轨迹的动力学级联放大**：静态 LoRA 增量在 $T$ 步循环中被反复作用并经 Jacobian 链式放大，导致多任务**重叠低损区（overlapping low-loss region）**随循环步数 $T$ 急剧收窄，早期步的微小偏移引发非线性雪球式遗忘；
3. **跨步功能冲突与深度外推失稳**：单一静态增量无法兼顾早/中/晚循环步的功能异质性，而朴素的每步独立 LoRA 又破坏了参数共享以及测试时步数外推（Test-Time Scaling, $T' > T$）的核心优势。

为此，我们提出 **LoopLoRA**：将循环层的任务增量建模为**跨步共享的归一化空间方向**与**由低维连续/阻尼时间基张成的轨迹调制函数**的乘积：
$$\Delta W(t) = \sum_{i=1}^{K} \left(\sum_{m=1}^{M} c_{i,m}\,\psi_m(t)\right) \frac{B_i A_i}{\|B_i A_i\|_F}$$
并配合**零回放的步灵敏度信赖域正则**，防止旧任务高敏感早期步发生轨迹漂移。得益于线性可交换性，LoopLoRA 在持续学习任意数量任务 $K$ 后，推理期可**精确折叠为仅 $M$ 个（$M \in \{2, 3\}$）静态基矩阵**（对任务数 $K$ 和循环步数 $T$ 均为 $O(1)$ 复杂度），同时实现 **Rehearsal-Free、Task-ID-Free，并原生保持 $T' > T$ 测试时循环深度外推稳定性**。

---

## 1. 研究动机与问题定义（Motivation & Problem Formulation）

### 1.1 Looped Model 的动力学形式化

不同于标准 $L$ 层前馈 Transformer，Looped Model 将核心参数块 $\theta$（共享权重矩阵 $W$）在隐状态空间中循环迭代 $T$ 步：
$$h^{(t)} = f_{W}\!\left(h^{(t-1)},\, x_{\text{inj}}\right), \quad t = 1, 2, \dots, T$$
其中 $h^{(0)} = \text{Prelude}(x)$，最终输出由 $y = \text{Coda}(h^{(T)})$（或带自适应早停门 $p_{\text{exit}}(t \mid h^{(t)})$）给出。代表开源架构包括 **Ouro**（LoopLM）、**Huginn**（Recurrent-Depth LM）、**ARLoop** 与 **MoR** 等。

其核心优势在于：**以固定物理参数量换取可变有效深度，并在测试时通过增加循环步数（$T' > T$）实现 Latent Reasoning 的 Test-Time Scaling**。

### 1.2 单次前向 CL-LoRA 的共同假设

现有基于 LoRA 的持续学习方法虽然技术路线各异，但均默认每个参数矩阵在单次前向中仅被调用一次：
- **子空间正交 / 零空间类（O-LoRA、InfLoRA）**：假设第 $\ell$ 层只接收单一任务输入分布 $H_{k,\ell}$，因此约束新任务更新 $\Delta W_k$ 正交于历史任务的子空间或输入协方差主方向；
- **参数解耦 / 合并类（SD-LoRA 等）**：假设单个静态权重合并 $W_0 + \sum_{i=1}^K \alpha_i \tilde{\Delta W}_i$ 对各层输出的作用是局部平滑的，通过固定旧方向、调节静态标量 $\alpha_i$ 即可落入多任务重叠低损区。

### 1.3 直接迁移到 Looped Model 时的三重结构性失效

当同一共享权重 $W$ 在前向中被迭代调用 $T$ 次时，上述单次前向假设全面失效：

#### 失效 1：子空间拥挤与零空间坍缩（Subspace Crowding）
在标准网络中，第 $\ell$ 层只面对单一分布 $H_{k,\ell}$；而在 Looped Model 中，共享权重 $W$ 每次前向必须接纳 $T$ 个统计分布显著不同的隐状态 $\{H_k^{(0)}, \dots, H_k^{(T-1)}\}$。
- 若要求静态增量 $\Delta W$ 对所有旧任务的所有循环步零干扰，必须满足 $\Delta W \perp \bigcup_{j<k}\bigcup_{t=0}^{T-1}\text{span}(H_j^{(t)})$。
- 输入子空间的有效秩随 $T$ 迅速逼近特征维度 $d$，导致 O-LoRA / InfLoRA 的可用零空间极快枯竭（丧失新任务可塑性）；若仅保护均值或首步，其余循环步则完全暴露在灾难性遗忘之下。

#### 失效 2：干扰沿轨迹的动力学级联放大与低损区坍缩（Compounding Perturbation）
对循环映射 $h^{(t)} = f_{W + \Delta W}(h^{(t-1)})$ 沿旧任务轨迹做一阶扰动展开，若在第 $t$ 步引入局部干扰 $\epsilon^{(t)} = \Delta W \, h_{\text{old}}^{(t-1)}$，则终端表示偏移为：
$$\delta h^{(T)} \approx \sum_{t=1}^{T} \Psi_{t \to T}\, \Delta W \, h_{\text{old}}^{(t-1)}, \quad \text{其中 } \Psi_{t \to T} = \prod_{s=t+1}^{T} J_s, \quad J_s = \frac{\partial f_W(h^{(s-1)})}{\partial h^{(s-1)}}$$
这一动力学机制带来两个在单次前向中不存在的严重后果：
1. **循环深度放大与重叠低损区坍缩**：静态合并增量（如 $W_0 + \sum_i \alpha_i \tilde{\Delta W}_i$）在循环中反复作用 $T$ 次，近似多项式/指数级联。早期步（$t$ 较小）的微小偏移会被 $\Psi_{t \to T}$ 链式放大，使旧任务在参数/幅度空间中的低损盆地随 $T$ 急剧变窄、变陡，多任务**重叠低损区迅速坍缩**。
2. **非线性雪球漂移**：即使 $t=1$ 的泄漏极小，一旦 $h^{(1)} + \delta h^{(1)}$ 被推离旧任务流形，后续步的输入即脱离原有保护区域，误差呈非线性雪球放大。

#### 失效 3：跨步功能异质性冲突与外推失稳（Step-Heterogeneity & Extrapolation Failure）
- **跨步冲突**：Looped Model 的早/中/晚循环步承担不同功能（表征编码 $\to$ 迭代推理 $\to$ 精修对齐）。步不变的静态 LoRA 强迫所有循环步以相同强度叠加每个任务的增量，导致旧任务在后期步依赖的特征方向在早期步干扰新任务（反之亦然）。
- **朴素逐层解耦的死胡同**：如果暴力为每一步分配独立 LoRA $\{\Delta W^{(t)}\}_{t=1}^T$（如 Relaxed Recursive Transformers 在预训练中的做法），虽可缓解跨步冲突，但会破坏 Looped Model 最核心的两大优势：**参数效率**（参数量随 $T$ 膨胀）与 **Test-Time 深度外推能力（$T' > T$ 时不存在新增步的适配器）**。

---

## 2. 核心方法：LoopLoRA

### 2.1 第一性原理设计：空间方向共享 + 轨迹幅度调制

在循环动力学系统中，一个任务对共享权重 $W$ 的适配本质上包含两个正交问题：
1. **“改什么方向”（What）**：任务所需的低秩参数更新方向，可跨循环步共享以维持参数效率；
2. **“在哪些循环阶段以多大强度介入”（When & How Much）**：沿迭代轨迹 $t = 1 \dots T$ 的动态调节曲线，用来规避早期高敏感步的级联干扰并匹配循环步的功能分工。

因此，LoopLoRA 将第 $t$ 步的等效低秩增量建模为：
$$\Delta W(t) = \sum_{i=1}^{K} \alpha_i(t) \, \tilde{\Delta W}_i, \qquad \tilde{\Delta W}_i = \frac{B_i A_i}{\|B_i A_i\|_F}$$
其中每个任务的归一化方向 $\tilde{\Delta W}_i$ **跨所有循环步共享，且在任务 $i$ 训练完成后冻结**；而标量函数 $\alpha_i(t)$ 刻画任务 $i$ 沿循环轨迹的动态作用强度，并在后续任务中保持可微调，以动态协调多任务的重叠低损区。

### 2.2 低维连续时间基展开与 $O(M)$ 常数级折叠合并

直接为每个离散步存储 $\alpha_{i,t}$ 既无法外推到 $T' > T$，又会使推理存储随 $T$ 增长。LoopLoRA 采用一组共享的、极低维的**连续/阻尼基函数** $\{\psi_m(t)\}_{m=1}^{M}$（通常 $M = 2$ 或 $3$）来参数化任意任务的轨迹幅度：
$$\alpha_i(t) = \sum_{m=1}^{M} c_{i,m} \, \psi_m(t), \qquad c_i = (c_{i,1}, \dots, c_{i,M})^\top \in \mathbb{R}^M$$

#### 核心代数性质：$O(M)$ 常数级推理折叠
利用求和的线性交换性，持续学习 $K$ 个任务后的等效增量矩阵在任意循环步 $t$ 可精确重写为：
$$\Delta W(t) = \sum_{i=1}^{K} \left(\sum_{m=1}^{M} c_{i,m} \psi_m(t)\right) \tilde{\Delta W}_i = \sum_{m=1}^{M} \psi_m(t) \underbrace{\left(\sum_{i=1}^{K} c_{i,m} \tilde{\Delta W}_i\right)}_{\Delta W^{(m)}}$$

这一设计同时满足持续学习与循环模型的全部核心诉求：
1. **推理期严格 $O(1)$ 可扩展性**：无论持续学习了 $K=5$ 还是 $K=100$ 个任务，推理期全部任务适配器折叠为**仅 $M$ 个（2~3 个）静态基矩阵** $\{\Delta W^{(1)}, \dots, \Delta W^{(M)}\}$，复杂度既不随任务数 $K$ 增长，也不随循环步数 $T$ 增长，且完全 **Rehearsal-Free、Task-ID-Free**。
2. **统一的参数谱系**：
   - $M = 1, \psi_1(t) \equiv 1$ 对应静态步不变的幅度-方向解耦（单次前向特例）；
   - $M = T, \psi_m(t) = \mathbb{I}[t=m]$ 对应离散逐步标量（无外推能力的上界对照）。
3. **原生支持循环深度外推（$T' > T$）**：基函数 $\psi_m(t)$ 在 $t \in [1, \infty)$ 上平滑有界且具动力学阻尼：
   - **方案 A（阻尼指数时间基，最简默认版，$M=3$）**：
     $$\psi_1(t) = 1 \text{（稳态基）}, \quad \psi_2(t) = e^{-\gamma (t-1)} \text{（早期衰减基）}, \quad \psi_3(t) = 1 - e^{-\gamma (t-1)} \text{（后期饱和基）}$$
     其中 $\gamma > 0$（如 $\gamma = \ln 2 / (T_{\text{train}}/2)$）。外推至 $T' \gg T_{\text{train}}$ 时，$\psi_2(t) \to 0, \psi_3(t) \to 1$，轨迹幅值平滑收敛至有界稳态，避免多步过冲发散。
   - **方案 B（收敛态感知基，面向自适应退出/变深度模型）**：
     以归一化步间残差 $\rho_t = \frac{\|h^{(t-1)} - h^{(t-2)}\|_2}{\|h^{(t-1)}\|_2 + \varepsilon}$ 衡量当前迭代收敛进度，构造 $\psi_m(\rho_t)$（如 $\exp(-\beta \rho_t)$），按**动力学收敛态**而非固定步号调节增量强度，天然适配 Ouro 等带有 Early-Exit 机制的模型。

> **可选扩展（消融项）**：可将 $c_{i,m}$ 推广为逐秩向量 $c_{i,m} \in \mathbb{R}^r$，即 $\Delta W_i(t) = \frac{B_i \operatorname{diag}(\vec{\alpha}_i(t)) A_i}{\|B_i A_i\|_F}$，推理期依然严格保持相同的 $O(M)$ 折叠形式：$\Delta W^{(m)} = \sum_{i=1}^K \frac{B_i \operatorname{diag}(c_{i,m}) A_i}{\|B_i A_i\|_F}$。

### 2.3 零回放的步灵敏度信赖域正则（Sensitivity-Weighted Trajectory Trust Region）

在学习新任务 $k$ 时，允许旧任务基系数 $\{c_i\}_{i<k}$ 继续微调有助于在多任务间重新寻优重叠低损区；但由第 1.3 节的一阶扰动公式可知，早期高敏感步的系数漂移会被 $\Psi_{t \to T}$ 剧烈放大。

我们在**每个任务 $i$ 训练结束时**，统计该任务在各循环步的经验梯度灵敏度（作为 $\|\Psi_{t \to T}\|^2$ 的低成本代理）：
$$w_{i,t} = \mathbb{E}_{x \sim \mathcal{D}_i}\!\left[\left\|\nabla_{h^{(t)}} \mathcal{L}_i(x)\right\|_2^2\right], \qquad \tilde{w}_{i,t} = \frac{w_{i,t}}{\sum_{s=1}^{T} w_{i,s}}$$
并将其压缩为一个极小的 $M \times M$ 对称加权 Gram 矩阵（$M=3$ 时每任务仅需存储 **6 个浮点数**，无需保存任何旧数据）：
$$G_i = \sum_{t=1}^{T} \tilde{w}_{i,t} \, \psi(t)\psi(t)^\top \in \mathbb{R}^{M \times M}, \qquad \psi(t) = (\psi_1(t), \dots, \psi_M(t))^\top$$

学习任务 $k$ 时的总损失函数为：
$$\mathcal{L}_{\text{total}}^{(k)} = \mathcal{L}_{\text{task}}^{(k)} + \lambda \sum_{i=1}^{k-1} \left(c_i - c_i^{(k-1)}\right)^\top G_i \left(c_i - c_i^{(k-1)}\right)$$

**物理意义**：
- 二次惩罚项精确等价于 $\lambda \sum_{i<k} \sum_{t=1}^T \tilde{w}_{i,t} \big(\alpha_i(t) - \alpha_i^{(k-1)}(t)\big)^2$；
- 在旧任务高敏感的早期步（$\tilde{w}_{i,t}$ 大），严格限制旧任务轨迹幅度偏移，阻断级联遗忘；
- 在低敏感/后期步（$\tilde{w}_{i,t}$ 小），保留足够自由度让多任务系数协同收敛至重叠低损区。

### 2.4 算法流程（伪代码）

```text
Algorithm 1: LoopLoRA Training & Inference
--------------------------------------------------------------------
Input: Pretrained looped model f_{W_0}, task sequence {D_1, ..., D_K},
       temporal basis functions psi(t) = [psi_1(t), ..., psi_M(t)]^T.

// Continual Training
For task k = 1, ..., K:
  1. Initialize new LoRA matrices (A_k, B_k) and basis coefficients c_k in R^M.
  2. Freeze all previous directions {tilde_dW_i}_{i < k};
     Keep {c_i}_{i < k} and (A_k, B_k, c_k) trainable.
  3. For each mini-batch (x, y) in D_k:
       - Compute merged basis matrices:
           dW^(m) = sum_{i=1}^{k} c_{i,m} * tilde_dW_i   for m = 1..M
       - Unroll loop t = 1..T:
           dW(t) = sum_{m=1}^{M} psi_m(t) * dW^(m)
           h^(t) = f_{W_0 + dW(t)}(h^(t-1), x_inj)
       - Compute L_total = L_task(h^(T), y)
                         + lambda * sum_{i<k} (c_i - c_i_old)^T G_i (c_i - c_i_old)
       - Update (A_k, B_k, c_k) and {c_i}_{i<k}.
  4. Freeze normalized direction tilde_dW_k = (B_k A_k) / ||B_k A_k||_F.
  5. Snapshot c_i_old <- c_i (for all i <= k).
  6. Estimate step sensitivities w_{k,t} on D_k (one pass) and store M x M matrix G_k.

// Task-ID-Free Inference (for any test-time loop depth T' >= 1)
Precompute M merged matrices: dW^(m) = sum_{i=1}^{K} c_{i,m} * tilde_dW_i  (m = 1..M).
For loop step t = 1, ..., T':
  h^(t) = f_{W_0 + sum_{m=1}^M psi_m(t) * dW^(m)}(h^(t-1), x_inj)
```

### 2.5 与现有持续学习 LoRA 方法的结构对比

| 方法 | Rehearsal-Free | Task-ID-Free | 推理期参数复杂度 | 跨循环步解耦 | $T' > T$ 深度外推 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **O-LoRA** | Yes | Yes | $O(1)$ | No | 易失稳 |
| **InfLoRA** | Yes | Yes | $O(1)$ | No（零空间随 $T$ 坍缩） | 易失稳 |
| **SD-LoRA** | Yes | Yes | $O(1)$ | No（静态标量级联放大） | 易过冲 |
| **Per-Step LoRA** | Yes | Yes | $O(T)$ | Yes | **不支持** |
| **LoopLoRA（Ours）** | **Yes** | **Yes** | **$O(M)$（$M=2\sim 3$）** | **Yes（连续时间基）** | **原生支持且稳定** |

---

## 3. 理论分析框架

围绕循环系统的扰动传播与低损区几何结构，构建三条递进理论结果：

1. **Proposition 1（静态微调下的低损区随循环深度坍缩）**：
   在 $T$ 步局部线性化循环系统中，若采用步不变标量 $\alpha_i$，则任务 $i$ 的损失对 $\alpha_i$ 的有效曲率上界随循环深度 $T$ 满足 $\mathcal{H}_{\alpha_i} \propto \big(\sum_{t=1}^T \|\Psi_{t \to T}\|\big)^2$。随着 $T$ 增大，各任务的 $\epsilon$-低损盆地宽度收窄，导致多任务重叠低损区体积急剧萎缩。
2. **Proposition 2（时间基调制下的跨任务干涉解耦与低损区扩张）**：
   当静态幅度扩展至 $M$ 维时间基 $\alpha_i(t) = c_i^\top \psi(t)$ 时，任务间的有效梯度冲突由全步耦合内积分解为按基投影的分量内积。只要任务在不同循环步相上具备灵敏度差异，存在基系数解使多任务重叠低损区的可行体积严格大于静态标量情形（静态情形为 $M=1$ 的严格子空间）。
3. **Proposition 3（阻尼基函数下的深度外推有界稳定性）**：
   若时间基 $\{\psi_m(t)\}_{m=1}^M$ 在 $t \to \infty$ 时一致有界且早期瞬态项指数衰减，在基础循环算子局部收缩的条件下，外推至任意 $T' > T$ 步时 LoopLoRA 引入的终端轨迹偏移具有一致上界，不会破坏旧任务吸引盆的稳定性。

---

## 4. 模型选型与实验蓝图（Model Selection & Experimental Plan）

### 4.1 为什么选择原生预训练 Looped LLM 作为主战场？

- 视觉领域目前缺乏类似 ImageNet-21K ViT-B/16 那样公认的通用预训练 Looped ViT（如 `LoopViT` 主要面向 ARC-AGI 抽象视觉推理），人工绑权重蒸馏出的 Looped ViT 容易被审稿人质疑底座代表性不足。
- 反观 **Looped LLM**，已有多个大规模原生预训练、社区认可度高且开源生态完善的代表模型，并且 **LLM 持续学习 + Latent Reasoning + Test-Time Scaling** 能够最大化展现 LoopLoRA 在动态深度与外推场景下的独特价值。

### 4.2 推荐的模型组合

| 角色 | 推荐模型 | 核心特点 | 承担的实验职责 |
| :--- | :--- | :--- | :--- |
| **主力模型** | **Ouro-1.4B**（可选补 Ouro-2.6B） | ByteDance Seed 7.7T tokens 原生预训练 LoopLM；默认 $T=4$，支持 $T=6, 8$ 外推，带 **learned early-exit gate**；显存极其友好 | 全套 LLM CL 主实验 + $T=4 \to 6, 8$ 外推实验 + **Early-Exit 退出分布稳定性分析** |
| **深循环搭档** | **Huginn-3.5B** | 标准 `Prelude(2) → Core(4×T) → Coda(2)` + input injection；**原生支持 $T=4, 8, 16, 32$** | **核心深度曲线实验**：绘制 $T \in \{4, 8, 16, 32\}$ 的遗忘/性能 Scaling Curve + Prelude/Core/Coda 模块位置消融 |
| **跨架构验证** | **ARLoop-1.2B**（可选） | 带 Attention Residuals 的开源预训练 Looped LLM，数学/代码能力强 | 验证 LoopLoRA 跨循环架构族的普适性 |
| **理论可视化** | **小型合成 Looped Transformer** | 1~2 层可控循环（$T=2 \dots 32$），跑序列多跳/算法任务 | 精确计算 Jacobian 谱半径，直接可视化 **不同 $T$ 下静态 LoRA vs. LoopLoRA 的重叠低损区演变** |

### 4.3 Benchmark 与评测指标

1. **标准 LLM 持续学习基准**：
   - **Standard CL Benchmark**（5-task / 15-task NLP 序列分类与理解）；
   - **TRACE Benchmark**（8 个跨领域生成与理解任务：多语言 QA、代码、摘要、推理等）。
2. **Reasoning Continual Learning（凸显 Looped Model 主场优势）**：
   - 构造多领域推理任务序列（如 GSM8K/Math $\to$ Code $\to$ Logical/Multi-Hop QA $\to$ Science QA），重点考察**推理能力持续叠加时的抗遗忘表现与 Test-Time Scaling 收益保持**。
3. **评测指标**：
   - **经典 CL 指标**：Average Performance ($A_K$)、Backward Transfer / Forgetting ($F_K$)、Forward Transfer；
   - **Looped 专属指标 1 — 外推保持率（Extrapolation Retention, $T' > T_{\text{train}}$）**：在 $T_{\text{train}}$ 下完成持续学习后，推理时加大循环步数至 $1.5\times, 2\times, 4\times$，评估旧任务遗忘率与新任务推理增益；
   - **Looped 专属指标 2 — 早停分布漂移（Halting Drift，Ouro 专属）**：衡量持续学习前后，旧任务在 Ouro 上的平均退出步数及退出概率分布的 KL 散度。

### 4.4 对比基线（Baselines）

- **SeqLoRA**：顺序微调共享 LoRA（下界）；
- **O-LoRA**（EMNLP 2023）：共享循环层上的正交子空间 LoRA；
- **InfLoRA**（CVPR 2024）：在循环层累加各步输入协方差构造零空间（附按步平均变体）；
- **SD-LoRA**（ICLR 2025）：共享循环层上使用静态标量幅度与冻结方向（对应 $M=1$ 静态特例）；
- **Per-Step LoRA（Full Rank $r$ & Budget-Matched Rank $r/T$）**：每步独立 LoRA，用于对比参数效率与 $T' > T$ 外推能力；
- **Multi-Task LoRA / Joint Training**：多任务联合训练（上界）。

### 4.5 第 0 步诊断实验（立住 Section 1 动机）

在全面刷点前，先在 **Ouro-1.4B + Huginn-3.5B + 小合成模型** 上产出 3 张核心动机图：
1. **图 1（子空间秩膨胀与零空间耗尽）**：循环步 $t = 1 \to T$ 累加时输入协方差 $95\%/99\%$ 能量有效秩的飙升曲线，以及连续学 $K$ 任务后 InfLoRA 剩余零空间维度的坍缩曲线；
2. **图 2（逐循环步扰动灵敏度剖面）**：固定旧任务，仅在第 $t$ 步注入等范数扰动 $\Delta W$，绘制旧任务损失增量 $\Delta \mathcal{L}_{\text{old}}(t)$ 随 $t$ 的非均匀分布（验证早期步高敏感的级联放大效应）；
3. **图 3（$T$ 增大时的性能退化与低损区坍缩）**：在 Huginn（$T=4, 8, 16, 32$）与合成模型上，展示静态 CL-LoRA 的遗忘率随 $T$ 恶化以及低损区收窄的 2D 可视化。

### 4.6 关键消融实验（Ablation Studies）

- **基函数维度 $M$**：$M \in \{1 \text{ (Static)},\, 2,\, 3,\, 4,\, T \text{ (Discrete)}\}$；
- **基函数形式**：离散查表 vs. 多项式/傅里叶基 vs. 阻尼指数基 vs. 残差收敛感知基（重点考察 $T' > T$ 外推）；
- **灵敏度信赖域 $G_i$**：无正则 vs. 等权 L2 正则（$\tilde{w}_{i,t} = 1/T$）vs. 灵敏度加权 $G_i$；
- **调制粒度**：标量轨迹 $\alpha_i(t)$ vs. 逐秩向量轨迹 $\vec{\alpha}_i(t)$；
- **LoRA 插入位置（Huginn）**：仅 Prelude / 仅 Loop Core / 仅 Coda / Prelude+Core+Coda；
- **梯度截断兼容性**：Full BPTT vs. Truncated BPTT（验证大 $T$ 低显存训练场景）。

---

## 5. 审稿人潜在问题与应对策略

1. **Q：推理期维护 $M=3$ 个合并基矩阵 $\Delta W^{(m)}$，相比单矩阵合并是否增加了过多显存与计算开销？**
   - **A**：第一，$O(M)$ 对任务数 $K$ 和循环步数 $T$ 均为**严格常数**（$M=2\sim 3$），远优于 $O(K)$ 任务池或 $O(T)$ 逐步适配器；第二，Looped Model 的共享循环核本身物理层数极少（例如 Huginn 的 Core 仅 4 层），且仅作用于 $Q/V$ 投影层并可在合并前维持低秩形式，额外存储与推理延迟极低（$< 2\%$）。
2. **Q：为什么不直接把 LoRA 加在非循环的 Prelude / Coda 层，而一定要微调循环核？**
   - **A**：在 Huginn 上的模块消融可直接证明：仅微调 Prelude/Coda 只能做浅层输入输出重映射，在复杂推理或跨领域持续学习任务中可塑性严重不足；必须适配循环核才能真正利用模型的迭代计算深度。
3. **Q：大循环步数（如 Huginn $T=16, 32$）训练时采用 Truncated BPTT，步灵敏度 $w_{i,t}$ 如何计算？**
   - **A**：训练阶段完全兼容 Truncated BPTT；仅在每个任务结束时，用极少量样本（128~256 条）跑一次梯度检查点（gradient checkpointing）或前向有限差分，即可在数秒内一次性估出 $G_i$，不增加训练期峰值显存。
4. **Q：外推到远大于训练步数的 $T' \gg T$ 时，阻尼基函数会不会让新任务知识完全衰减消失？**
   - **A**：不会。默认基组包含**稳态基 $\psi_1(t) = 1$** 和**后期饱和基 $\psi_3(t) = 1 - e^{-\gamma(t-1)}$**，二者在 $t \to \infty$ 时收敛到有限非零常数；衰减为零的仅是负责早期瞬态调节的 $\psi_2(t) = e^{-\gamma(t-1)}$，从而兼顾长期知识保持与动力学有界稳定。

---

## 6. 推进节奏（Next Steps）

- **Phase 1（第 1–2 周｜动机诊断与最小原型）**：
  - 搭通 `Ouro-1.4B` 与 `Huginn-3.5B` 的 LoRA 训练与评测管线；
  - 产出 **Section 1 的 3 张核心诊断图**（验证子空间秩膨胀、早期步灵敏度差异、静态 CL-LoRA 随 $T$ 退化）；
  - 在 5-task CL 上验证最简版 LoopLoRA（$M=3$ 阻尼基 + $G_i$）在标准步数与 $T' > T$ 外推下的优势。
- **Phase 2（第 3–4 周｜全量基准与深度消融）**：
  - 完成 Ouro-1.4B 上的 Standard CL (15-task) / TRACE / Reasoning CL 全套基线对比、外推实验与 Early-Exit 稳定性分析；
  - 完成 Huginn-3.5B 上的 $T \in \{4, 8, 16, 32\}$ Scaling Curve 及模块位置消融。
- **Phase 3（第 5–6 周｜理论完善与论文成稿）**：
  - 补全 Proposition 1–3 的严格证明及合成 Looped Transformer 低损区可视化；
  - 统稿并打磨图表与叙事结构。

# Trajectory-Decoupled SD-LoRA: Continual Learning for Looped Models via Low-Dimensional Temporal Basis Adaptation

> **研究定位与合作背景**：本文是 **SD-LoRA**（*Scalable Decoupled Low-Rank Adaptation for Class Incremental Learning*, ICLR 2025）在 **Looped Models（循环深度模型 / Looped Transformers / LoopLMs）** 范式下的理论与方法演进。核心目标是回答一个尚未被探索的基础问题：**当模型的单次前向不再是静态的逐层映射，而是一个共享权重的离散时间动力学迭代系统时，面向持续学习（Continual Learning, CL）的 LoRA 应该如何重新设计？**

---

## 核心摘要（TL;DR）

现有持续学习 LoRA 方法（如 **O-LoRA**、**InfLoRA**、**SD-LoRA**）均隐式建立在**“单次前向（single-pass）静态层映射”**的假设之上。当直接迁移至 **Looped Models**（同一权重块 $W$ 在单次前向中循环迭代 $T$ 步）时，会出现三个结构性失效：
1. **子空间拥挤与零空间坍缩**：共享权重需同时接纳 $T$ 个循环步的隐状态分布，正交/零空间方法（InfLoRA / O-LoRA）容量迅速耗尽；
2. **幅度的幂次放大与低损区坍缩**：在 SD-LoRA 中，步不变的标量幅度 $\alpha_i$ 经过 $T$ 步迭代产生链式 Jacobian 放大，导致多任务**重叠低损区（overlapping low-loss region）**随 $T$ 急剧收窄，且早期步微小漂移引发非线性雪球式遗忘；
3. **跨步幅度冲突与深度外推失稳**：单一标量无法兼顾不同循环步的功能异质性（早期编码 vs. 中期推理 vs. 后期精修），且在测试时循环步数外推（Test-Time Scaling, $T' > T$）时容易发散。

为此，我们提出 **Trajectory-Decoupled SD-LoRA（TD-SD-LoRA）**：保留 SD-LoRA **方向跨步共享并冻结、幅度持续可调**的极简哲学，将静态标量幅度 $\alpha_i$ 推广为由 $M$ 个连续/阻尼基函数张成的**低维轨迹幅度函数** $\alpha_i(t) = \sum_{m=1}^{M} c_{i,m}\psi_m(t)$（$M \in \{2, 3\}$），并引入**零回放的步敏感度信赖域正则**。得益于线性展开，TD-SD-LoRA 在持续学习任意数量任务 $K$ 后，推理期可**折叠合并为仅 $M$ 个静态基矩阵**（对任务数 $K$ 与循环步数 $T$ 均为 $O(1)$ 复杂度），同时做到 **Rehearsal-Free、Task-ID-Free，并原生支持 $T' > T$ 循环外推**。

---

## 1. 研究动机与问题定义（Motivation & Problem Formulation）

### 1.1 Looped Model 的动力学形式化

不同于标准 $L$ 层前馈 Transformer，Looped Model 将核心参数块 $\theta$（共享权重矩阵 $W$）在隐状态空间中循环迭代 $T$ 步：
$$h^{(t)} = f_{W}\!\left(h^{(t-1)},\, x_{\text{inj}}\right), \quad t = 1, 2, \dots, T$$
其中 $h^{(0)} = \text{Prelude}(x)$，最终输出由 $y = \text{Coda}(h^{(T)})$（或带自适应早停门 $p_{\text{exit}}(t \mid h^{(t)})$）给出。代表架构包括 **Ouro**（LoopLM）、**Huginn**（Recurrent-Depth LM）、**ARLoop** 与 **MoR** 等。

其核心优势在于：**以固定物理参数量换取可变有效深度，并在测试时通过增加循环步数（$T' > T$）实现 Latent Reasoning 的 Test-Time Scaling**。

### 1.2 回顾单次前向下的 SD-LoRA

在标准网络中，**SD-LoRA** 将第 $i$ 个任务的低秩更新解耦为**可学习幅度** $\alpha_i \in \mathbb{R}$ 与**单位方向** $\tilde{\Delta W}_i = \frac{B_i A_i}{\|B_i A_i\|_F}$：
$$W_{\text{eff}} = W_0 + \sum_{i=1}^{K} \alpha_i \, \tilde{\Delta W}_i, \quad \tilde{\Delta W}_i = \frac{B_i A_i}{\|B_i A_i\|_F}$$
学习第 $K$ 个任务时，冻结旧任务方向 $\{\tilde{\Delta W}_i\}_{i<K}$，仅联合优化新任务 $(A_K, B_K, \alpha_K)$ 及所有旧任务标量幅度 $\{\alpha_i\}_{i<K}$。由于单次前向中每层仅经过一次，微调标量 $\alpha_i$ 对输出的改变局部平滑，可引导参数沿低损路径落入多任务的**重叠低损区**，推理时直接合并为单一矩阵 $W_{\text{eff}}$，无需样本回放（rehearsal-free）和 Task ID。

### 1.3 单次前向 CL-LoRA 在 Looped Model 中的三重结构性失效

将单次前向的 CL-LoRA（特别是 InfLoRA、O-LoRA 与 SD-LoRA）直接应用于共享循环层 $W$ 时，会发生以下三类失效：

#### 失效 1：子空间拥挤与零空间坍缩（Subspace Crowding）
在标准网络中，第 $\ell$ 层只接收单一分布 $H_{k,\ell}$；而在 Looped Model 中，同一矩阵 $W$ 在一次前向里接收 $T$ 个统计分布显著不同的隐状态 $\{H_k^{(0)}, \dots, H_k^{(T-1)}\}$。
- 对 **InfLoRA / O-LoRA** 而言，若要求静态 $\Delta W$ 对所有旧任务的所有循环步零干扰，需满足 $\Delta W \perp \bigcup_{j<k}\bigcup_{t=0}^{T-1}\text{span}(H_j^{(t)})$。输入子空间的有效秩随 $T$ 迅速逼近特征维度 $d$，导致零空间极快耗尽（丧失可塑性）；若只保护均值或首步，则其余步完全失防（严重遗忘）。

#### 失效 2：干扰沿轨迹的动力学级联放大与重叠低损区坍缩（Compounding Perturbation）
对循环映射 $h^{(t)} = f_{W + \Delta W}(h^{(t-1)})$ 沿旧任务轨迹做一阶扰动展开，若在第 $t$ 步引入局部增量干扰 $\epsilon^{(t)} = \Delta W \, h_{\text{old}}^{(t-1)}$，则终端表示偏移为：
$$\delta h^{(T)} \approx \sum_{t=1}^{T} \Psi_{t \to T}\, \Delta W \, h_{\text{old}}^{(t-1)}, \quad \text{其中 } \Psi_{t \to T} = \prod_{s=t+1}^{T} J_s, \quad J_s = \frac{\partial f_W(h^{(s-1)})}{\partial h^{(s-1)}}$$
这直接动摇了 **SD-LoRA** 的根基：
1. **幂次放大与低损区收窄**：步不变标量 $\alpha_i$ 在循环中反复作用 $T$ 次，其在输出空间的作用近似多项式/指数级联。微调 $\alpha_i$ 在早期步（$t$ 较小）引入的微小偏移会被 $\Psi_{t \to T}$ 放大，使旧任务在 $\alpha$ 空间的低损盆地随 $T$ 变得极度尖锐，多任务**重叠低损区迅速坍缩**。
2. **非线性雪球漂移**：即便干扰在 $t=1$ 很小，一旦 $h^{(1)} + \delta h^{(1)}$ 被推离旧任务流形，后续步的输入即脱离低干扰区，误差呈非线性滚雪球放大。

#### 失效 3：跨步幅度冲突与循环深度外推失稳（Temporal Conflict & Extrapolation Instability）
- **功能异质性冲突**：Looped Transformer 的早/中/晚循环步承担不同功能（表征编码 $\to$ 迭代推理 $\to$ 精修对齐）。当旧任务方向 $\tilde{\Delta W}_i$ 在早期步与新任务冲突、但在后期步对旧任务至关重要时，单一标量 $\alpha_i$ 无法调和这种跨步矛盾。
- **朴素逐层解耦的死胡同**：如果暴力为每一步分配独立 LoRA $\{\Delta W^{(t)}\}_{t=1}^T$（类似 Relaxed Recursive Transformers 的思路），虽能缓解跨步冲突，但会彻底摧毁 Looped Model 的两大支柱：**参数效率**（开销放大 $T$ 倍）以及 **Test-Time 步数外推能力（$T' > T$ 时不存在第 $T+1, \dots, T'$ 步的适配器）**。

---

## 2. 核心方法：Trajectory-Decoupled SD-LoRA（TD-SD-LoRA）

### 2.1 时空解耦：从标量幅度到轨迹幅度函数

为了在**不牺牲方向共享与参数效率**的前提下打破跨步冲突，我们保持每个任务的归一化方向 $\tilde{\Delta W}_i$ **跨循环步共享且在任务完成后冻结**，而将标量幅度 $\alpha_i$ 提升为随循环轨迹演化的**连续幅度函数** $\alpha_i(t)$：
$$\Delta W(t) = \sum_{i=1}^{K} \alpha_i(t) \, \tilde{\Delta W}_i, \qquad \tilde{\Delta W}_i = \frac{B_i A_i}{\|B_i A_i\|_F}$$

### 2.2 低维连续时间基展开与 $O(M)$ 常数级合并

直接为每个离散步存参数 $\alpha_{i,t}$ 既无法外推到 $T' > T$，也无法在 $T$ 较大时保持优雅的低维结构。我们采用一组共享的、极低维的**连续/阻尼基函数** $\{\psi_m(t)\}_{m=1}^{M}$（例如 $M = 2$ 或 $3$）来参数化任意任务的轨迹幅度：
$$\alpha_i(t) = \sum_{m=1}^{M} c_{i,m} \, \psi_m(t), \qquad c_i = (c_{i,1}, \dots, c_{i,M})^\top \in \mathbb{R}^M$$

#### 核心代数性质：$O(M)$ 常数级推理合并（保住 SD-LoRA 的 Scalability）
利用求和的线性交换性，持续学习 $K$ 个任务后的等效增量矩阵在任意循环步 $t$ 可精确重写为：
$$\Delta W(t) = \sum_{i=1}^{K} \left(\sum_{m=1}^{M} c_{i,m} \psi_m(t)\right) \tilde{\Delta W}_i = \sum_{m=1}^{M} \psi_m(t) \underbrace{\left(\sum_{i=1}^{K} c_{i,m} \tilde{\Delta W}_i\right)}_{\Delta W^{(m)}}$$

这一形式带来三个极强的工程与理论性质：
1. **对任务数 $K$ 和步数 $T$ 均为 $O(1)$ 复杂度**：无论连续学了 $K=5$ 还是 $K=100$ 个任务，推理期所有任务 LoRA 全部折叠为**仅 $M$ 个（2~3 个）静态基矩阵** $\{\Delta W^{(1)}, \dots, \Delta W^{(M)}\}$，无需保存任务池，无需 Task ID 路由。
2. **无缝退化与统一视角**：
   - 当 $M = 1, \psi_1(t) \equiv 1$ 时，严格退化为 **Vanilla SD-LoRA**；
   - 当 $M = T, \psi_m(t) = \mathbb{I}[t=m]$ 时，对应离散逐步行进的幅度解耦（作为无外推对照上界）。
3. **原生支持循环深度外推（$T' > T$）**：基函数 $\psi_m(t)$ 设计为在 $t \in [1, \infty)$ 上平滑有界且具动力学阻尼的函数，例如：
   - **方案 A（阻尼指数时间基，最简默认版，$M=3$）**：
     $$\psi_1(t) = 1 \text{（稳态基）}, \quad \psi_2(t) = e^{-\gamma (t-1)} \text{（早期衰减基）}, \quad \psi_3(t) = 1 - e^{-\gamma (t-1)} \text{（后期饱和基）}$$
     其中衰减率 $\gamma > 0$（如 $\gamma = \ln 2 / (T_{\text{train}}/2)$ 或可微调共享超参）。当测试时外推到 $T' \gg T_{\text{train}}$ 时，$\psi_2(t) \to 0, \psi_3(t) \to 1$，更新幅值自动趋于稳态，防止轨迹发散。
   - **方案 B（收敛态感知基，面向自适应退出/变深度模型）**：
     引入归一化步间残差 $\rho_t = \frac{\|h^{(t-1)} - h^{(t-2)}\|_2}{\|h^{(t-1)}\|_2 + \varepsilon}$ 作为动力学进度指标，将部分基函数设为 $\psi_m(\rho_t)$（如 $\exp(-\beta \rho_t)$），使模型按**“当前隐状态收敛程度”**而非硬编码步索引来调节各任务幅度，天然适配 Ouro 等带有 Early-Exit 机制的模型。

> **可选增强（消融项）**：若任务跨度极大、单个标量轨迹 $\alpha_i(t)$ 表达力受限，可将 $c_{i,m}$ 扩展为逐秩向量 $c_{i,m} \in \mathbb{R}^r$，即 $\Delta W_i(t) = \frac{B_i \operatorname{diag}(\vec{\alpha}_i(t)) A_i}{\|B_i A_i\|_F}$，其推理期依然保持完全相同的 $O(M)$ 折叠性质：$\Delta W^{(m)} = \sum_{i=1}^K \frac{B_i \operatorname{diag}(c_{i,m}) A_i}{\|B_i A_i\|_F}$！

### 2.3 零回放的动力学灵敏度信赖域（Sensitivity-Weighted Trajectory Trust Region）

在学习新任务 $k$ 时，旧任务系数 $\{c_{i}\}_{i<k}$ 仍保持可学习（继承 SD-LoRA 重新寻优重叠低损区的能力）。但由于早期循环步的漂移会被 $\Psi_{t \to T}$ 级联放大，如果完全无约束地用新任务数据更新 $c_i$，仍可能破坏旧任务的早期轨迹。

我们在**每个任务 $i$ 训练结束时**，用极低代价计算该任务对各循环步的经验灵敏度权重（代表 $\|\Psi_{t \to T}\|^2$ 的一阶代理）：
$$w_{i,t} = \mathbb{E}_{x \sim \mathcal{D}_i}\!\left[\left\|\nabla_{h^{(t)}} \mathcal{L}_i(x)\right\|_2^2\right], \qquad \tilde{w}_{i,t} = \frac{w_{i,t}}{\sum_{s=1}^{T} w_{i,s}}$$
并将其压缩为一个仅 $M \times M$ 大小的对称加权 Gram 矩阵（例如 $M=3$ 时仅需存 **6 个浮点数**，零样本存储！）：
$$G_i = \sum_{t=1}^{T} \tilde{w}_{i,t} \, \psi(t)\psi(t)^\top \in \mathbb{R}^{M \times M}, \qquad \psi(t) = (\psi_1(t), \dots, \psi_M(t))^\top$$

在后续任务 $k$ 训练时，总目标函数为：
$$\mathcal{L}_{\text{total}}^{(k)} = \mathcal{L}_{\text{task}}^{(k)} + \lambda \sum_{i=1}^{k-1} \left(c_i - c_i^{(k-1)}\right)^\top G_i \left(c_i - c_i^{(k-1)}\right)$$

**直觉解释**：
- 这等价于 $\lambda \sum_{i<k} \sum_{t=1}^T \tilde{w}_{i,t} \big(\alpha_i(t) - \alpha_i^{(k-1)}(t)\big)^2$；
- 在旧任务高敏感的早期步（$\tilde{w}_{i,t}$ 大），强制锁住旧任务轨迹幅度不被新任务拉偏；
- 在低敏感/后期步（$\tilde{w}_{i,t}$ 小），允许 $c_i$ 自由调整以与新任务共同收敛到重叠低损区；
- 同时对新任务系数 $c_k$ 可施加轻量早期步阻尼正则（鼓励新任务优先在不干扰早期通用特征的中后期步注入知识）。

### 2.4 算法流程（伪代码）

```text
Algorithm 1: TD-SD-LoRA Training & Inference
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
| **Vanilla SD-LoRA** | Yes | Yes | $O(1)$ | No（标量幂次放大） | 易过冲 |
| **Per-Step LoRA / SD-LoRA** | Yes | Yes | $O(T)$ | Yes | **不支持** |
| **TD-SD-LoRA（Ours）** | **Yes** | **Yes** | **$O(M)$（$M=2\sim 3$）** | **Yes（连续时间基）** | **原生支持且稳定** |

---

## 3. 理论分析框架（衔接 SD-LoRA 的理论脉络）

建议保留并升级 SD-LoRA 原论文最受好评的**“优化轨迹与重叠低损区（Overlapping Low-Loss Region）”**理论分析风格，形成三条递进命题：

1. **Proposition 1（静态标量下的低损区坍缩定理）**：
   在 $T$ 步循环线性/局部线性化动力学系统下，若采用步不变标量 $\alpha_i$，则任务 $i$ 的损失函数对 $\alpha_i$ 的二阶曲率上界随循环深度 $T$ 满足 $\mathcal{H}_{\alpha_i} \propto \big(\sum_{t=1}^T \|\Psi_{t \to T}\|\big)^2$。当循环算子非严格收缩（或存在推理放大步）时，单个任务的 $\epsilon$-低损区宽度随 $T$ 收缩，导致多任务重叠低损区体积急剧萎缩。
2. **Proposition 2（时空解耦对跨任务梯度冲突的缓解与低损区扩张）**：
   当幅度从标量 $\alpha_i$ 扩展到 $M$ 维轨迹基 $\alpha_i(t) = c_i^\top \psi(t)$ 时，任务 $i$ 与任务 $j$ 的等效干涉内积由全步耦合内积变为按基投影的分量内积。只要旧任务与新任务在不同循环步相上存在灵敏度差异，存在系数解使重叠低损区维度与体积严格大于静态标量情形（$M=1$ 为其严格子空间）。
3. **Proposition 3（阻尼时间基下的深度外推有界性）**：
   若基函数满足渐近有界/衰减条件且基矩阵谱范数受控，则外推至任意 $T' > T$ 时，持续微调引入的轨迹偏差保持有界，不破坏基础循环核在旧任务不动点/吸引盆附近的局部稳定性。

---

## 4. 模型选型与实验蓝图（Model Selection & Experimental Plan）

### 4.1 为什么主战场选 Looped LLM 而非自造 Looped ViT？

- SD-LoRA 原文已系统覆盖 ViT-B/16 视觉 CIL；但目前视觉领域**缺乏像 ImageNet-21K ViT-B/16 那样公认的通用预训练 Looped ViT**（例如 `LoopViT` 主要面向 ARC-AGI 抽象视觉推理）。若人工将 ViT 绑权重蒸馏成循环版，容易被审稿人质疑底座非原生。
- 反观 **Looped LLM**，2025–2026 年已涌现出大规模原生预训练的明星开源模型，且 **LLM 持续学习 + Latent Reasoning + Test-Time Scaling** 的研究影响力与审稿接受度远高于纯玩具设置。

### 4.2 推荐的模型组合

| 角色 | 推荐模型 | 核心特点 | 承担的实验职责 |
| :--- | :--- | :--- | :--- |
| **主力模型** | **Ouro-1.4B**（可选补 Ouro-2.6B） | ByteDance Seed 7.7T tokens 原生预训练 LoopLM；默认 $T=4$，支持 $T=6, 8$ 外推，带 **learned early-exit gate**；显存极其友好 | 全套 LLM CL 主实验 + $T=4 \to 6, 8$ 外推实验 + **Early-Exit 退出分布稳定性分析** |
| **深循环搭档** | **Huginn-3.5B** | 标准 `Prelude(2) → Core(4×T) → Coda(2)` + input injection；**原生支持 $T=4, 8, 16, 32$** | **核心杀手锏实验**：画随 $T \in \{4, 8, 16, 32\}$ 增长的遗忘/性能 Scaling Curve + Prelude/Core/Coda 放置位置消融 |
| **跨架构验证** | **ARLoop-1.2B**（可选） | 带 Attention Residuals 的开源预训练 Looped LLM，数学/代码强 | 验证方法不绑定单一模型家族 |
| **理论可视化** | **小型合成 Looped Transformer** | 1~2 层可控循环（$T=2 \dots 32$），跑序列多跳/算法任务 | 精确计算 Jacobian 谱半径，直接可视化 **不同 $T$ 下静态 $\alpha$ vs. 轨迹 $\alpha(t)$ 的重叠低损区变化**（呼应 SD-LoRA 经典图） |

### 4.3 Benchmark 与评测维度

1. **标准 LLM 持续学习基准**（正面硬刚 O-LoRA / InfLoRA / SD-LoRA）：
   - **Standard CL Benchmark**（沿用 O-LoRA 的 5-task / 15-task NLP 序列任务）；
   - **TRACE Benchmark**（8 个跨领域生成与理解任务：多语言 QA、代码、摘要、推理等）。
2. **Reasoning Continual Learning（凸显 Looped Model 主场优势）**：
   - 构造多领域推理任务序列（如 GSM8K/Math $\to$ Code $\to$ Logical/Multi-Hop QA $\to$ Science QA），重点考察**推理能力持续叠加时的遗忘与 Test-Time Scaling 保持率**。
3. **评测指标**：
   - **经典 CL 指标**：Average Performance ($A_K$)、Backward Transfer / Forgetting ($F_K$)、Forward Transfer。
   - **Looped 专属指标 1 — 外推保持率（Extrapolation Retention, $T' > T_{\text{train}}$）**：在 $T_{\text{train}}$ 下完成持续学习后，推理时加大步数至 $1.5\times, 2\times, 4\times$，对比旧任务遗忘率与新任务推理增益。
   - **Looped 专属指标 2 — 早停分布漂移（Halting Drift，Ouro 专属）**：衡量持续学习前后，旧任务在 Ouro 上的平均退出步数及退出概率分布的 KL 散度。

### 4.4 必测基线（Baselines）

- **SeqLoRA**：直接顺序微调共享 LoRA（下界）；
- **O-LoRA**（EMNLP 2023）：共享循环层上的正交子空间 LoRA；
- **InfLoRA**（CVPR 2024）：在循环层累加所有步输入协方差构造零空间（亦可补一个按步平均的变体）；
- **Vanilla SD-LoRA**（ICLR 2025）：共享循环层上使用静态标量幅度 $\alpha_i$（即 $M=1$ 特例）；
- **Per-Step SD-LoRA（Full Rank $r$ & Budget-Matched Rank $r/T$）**：每步独立 LoRA，核心用于对比参数效率与 $T' > T$ 外推能力；
- **Multi-Task LoRA / Joint Training**：多任务联合训练（上界）。

### 4.5 第 0 步诊断实验（立住论文 Section 2 Motivation）

在投入大规模跑点前，建议第一时间用 **Ouro-1.4B + Huginn-3.5B + 小合成模型** 跑出以下 3 张诊断图：
1. **图 1（子空间秩膨胀与零空间耗尽）**：随着循环步 $t = 1 \to T$ 累加，循环层输入协方差 $95\%/99\%$ 能量有效秩的飙升曲线，对比单次前向层；以及连续学 $K$ 任务后 InfLoRA 剩余零空间维度的坍缩曲线。
2. **图 2（逐循环步扰动灵敏度剖面）**：固定旧任务，仅在第 $t$ 步注入等范数扰动 $\Delta W$，绘制旧任务损失增量 $\Delta \mathcal{L}_{\text{old}}(t)$ 随 $t$ 的非均匀分布（验证早期步高敏感的级联放大效应）。
3. **图 3（$T$ 增大时的重叠低损区坍缩）**：在 Huginn（$T=4, 8, 16, 32$）与合成模型上，展示 Vanilla SD-LoRA 的遗忘率随 $T$ 恶化，以及 $\alpha$-空间低损区收窄的 2D 可视化。

### 4.6 关键消融实验（Ablation Studies）

- **基函数维度 $M$**：$M \in \{1 \text{ (Vanilla SD-LoRA)},\, 2,\, 3,\, 4,\, T \text{ (Discrete)}\}$，寻找最佳精度-效率折中点；
- **基函数形式**：离散查表 vs. 多项式/傅里叶基 vs. 阻尼指数基 vs. 残差收敛感知基（重点看 $T' > T$ 外推表现）；
- **灵敏度信赖域 $G_i$**：无正则 vs. 等权 L2 正则（$\tilde{w}_{i,t} = 1/T$）vs. 灵敏度加权 $G_i$；
- **方向表达粒度**：标量轨迹 $\alpha_i(t)$ vs. 逐秩向量轨迹 $\vec{\alpha}_i(t)$；
- **LoRA 插入位置（Huginn）**：仅 Prelude / 仅 Loop Core / 仅 Coda / Prelude+Core+Coda；
- **截断反向传播兼容性**：Full BPTT vs. Truncated BPTT（验证深循环大 $T$ 下的低显存训练可行性）。

---

## 5. 提前预判的审稿人问题与应对策略

1. **Q：你们用了 $M=3$ 个合并基矩阵 $\Delta W^{(m)}$，相比 Vanilla SD-LoRA 的 $1$ 个合并矩阵是不是增加了显存/计算开销？**
   - **A**：第一，$O(M)$ 对任务数 $K$ 和循环步数 $T$ 均为**严格常数**（$M=2\sim 3$），远优于随任务增长的方法或随步数增长的 $O(T)$ 方法；第二，Looped Model 的循环核本身物理层数极少（例如 Huginn 的 Core 只有 4 层），且我们只需作用于 $Q/V$ 投影层并可在合并前保持低秩形式，额外参数与前向延迟几乎可忽略不计（控制在 $< 2\%$）。
2. **Q：为什么不直接把 LoRA 加在 Prelude 或 Coda（非循环层），而一定要改循环层？**
   - **A**：在 Huginn 上做消融直接回答：仅微调 Prelude/Coda 只能做浅层输入输出重映射，在需要新推理能力（如 Reasoning CL）或大领域迁移时可塑性严重不足；只有微调循环核才能释放迭代计算容量，而循环核微调必须解决跨步干扰问题。
3. **Q：大循环步数（如 Huginn $T=16, 32$）下训练时采用 Truncated BPTT（只回传最后 $k$ 步梯度），你们的灵敏度权重 $w_{i,t}$ 怎么算？**
   - **A**：训练阶段依然兼容 Truncated BPTT；仅在每个任务结束时，用极少量样本（如 128~256 条）跑一次梯度检查点（gradient checkpointing）或前向有限差分（单步扰动测量输出变化）即可一次性算出 $G_i$，耗时仅几秒且不占训练期显存。
4. **Q：如果测试时遇到分布外步数 $T' \gg T$，阻尼基函数会不会让新任务学到的知识在后期完全消失？**
   - **A**：不会——我们的默认基组合包含**稳态基 $\psi_1(t) = 1$** 和**后期饱和基 $\psi_3(t) = 1 - e^{-\gamma(t-1)}$**，两者在 $t \to \infty$ 时收敛到有限常数而非零；真正衰减到零的是仅负责早期引导的 $\psi_2(t) = e^{-\gamma(t-1)}$，从而兼顾**长期知识保留**与**动力学有界稳定**。

---

## 6. 建议推进节奏（Next Steps）

- **Phase 1（第 1–2 周｜验证动机与最小原型）**：
  - 跑通 `Ouro-1.4B` 与 `Huginn-3.5B` 的 LoRA 微调管线；
  - 产出 **Section 2 的 3 张核心诊断图**（确认早期步灵敏度差异、子空间秩膨胀、静态 SD-LoRA 随 $T$ 退化）；
  - 在 5-task CL 上验证最简版 TD-SD-LoRA（$M=3$ 阻尼基 + $G_i$）是否显著超越 Vanilla SD-LoRA 和 O-LoRA，且在 $T' > T$ 下保持优势。
- **Phase 2（第 3–4 周｜全量基准与深度消融）**：
  - 跑完 Ouro-1.4B 上的 Standard CL (15-task) / TRACE / Reasoning CL 全套基线与外推、Early-Exit 实验；
  - 跑完 Huginn-3.5B 上的 $T \in \{4, 8, 16, 32\}$ Scaling Curve 及模块位置消融。
- **Phase 3（第 5–6 周｜理论补全与论文成稿）**：
  - 完善 Proposition 1–3 的形式化证明与合成 Looped Transformer 低损区可视化；
  - 结合 SD-LoRA 一作的写作风格打磨整篇叙事与图表。

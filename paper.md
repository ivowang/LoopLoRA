# 面向循环语言模型持续学习的谱分段 LoopLoRA

## 摘要

循环语言模型在不同深度反复调用同一组权重。顺序适配时，新加入的权重更新可以通过多轮传播改变旧任务的输出。我们提出谱分段 LoopLoRA，在冻结的循环核中为各任务学习有序的低秩奇异分解，并把相邻谱分量分配到连续轮次。任务结束后，使用当前任务的留出样本标定联合 Fisher 摘要，约束后续任务相对于历史模型的跨轮权重位移。各任务共享一个推理模型。在 Ouro-1.4B 的 TRACE 两条任务顺序上，五种方法使用相同的监督训练预算和种子 11。四轮完整测试中，LoopLoRA 在顺序 1 和 2 的最终均分为 56.26 和 56.75，BWT 为 −0.28 和 +0.48 个百分点。InfLoRA 的最终均分为 55.10 和 58.13。在同一面板上将推理深度由两轮增至四轮，LoopLoRA 的最终均分分别提高 5.73 和 5.37 个百分点，InfLoRA 分别提高 2.51 和 1.83 个百分点。

## 1. 引言

循环语言模型通过反复执行共享的 Transformer 层，把推理深度作为可控制的计算预算。同一个权重扰动在不同轮次面对不同的输入状态，也经过不同长度的后续传播。用于无回放持续学习的适配器因此面临两个选择。低秩更新应当在哪一轮作用，以及如何约束各轮更新在旧模型读出上的联合影响。本文使用已预训练的 Ouro，在冻结底座的条件下研究这两个选择。 [Ouro](https://arxiv.org/abs/2510.25741)

LoopLoRA 对每个投影的任务增量施加一个权重范数先验，把较大的奇异分量放在更早的循环。分段的总秩预算固定，给定同一 token 上下文，浅层读出执行同一适配轨迹的前缀。任务结束时，将不同轮次的旧任务梯度按投影拼接，估计跨轮联合敏感度。后续训练冻结历史谱段，并根据联合敏感度约束新加入的增量。本文的实验问题是，这套方法在相近的即时习得水平下能保留多少旧任务表现，以及优势在两轮读出上是否仍可见。

## 2. 相关工作

LoRA 冻结底座并以低秩因子学习权重增量。AdaLoRA 用奇异三元组表示更新，并依据信号重要性在各权重矩阵间分配秩。Relaxed Recursive Transformers 用截断 SVD 初始化放松权重共享的逐步适配器。Loop LoRA 为各轮分配独立的低秩更新，Loop Matrix 则学习轮次和低秩分量之间的混合矩阵。本文研究冻结循环核的顺序适配，按每个任务增量的实际奇异值确定分段，并用同一个历史摘要连接多个轮次。 [LoRA](https://arxiv.org/abs/2106.09685) · [AdaLoRA](https://arxiv.org/abs/2303.10512) · [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) · [Loop LoRA 与 Loop Matrix](https://arxiv.org/html/2610.40325#S3.SS3)

EWC 用 Fisher 信息约束对旧任务敏感的参数位移。O-LoRA 正则化新旧任务输入因子的重叠。InfLoRA 用 DualGPM 记忆历史输入空间，从其正交补选择当前任务的固定输入方向。SD-LoRA 冻结历史低秩方向并继续学习共享幅度。本文的保护对象是同一投影在多个轮次上的累计有效权重位移。TRACE 提供统一的生成式持续学习任务序列，用于比较适配后各阶段的语言任务表现。 [EWC](https://doi.org/10.1073/pnas.1611835114) · [O-LoRA](https://arxiv.org/abs/2310.14152) · [InfLoRA](https://arxiv.org/abs/2404.00228) · [SD-LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/92f43b1d33fae4aa1958f75317f0cec1-Paper-Conference.pdf) · [TRACE](https://arxiv.org/abs/2310.06762)

## 3. 方法

### 3.1 设定与有序谱分段

任务 $k=1,\ldots,K$ 顺序到达，训练时已知阶段边界。第 $k$ 个阶段读取当前任务的监督数据及标定子集，可访问已归档的适配器和统计量。评测和部署使用相同的模型，对任意任务由文本提示给定指令，无需按任务 ID 路由。我们冻结 Ouro 全部底座参数，仅适配循环核 24 层的 Q/V 投影，共 48 个。记投影 $\ell$ 的输入、输出维度为 $m_\ell,n_\ell$，底座权重为 $W_{\ell,0}$，训练轮数为 $T=4$。

对任务 $i$ 的投影 $\ell$，学习秩预算为 $r=8$ 的增量及其分段

$$
\begin{aligned}
Z_{i,\ell}
&=U_{i,\ell}\operatorname{diag}(\sigma_{i,\ell})V_{i,\ell}^{\top}, \\
U_{i,\ell}^{\top} U_{i,\ell}
&=V_{i,\ell}^{\top} V_{i,\ell}=I,\qquad
\sigma_{i,\ell,1}\ge\cdots\ge\sigma_{i,\ell,r}\ge0,\\
D_{i,\ell,t}
&=\sum_{j=2t-1}^{2t}\sigma_{i,\ell,j}u_{i,\ell,j}v_{i,\ell,j}^{\top},
\qquad 1\le t\le4.
\end{aligned}
$$

第 $k$ 个任务归档后，第 $t$ 轮的投影权重为 $W_{\ell,0}+\sum_{i=1}^{k}D_{i,\ell,t}$，其中 $t>4$ 时 $D_{i,\ell,t}=0$。同一投影在第 $t$ 轮仅施加对应的谱段。前 $t$ 段的矩阵和是 $Z_{i,\ell}$ 的最优秩至多 $2t$ 的 Frobenius 近似。单段的算子范数为 $\sigma_{i,\ell,2t-1}$，沿轮次非增。这是对每个任务、每个投影的权重范数先验。 [Eckart–Young](https://doi.org/10.1007/BF02288367)

对固定参考轨迹，设 $J_t$ 为第 $t$ 轮对输入状态的雅可比，$B_{\ell,t}$ 为该轮对投影权重的雅可比。小位移 $E_{\ell,t}$ 在深度 $d$ 产生的一阶状态响应为

$$
\delta h^{(d)}
=\sum_{t=1}^{d}J_d\cdots J_{t+1}\sum_{\ell}B_{\ell,t}[E_{\ell,t}]
+o(\|E\|).
$$

末轮的雅可比空乘积取恒等。这个关系给出建立跨轮约束的动机。投影输入、后续传播以及语言模型头共同影响各段的输出效应。奇异值较小的晚轮是否承担可识别的语义修正，仍是待验证的假设。

### 3.2 训练与谱坐标切换

每个任务开始时，在约 10% 的优化器更新内，用各轮共享的 LoRA 对当前增量热身。输入因子 $A$ 非零初始化，输出因子 $B$ 初始化为零。历史分支始终按已归档的谱段应用。热身后，用薄 QR 分解 $B=Q_BR_B$ 和 $A^\top=Q_AR_A$，再对 $r\times r$ 矩阵分解 $R_BR_A^\top=\widetilde U S\widetilde V^\top$。取 $U=Q_B\widetilde U$、$V=Q_A\widetilde V$，用 $T$ 倍的 $S$ 对角元素初始化 $\sigma$，同时清空优化器状态。

约 10% 的更新用于线性过渡。过渡系数 $\gamma$ 从 0 增至 1 时，第 $t$ 轮第 $j$ 个分量的系数为 $(1-\gamma)/T+\gamma\,\mathbf 1_{\{2t-1,2t\}}(j)$。在 $\gamma=0$ 处，每轮当前增量与热身结束的 $BA$ 等价。固定谱因子时，跨轮平均增量为 $Z/T$，硬分段的逐轮 Frobenius 均方根为均匀注入的 $\sqrt T$ 倍。余下约 80% 的更新采用硬分段 $\gamma=1$。谱坐标阶段对 FP32 因子执行 AdamW 更新，再以符号固定的薄 QR 恢复列正交，并以等权保序回归把 $\sigma$ 投影到非负降序锥。

监督目标 $\mathcal L_{\mathrm{CE}}^{(4)}+0.2\,\mathcal L_{\mathrm{CE}}^{(2)}$ 在一次四轮前向中从 Ouro 第 4 轮和第 2 轮的归一化状态经共享语言模型头计算。交叉熵仅计入移位后的目标 token。优化时对完整循环图反传。自第二个任务起，热身、过渡和硬分段均使用历史正则。

### 3.3 联合 Fisher 摘要与历史正则

任务 $i$ 结束时冻结其谱段。在其校准样本的目标位置，用教师强制构造前缀，并分别从阶段 $i$ 模型的深度 $d\in\{2,4\}$ 读出分布独立抽样 token。将每个抽样 token 的对数条件概率对各轮有效权重的梯度记为 $G_{\ell,t}^{(d)}\in\mathbb R^{n_\ell\times m_\ell}$。以 $G_\ell^{(d)}=[G_{\ell,1}^{(d)},\ldots,G_{\ell,4}^{(d)}]$ 横拼梯度，并对 $t>d$ 的块补零。输出通道取迹后的输入侧 Fisher 为

$$
K_{i,\ell}
=\tfrac12\sum_{d\in\{2,4\}}
\mathbb E_{i,d}\big[(G_\ell^{(d)})^\top G_\ell^{(d)}\big],
$$

其中期望按目标 token 计并包含模型抽样。非对角轮次块保留同一读出对不同轮次响应的相关性。

标定时，在同一投影的四轮共享随机 Rademacher 矩阵 $H\in\{-1,1\}^{n_\ell\times p}$，给每轮权重加入零值探针 $H M_t$，其中 $M_t$ 初值为零。探针梯度为 $H^\top G_{\ell,t}^{(d)}$，且 $\mathbb E[HH^\top]/p=I$。实现对同批抽样的对数概率求和，再对探针梯度拼接后的行计算二阶矩。条件独立抽样使跨 token 交叉项在期望中抵消。探针矩阵按投影、标定批和读出深度重采样。流式摘要累积至至少 $2q$ 行时保留前 $q$ 个右奇异方向及其尺度。最终用探针宽度、每个深度的实际目标 token 数和深度数归一化，存为秩至多 $q$ 的 $P_{i,\ell}\Lambda_{i,\ell}P_{i,\ell}^\top$。

令 $P_{i,\ell,t}$ 为 $P_{i,\ell}$ 的第 $t$ 个行块。阶段 $k$ 相对旧任务 $i$ 结束时的有效权重位移为 $E_{i,\ell,t}=\sum_{j=i+1}^{k}D_{j,\ell,t}$，其中当前任务 $k$ 的增量取该更新步的前向形式。总训练目标为

$$
\mathcal L_k
=\mathcal L_{\mathrm{CE}}^{(4)}+0.2\,\mathcal L_{\mathrm{CE}}^{(2)}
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

学习 $k$ 个任务后，每个投影每轮的累计适配秩至多为 $k r/T=2k$。以单 token、单投影计，前 $d$ 轮低秩附加计算规模为 $O(\min(d,T)\,k(r/T)(m_\ell+n_\ell))$，另计底座循环与读出。谱因子存储量为 $O(kr(m_\ell+n_\ell+1))$，用于续训的历史摘要另占 $O(kq(Tm_\ell+1))$。当前正则在每次更新中按锚点计算累计位移的低秩乘积，硬分段时每投影总计 $O(qrk^2(m_\ell+n_\ell))$。同一检查点的所有评测深度沿用同一谱段顺序。

## 4. TRACE 实验

谱分段 LoopLoRA 的统一 vLLM 复现沿用下述训练配方。两条顺序从冻结 Ouro 重新训练谱分段，各历史方法的原检查点同时在 vLLM 上重放。 [vLLM 复现入口](experiments/trace-spectral-vllm-seed11/README.md)

### 4.1 对比基线

顺序 LoRA 在每个 Q/V 投影上维护一组秩 8 的因子，第一次以 Kaiming-uniform 初始化输入因子，输出因子置零。取 $\alpha=r$，每轮使用同一个 $BA$ 增量。各阶段从上一阶段的适配器权重开始，在当前任务上继续更新同一组因子。 [LoRA](https://arxiv.org/abs/2106.09685) · [顺序训练设置](docs/studies/spectral-looplora/baselines.md#顺序-lora)

SD-LoRA 采用论文式（4）在 Ouro 上的生成式移植。对每个任务 $i$ 和投影 $\ell$ 学习单位 Frobenius 范数的方向 $\widehat Z_{i,\ell}=B_{i,\ell}A_{i,\ell}/\|B_{i,\ell}A_{i,\ell}\|_F$。配置为每任务每投影秩 8。在阶段 $k$，每个投影的增量为 $\sum_{i=1}^{k}\alpha_i \widehat Z_{i,\ell}$，在所有轮次复用。每任务用一个跨全部 Q/V 投影共享的实数幅度 $\alpha_i$。当前方向以非零因子初始化，新增幅度初始化为零，阶段起点保持既有函数。训练更新当前方向和全部已见任务的幅度，历史方向固定。监督目标使用共同的冻结词表头。静态增量在推理前合并至底座投影。作者发布的视觉版采用不同的方向归一化、初始化与训练设置。 [SD-LoRA 原文](https://arxiv.org/html/2501.13198v3#S3.SS2) · [移植与核验](docs/studies/spectral-looplora/sd-lora-audit.md)

O-LoRA 保存每个任务的输入、输出因子，训练当前任务时冻结已归档分支。每个投影在所有轮次使用各分支之和 $\sum_{i\le k}(32/r)B_{i,\ell}A_{i,\ell}$。采用发布实现的输入 dropout 0.1，并对新旧输入因子的交叉积加入逐元素 L1 损失，系数为 0.5。历史损失按旧任务与投影求和。发布版使用 L1，论文 Eq. 8 写为平方形式。 [O-LoRA 论文](https://arxiv.org/abs/2310.14152) · [发布版损失](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/uie_trainer_lora.py#L90-L109)

InfLoRA 在阶段开始时采集当前任务标定样本在四轮的非 padding 投影输入。对输入 Gram 矩阵 $C$ 计算 $PCP$，其中 $P$ 投影到 DualGPM 未保护的空间。取主特征方向构成冻结的输入因子，只优化零初始化的输出因子。阶段结束后合并增量，再以当前阶段模型重估标定激活及历史空间。采用论文的激活迹能量定义，阈值为 $0.95+0.05(i-1)/K$。四种基线共用冻结语言模型头，无需任务 ID。 [InfLoRA 论文](https://arxiv.org/html/2404.00228v3#S3.SS2.SSS2) · [Ouro 移植细节](docs/studies/spectral-looplora/baselines.md)

### 4.2 锁定配置与评测

底座为 `ByteDance/Ouro-1.4B` 的 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` 版本。TRACE 使用 `LLM-CL-Benchmark_5000` 发行数据，训练种子为 11，顺序 1 依次为 C-STANCE、FOMC、MeetingBank、Py150、ScienceQA、NumGLUE-cm、NumGLUE-ds 和 20Minuten。原论文附录的顺序 2 依次为 NumGLUE-cm、NumGLUE-ds、FOMC、20Minuten、C-STANCE、Py150、MeetingBank 和 ScienceQA。两条顺序和五种方法使用同一切分清单，其 SHA-256 为 `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531`。每任务选取至多 1,000 条监督样本，另从训练源留出至多 128 条用于校准。由于 FOMC 官方开发与测试记录重叠，FOMC 开发样本从训练源留出。开发评测排除与测试提示在 Unicode NFKC 规范化与空白折叠后相同的记录，测试评分沿用官方清单。 [固定模型版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) · [TRACE 论文](https://arxiv.org/abs/2310.06762) · [复现记录](docs/guides/reproduce-spectral-looplora.md)

共同设置为 48 个循环核 Q/V 投影、每任务每投影秩预算 8、五遍四轮训练以及有效批 16。微批最多 16 条且最多 8,192 个填充后 token，最大长度为 2,048，使用 BF16 前向、FP32 训练因子和非重入梯度检查点。所有方法用 AdamW，权重衰减为 0，梯度范数裁剪为 1，监督目标为四轮 CE 加 0.2 倍两轮 CE。

| 方法 | 学习率 | 方法特定设置 |
|---|---|---|
| 谱分段 LoopLoRA | 方向 0.0003，奇异值 0.0015 | 每轮秩 2，热身和过渡各约 10%，历史强度 0.1，探针宽度 8，摘要秩 24 |
| 顺序 LoRA | 输入与输出因子 0.0003 | 每个投影全程保持同一组秩 8 因子，缩放系数 8 |
| O-LoRA | 输入与输出因子 0.0003 | 正交强度 0.5，缩放系数 32，输入 dropout 0.1 |
| InfLoRA | 输出因子 0.0005 | 初始能量阈值 0.95，标定批 4，固定投影输入因子 |
| SD-LoRA | 方向 0.001，共享幅度 0.008 | 同一任务的幅度跨所有投影共享 |

在 C-STANCE → FOMC 开发序列上，按深度 4 的即时均分与第二阶段终点均分的等权平均选择配方。LoopLoRA 与 SD-LoRA 先运行三遍训练，再匹配到五遍。顺序 LoRA、O-LoRA 与 InfLoRA 各在五遍预算下比较两组学习率。各方法在对应正式测试前锁定配置。顺序 2 沿用同一组配方与训练种子。阶段随机数按 `11 × 1009 + stage` 生成，任务换位时改变了批次分组。 [原两臂开发选择](experiments/trace-order1-seed11/development/dev-selection.json) · [O-LoRA 与 InfLoRA 开发选择](experiments/trace-order1-seed11/development/baseline-selection.json) · [顺序 LoRA 开发选择](experiments/trace-order1-seed11/development/lora-selection.json)

评测采用固定深度的贪心生成。各方法使用相同的提示、批次协议和任务指标。深度 4 的完整测试覆盖 7,794 条。以评测种子 3417 在每任务测试集中固定抽取至多 256 条，形成共 1,817 条的浅深配对面板。深度 2 使用该面板，深度 4 同时记录面板得分。两个深度均在阶段 0 和 8 评测全部任务。中间阶段在深度 4 评测当期及下一任务，深度 2 还评测此前已见任务。任务指标转换为 0–100 分后作宏平均。设 $P_{k,i}^{(d)}$ 为深度 $d$ 下第 $k$ 阶段后任务 $i$ 的得分，最终均分 $A$、即时习得 $I$ 与后向迁移 BWT 分别为

$$
A(d)=\frac{1}{K}\sum_i P_{K,i}^{(d)},\qquad
I(d)=\frac{1}{K}\sum_i P_{i,i}^{(d)},\qquad
\operatorname{BWT}(d)=\frac{1}{K-1}\sum_{i<K}\big(P_{K,i}^{(d)}-P_{i,i}^{(d)}\big).
$$

BWT 用百分点表示，本文取前 $K-1$ 项已学任务的平均变化。配对报告也列出 TRACE 原文以 $K$ 为分母的变体 $\operatorname{BWT}_{\mathrm{TRACE}}=(K-1)\operatorname{BWT}/K$。净习得以同一任务学习前后的得分差度量，先取 $P_{i,i}^{(d)}-P_{i-1,i}^{(d)}$ 再对任务平均。 [TRACE 指标定义](https://arxiv.org/html/2310.06762#S3) · [两顺序配对报告](experiments/trace-order2-seed11/report/paired-orders.md)

### 4.3 原始 Transformers 结果

#### 顺序 1

| 评测 | 方法 | 最终均分 ↑ | 即时习得 ↑ | BWT（百分点）↑ |
|---|---|---:|---:|---:|
| 深度 4，完整测试 | 顺序 LoRA | 39.05 | **57.77** | −21.40 |
| 深度 4，完整测试 | O-LoRA | 51.23 | 56.63 | −6.17 |
| 深度 4，完整测试 | InfLoRA | 55.10 | 55.81 | −0.81 |
| 深度 4，完整测试 | SD-LoRA | 22.72 | 56.60 | −38.72 |
| 深度 4，完整测试 | 谱分段 LoopLoRA | **56.26** | 56.51 | **−0.28** |
| 深度 2，配对面板 | 顺序 LoRA | 38.53 | **54.04** | −17.72 |
| 深度 2，配对面板 | O-LoRA | 47.16 | 52.48 | −6.08 |
| 深度 2，配对面板 | InfLoRA | **52.65** | 52.15 | **0.58** |
| 深度 2，配对面板 | SD-LoRA | 19.83 | 48.21 | −32.43 |
| 深度 2，配对面板 | 谱分段 LoopLoRA | 49.96 | 50.07 | −0.13 |

四轮完整测试中，顺序 LoRA 的即时习得均分最高，比谱分段 LoopLoRA 高 1.26 个百分点。谱分段 LoopLoRA 的最终均分和 BWT 最高，分别比顺序 LoRA 高 17.21 和 21.11 个百分点，比最强基线 InfLoRA 高 1.16 和 0.53 个百分点。顺序 LoRA 在 FOMC 的回落最大，从习得时的 68.95 降到训练终点的 10.08。差值按舍入前的分数计算。 [逐阶段得分与配对审计](docs/studies/spectral-looplora/order-1.md)

两轮面板上，InfLoRA 的最终均分为 52.65，BWT 为 +0.58 个百分点，分别高出 LoopLoRA 2.69 和 0.71 个百分点。顺序 LoRA 的即时习得均分最高，为 54.04，最终均分为 38.53，BWT 为 −17.72 个百分点。在同一配对面板上，从两轮增加至四轮的最终均分增量分别为 LoopLoRA 的 5.73、InfLoRA 的 2.51 和顺序 LoRA 的 0.08 个百分点。 [配对面板结果](docs/studies/spectral-looplora/order-1.md#同一面板上的深度比较)

SD-LoRA 的最大回退发生在最后训练 20Minuten 时。七个历史更新的合计 Frobenius 范数降低 59.52%。保留终点检查点的全部方向与最后任务幅度，只恢复前七个历史幅度，四轮同一面板上的旧任务均分由 19.39 回到 43.68，挽回最后阶段约 82% 的跌幅。 [SD-LoRA 检查点诊断](docs/studies/spectral-looplora/sd-lora-audit.md#共享幅度干预)

| 方法 | SFT 时间（min） | 标定时间（min） | 峰值分配显存（GiB） | 最终训练状态（MiB） |
|---|---:|---:|---:|---:|
| 顺序 LoRA | 114.40 | 0.00 | 10.67 | 6.00 |
| O-LoRA | 131.78 | 0.00 | 10.69 | 48.00 |
| InfLoRA | 113.69 | 4.34 | 11.34 | 111.50 |
| SD-LoRA | 125.81 | 0.00 | 10.72 | 48.00 |
| 谱分段 LoopLoRA | 132.63 | 10.56 | 10.84 | 336.05 |

计时和显存在 NVIDIA A800-SXM4-40GB 上记录，显存为训练及标定中分配量的峰值。最终训练状态包含续训所需的适配器张量与历史统计。LoopLoRA 每阶段可训练参数为 1,573,248，顺序 LoRA 和 O-LoRA 均为 1,572,864，SD-LoRA 为 1,572,864 加当期累计任务数。顺序 LoRA 的累计适配秩始终为 8，训练状态中的适配器张量保持在 6 MiB。InfLoRA 的 48 个投影均使用 8 个有效输入方向，输入因子固定，每阶段训练 786,432 个参数。LoopLoRA 的第四谱段在各阶段均有 96 个非零奇异值，Fisher 摘要保留的输入侧迹比例为 73.96% 至 88.99%。 [训练与资源审计](docs/studies/spectral-looplora/order-1.md#训练与校验)

#### 顺序 2

| 评测 | 方法 | 最终均分 ↑ | 即时习得 ↑ | BWT（百分点）↑ |
| --- | --- | --- | --- | --- |
| 深度 4，完整测试 | 顺序 LoRA | 31.93 | **59.05** | −31.00 |
| 深度 4，完整测试 | O-LoRA | 36.15 | 58.69 | −25.76 |
| 深度 4，完整测试 | InfLoRA | **58.13** | 58.14 | −0.01 |
| 深度 4，完整测试 | SD-LoRA | 22.41 | 57.52 | −40.12 |
| 深度 4，完整测试 | 谱分段 LoopLoRA | 56.75 | 56.33 | **0.48** |
| 深度 2，配对面板 | 顺序 LoRA | 29.41 | 55.60 | −29.94 |
| 深度 2，配对面板 | O-LoRA | 34.85 | 54.07 | −21.97 |
| 深度 2，配对面板 | InfLoRA | **55.79** | **55.85** | −0.06 |
| 深度 2，配对面板 | SD-LoRA | 20.70 | 53.29 | −37.24 |
| 深度 2，配对面板 | 谱分段 LoopLoRA | 51.68 | 51.32 | **0.41** |

四轮完整测试中，InfLoRA 的最终均分为 58.13，比 LoopLoRA 高 1.38 个百分点。LoopLoRA 比自身在顺序 1 的结果高 0.49 个百分点。顺序 2 的四轮 BWT 为 LoopLoRA 的 +0.48 和 InfLoRA 的 −0.01 个百分点。两轮配对面板中，InfLoRA 的最终均分为 55.79，LoopLoRA 为 51.68。在同一面板上将推理深度从两轮增加到四轮时，两者的最终均分分别提高 1.83 和 5.37 个百分点。 [顺序 2 阶段得分](docs/studies/spectral-looplora/order-2.md) · [两顺序配对结果](experiments/trace-order2-seed11/report/paired-orders.md)

## 5. 讨论与局限

结果来自 Ouro-1.4B 上配对的两个任务顺序和同一个种子，比较覆盖五套完整方法。BWT 对每个顺序分别排除其末任务。各方法在每任务每投影的秩预算相同，顺序 LoRA 的累计适配秩固定，其他方法随任务保留额外分量。谱段顺序、历史保护和优化参数各自对保持差异的贡献仍待机制对照识别。分段反序或固定置换、预算匹配的独立逐轮适配、联合与逐轮 Fisher，以及 SD-LoRA 历史幅度冻结，可以分别检验这些因素。深度证据限于两轮和四轮固定读出。待验证的范围还包括更深循环、自适应退出、其他任务顺序与底座，以及较长上下文下的表现。 [正式结果与适用范围](docs/studies/spectral-looplora/order-1.md) · [顺序 2 结果](docs/studies/spectral-looplora/order-2.md)

正式配方由开发数据选择，项目更早的探索已接触部分 TRACE 官方测试数据，因此这里报告已接触测试集背景下的两条配对轨迹。沿用的冻结参考已核对测试样本 ID 和计数，其原评测器含未提交改动，缺少源码指纹。依赖冻结参考的前向迁移和深度调整分数承继这一来源限制。各批正式评测的模型快照、依赖摘要与评分样本一致。用 O-LoRA 和 InfLoRA 的评测器重放原两臂的 20 个单元时，分数与原归档一致。 [数据与评测来源](docs/guides/reproduce-spectral-looplora.md) · [跨版本重放核验](experiments/trace-order1-seed11/logs/validation/baselines-old-checkpoint-replay.json) · [两顺序源码核验](experiments/trace-order2-seed11/logs/validation/source-alignment-review.md)

另在相同数据和训练预算下，将谱分段限制在 InfLoRA 选出的输入子空间中，用 DualGPM 保护历史方向。与同顺序的静态 InfLoRA 相比，两条顺序的四轮最终均分分别下降 1.05 和 0.69 个百分点，两轮分别下降 4.89 和 3.27 个百分点。两轮的即时习得差距与最终差距接近。谱分段可以在保留输入子空间约束的条件下训练和推理。 [组合方法](docs/studies/spectral-inflora/method.md) · [两顺序配对结果](docs/studies/spectral-inflora/README.md)

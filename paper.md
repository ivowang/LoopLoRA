# 面向循环语言模型持续学习的谱分段 LoopLoRA

## 摘要

循环语言模型在不同深度反复调用同一组权重。顺序适配时，新加入的权重更新通过多轮传播改变旧任务的输出。我们提出谱分段 LoopLoRA，为每项任务学习有序的低秩奇异分解，将相邻谱分量分配给连续轮次，并在后续训练中用跨轮联合 Fisher 摘要约束对历史输出敏感的权重位移。我们在 Ouro-1.4B 上以四轮训练和推理比较七种方法，覆盖 TRACE 八项任务与 CRG Algorithmic 十项任务。LoopLoRA 在 TRACE 的最终 OP 为 56.97，InfLoRA 为 54.95。在 CRG 上，两者的最终宏平均 pass@1 分别为 35.68% 与 43.60%。相对 InfLoRA 的最终分差主要来自各任务刚学完时的分数差，后续分数变化也有贡献。

## 1. 引言

循环语言模型通过反复执行共享的 Transformer 层，把推理深度作为可控制的计算预算。同一个权重扰动在不同轮次面对不同的输入状态，也经过不同长度的后续传播。用于无回放持续学习的适配器因此面临两个选择。低秩更新应当在哪一轮作用，以及如何约束各轮更新在旧模型读出上的联合影响。本文使用已预训练的 Ouro，在冻结底座的条件下研究这两个选择。 [Ouro](https://arxiv.org/abs/2510.25741)

LoopLoRA 对每个投影的任务增量施加一个权重范数先验，把较大的奇异分量放在更早的循环。分段的总秩预算固定，给定同一 token 上下文，浅层读出执行同一适配轨迹的前缀。任务结束时，将不同轮次的旧任务梯度按投影拼接，估计跨轮联合敏感度。后续训练冻结历史谱段，并根据联合敏感度约束新加入的增量。本文的实验问题是，这套方法在相近的即时习得水平下能保留多少旧任务表现，以及优势在两轮读出上是否仍可见。

## 2. 相关工作

LoRA 冻结底座并以低秩因子学习权重增量。AdaLoRA 用奇异三元组表示更新，并依据信号重要性在各权重矩阵间分配秩。Relaxed Recursive Transformers 用截断 SVD 初始化放松权重共享的逐步适配器。Loop LoRA 为各轮分配独立的低秩更新，Loop Matrix 则学习轮次和低秩分量之间的混合矩阵。本文研究冻结循环核的顺序适配，按每个任务增量的实际奇异值确定分段，并用同一个历史摘要连接多个轮次。 [LoRA](https://arxiv.org/abs/2106.09685) · [AdaLoRA](https://arxiv.org/abs/2303.10512) · [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) · [Loop LoRA 与 Loop Matrix](https://arxiv.org/html/2610.40325#S3.SS3)

EWC 用 Fisher 信息约束对旧任务敏感的参数位移。O-LoRA 正则化新旧任务输入因子的重叠。InfLoRA 用 DualGPM 记忆历史输入空间，从其正交补选择当前任务的固定输入方向。SD-LoRA 冻结历史低秩方向并继续学习共享幅度。本文的保护对象是同一投影在多个轮次上的累计有效权重位移。TRACE 提供统一的生成式持续学习任务序列，用于比较适配后各阶段的语言任务表现。 [EWC](https://doi.org/10.1073/pnas.1611835114) · [O-LoRA](https://arxiv.org/abs/2310.14152) · [InfLoRA](https://arxiv.org/abs/2404.00228) · [SD-LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/92f43b1d33fae4aa1958f75317f0cec1-Paper-Conference.pdf) · [TRACE](https://arxiv.org/abs/2310.06762)

## 3. 方法

### 3.1 设定与有序谱分段

任务 $k=1,\ldots,K$ 顺序到达，训练时已知阶段边界。第 $k$ 个阶段读取当前任务的监督数据及标定子集，可访问已归档的适配器和统计量。评测和部署使用相同的模型，对任意任务由文本提示给定指令，无需按任务 ID 路由。我们冻结 Ouro 全部底座参数，仅适配循环核 24 层的 Q/V 投影，共 48 个。记投影 $\ell$ 的输入、输出维度为 $m_\ell,n_\ell$，底座权重为 $W_{\ell,0}$，训练轮数为 $T=4$。

对任务 $i$ 的投影 $\ell$，学习总秩为 $r$ 的增量，满足 $r$ 可被 $T$ 整除。令 $b=r/T$，第 $t$ 轮分配的谱分量索引为 $\mathcal I_t=\{(t-1)b+1,\ldots,tb\}$。第 4 节取 $r=8$，第 5 节取 $r=32$。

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

评测采用固定深度的贪心生成，共用 vLLM 0.18.0、冻结 Ouro 参考、提示、生成上限和任务指标。深度 4 的完整测试覆盖 7,794 条。以评测种子 3417 在每任务测试集中固定抽取至多 256 条，形成共 1,817 条的配对子集。深度 2 使用该子集，深度 4 同时记录其得分。在阶段 0 及每个训练阶段结束后，两深度均评测全部八项任务。任务指标转换为 0–100 分后作宏平均。设 $P_{k,i}^{(d)}$ 为深度 $d$ 下第 $k$ 阶段后任务 $i$ 的得分，最终均分 $A$、即时习得 $I$ 与后向迁移 BWT 分别为

$$
A(d)=\frac{1}{K}\sum_i P_{K,i}^{(d)},\qquad
I(d)=\frac{1}{K}\sum_i P_{i,i}^{(d)},\qquad
\operatorname{BWT}(d)=\frac{1}{K-1}\sum_{i<K}\big(P_{K,i}^{(d)}-P_{i,i}^{(d)}\big).
$$

BWT 用百分点表示，本文取前 $K-1$ 项已学任务的平均变化。配对报告也列出 TRACE 原文以 $K$ 为分母的变体 $\operatorname{BWT}_{\mathrm{TRACE}}=(K-1)\operatorname{BWT}/K$。净习得以同一任务学习前后的得分差度量，先取 $P_{i,i}^{(d)}-P_{i-1,i}^{(d)}$ 再对任务平均。 [TRACE 指标定义](https://arxiv.org/html/2310.06762#S3) · [两顺序配对报告](experiments/trace-order2-seed11/report/paired-orders.md)

### 4.3 统一 vLLM 评测结果

主表采用重新训练的谱分段 LoopLoRA，与四个基线的原训练检查点共享冻结参考。最终均分及即时习得采用百分制，BWT 用百分点表示。 [顺序 1 阶段矩阵](docs/studies/spectral-looplora/vllm-order-1.md) · [顺序 2 阶段矩阵](docs/studies/spectral-looplora/vllm-order-2.md)

#### 四轮完整测试

| 方法 | 顺序 1 最终 | 顺序 1 即时 | 顺序 1 BWT | 顺序 2 最终 | 顺序 2 即时 | 顺序 2 BWT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 谱分段 LoopLoRA | **56.52** | 56.05 | **+0.54** | 56.87 | 56.57 | **+0.34** |
| InfLoRA | 54.95 | 55.86 | −1.03 | **58.09** | 58.34 | −0.28 |
| O-LoRA | 51.17 | 56.51 | −6.10 | 36.14 | 58.70 | −25.78 |
| 顺序 LoRA | 38.82 | **57.93** | −21.83 | 31.83 | **59.23** | −31.32 |
| SD-LoRA | 22.50 | 56.71 | −39.09 | 22.47 | 57.55 | −40.10 |

以 InfLoRA 为参照，顺序 1 和 2 的最终均分差分别为 +1.57 和 −1.22 个百分点，BWT 差为 +1.57 和 +0.63 个百分点。LoopLoRA 在两个顺序的 BWT 为 +0.54 和 +0.34 个百分点。

#### 两轮配对子集

| 方法 | 顺序 1 最终 | 顺序 1 即时 | 顺序 1 BWT | 顺序 2 最终 | 顺序 2 即时 | 顺序 2 BWT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 谱分段 LoopLoRA | 49.33 | 49.74 | −0.48 | 51.36 | 51.64 | −0.32 |
| InfLoRA | **52.78** | 52.08 | **+0.80** | **55.99** | **55.79** | **+0.22** |
| O-LoRA | 47.17 | 52.56 | −6.17 | 35.03 | 53.98 | −21.65 |
| 顺序 LoRA | 38.16 | **54.04** | −18.15 | 28.93 | 55.61 | −30.50 |
| SD-LoRA | 19.87 | 48.54 | −32.76 | 20.78 | 53.25 | −37.10 |

在同一 1,817 条样本上将推理从两轮增至四轮，LoopLoRA 的最终均分变化为 +5.93 和 +5.64 个百分点，InfLoRA 的变化为 +2.47 和 +1.73 个百分点。 [五方法配对深度比较](docs/studies/spectral-looplora/README.md#同一子集上的深度增量)

#### 训练和评测复现

两条新训练轨迹各有 2,220 次更新和 2,199,155 个监督 token，逐阶段匹配各自的历史训练计数。对照原检查点在同一 vLLM 后端的重放，主表四项最终宏平均分最多相差 0.46 个百分点。新训练的顺序 1 前两阶段及顺序 2 前三阶段的适配器和 Fisher 摘要与原检查点逐张量一致，之后出现数值差异。 [新旧训练核验](experiments/trace-spectral-vllm-seed11/review.md) · [逐项分差](experiments/trace-spectral-vllm-seed11/report/summary.md) · [原始 Transformers 结果](docs/studies/spectral-looplora/transformers-results.md)

## 5. TRACE 与 CRG 的七方法对照

在冻结的 Ouro-1.4B 上比较顺序 LoRA、O-LoRA、SD-LoRA、InfLoRA、HiDe-Prompt、CODA-Prompt 和谱分段 LoopLoRA。所有方法使用种子 11、四轮训练与推理和 vLLM 0.18.0 贪心解码。Ours 使用总秩 32 的硬分段，每轮分配至多 8 个新增谱方向，联合 Fisher 标定读出取深度 2 和 4。四种 LoRA 基线在各轮共享最多 8 个当前任务方向。本文分别报告当前可训练参数和历阶段累计状态大小。 [秩 32 配方](docs/studies/spectral-rank32/README.md) · [七方法实验协议](experiments/trace-crg-seven-methods-seed11/README.md)

TRACE 使用官方顺序 1 和完整八项任务，每阶段最多 1,000 条训练数据，训练五遍，保留四轮主损失和权重为 0.2 的两轮辅助损失。CRG 使用 Algorithmic 发布顺序的十项任务，在固定生成的 Reasoning Gym 划分上做监督微调。每阶段用 1,600 条训练数据训练三遍，监督使用第四轮输出，评测用仓库中固定的格式与答案校验器。每个阶段完成后，在全部任务上使用同一测试样本和每任务生成上限评测，分别覆盖 7,794 条 TRACE 和 4,000 条 CRG 测试样本。TRACE 报告逐任务原指标缩放后的宏平均 OP，CRG 报告逐题判定的宏平均 pass@1。 [TRACE](https://arxiv.org/abs/2310.06762) · [CRG Algorithmic](https://arxiv.org/html/2608.18574v3#A1) · [CRG 数据审计](experiments/crg-algorithmic-seed11/README.md)

两个 prompt 基线共用 32 个可学习连续输入位置，保留原始文本和解码预算。路由查询取冻结 Ouro 四轮后最后一个有效指令位置的状态。CODA-Prompt 对各已引入分量计算 $w_i=\cos(q\odot A_i,K_i)$ 并组合 $\sum_iw_iP_i$。每任务新增一组分量，对历史空间正交初始化，训练时冻结历史分量并保留其组合贡献。HiDe-Prompt 对当前任务使用历史 prompt 均值与新 prompt 的可训练组合，以因果 CE 和源位置对比正则优化。它用冻结查询的高斯统计回放拟合任务推断器，用带 prompt 的目标 token 预测位置建立统计并回放，校准共享词表残差。评测路由只依赖待解指令。两个移植版本采用自回归输入和词表预测。 [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [复现细节](experiments/trace-crg-seven-methods-seed11/README.md)

### 5.1 主结果

即时分数取每个任务刚学完时的测试分数后作宏平均。BWT 表示前 $K-1$ 项任务从刚学完到训练结束的平均变化。FWT 取第 2 至第 $K$ 项任务的学习前分数与冻结底座分数的平均差。BWT 和 FWT 均以百分点计。两个 prompt 方法均为 Ouro 上的生成式移植。 [汇总、评测来源和参数预算](experiments/trace-crg-seven-methods-seed11/report/summary.md)

| 方法 | TRACE 最终 OP | TRACE 即时 | TRACE BWT | CRG 最终 pass@1 | CRG 即时 | CRG BWT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 38.82 | 57.93 | -21.83 | 26.78 | 45.50 | -20.81 |
| O-LoRA | 51.17 | 56.51 | -6.10 | 24.30 | 46.23 | -24.36 |
| SD-LoRA | 22.50 | 56.71 | -39.09 | 23.55 | 39.53 | -17.75 |
| InfLoRA | 54.95 | 55.86 | -1.03 | **43.60** | 43.93 | -0.36 |
| HiDe-Prompt | 51.53 | 52.17 | -0.74 | 25.95 | 26.85 | -1.00 |
| CODA-Prompt | 33.58 | 49.84 | -18.58 | 10.18 | 27.20 | -18.92 |
| Ours | **56.97** | 57.58 | -0.70 | 35.68 | 38.00 | -2.58 |

在 TRACE 上，LoopLoRA 的最终 OP 比排名第二的 InfLoRA 高 2.02 个百分点。即时分数差贡献 1.72 个百分点，按全部任务平均的后续分数变化差贡献 0.30 个百分点。LoopLoRA 学习前的得分整体更高，FWT 为 +19.33 个百分点，InfLoRA 为 +4.17。两者的净习得分别为 30.79 和 42.34 个百分点。CRG 上，InfLoRA 的最终 pass@1 最高。LoopLoRA 排第二，落后 7.93 个百分点，其中即时分数差占 5.93 个百分点，后续分数变化差占 2.00 个百分点。LoopLoRA 与 InfLoRA 在 CRG 上的净习得分别为 36.85 和 35.98 个百分点，FWT 分别为 +1.28 和 +8.83。 [TRACE 七张阶段矩阵](experiments/trace-crg-seven-methods-seed11/report/trace-matrices.md) · [CRG 七张阶段矩阵](experiments/trace-crg-seven-methods-seed11/report/crg-matrices.md)

HiDe-Prompt 在 CRG 的即时均分为 26.85，BWT 为 −1.00 个百分点。顺序 LoRA 的对应值是 45.50 和 −20.81，终点 pass@1 分别为 25.95% 和 26.78%。CODA-Prompt 在两套任务流分别取得 49.84 和 27.20 的即时均分，BWT 分别为 −18.58 和 −18.92 个百分点。 [各方法的阶段分数与计分依据](experiments/trace-crg-seven-methods-seed11/report/summary.md)

七方法对照包含 14 张完整训练阶段矩阵和 1,148 个任务分数。五条新增轨迹从相同的冻结底座训练，九条兼容轨迹复用已核验的四轮评测。所有可用的逐例生成均按相同测试样本和计分规则重算。历史 TRACE 轨迹的可用归档为分数和样本序列摘要。 [复用核验](experiments/trace-crg-seven-methods-seed11/report/reuse-audit.json) · [完整计分与文件摘要](experiments/trace-crg-seven-methods-seed11/report/summary.json)

## 6. 讨论与局限

第 4 节比较了两条 TRACE 顺序上的总秩 8 配方，其训练超参按开发集选择。第 5 节在两个 benchmark 上各比较一个顺序与种子。两个 prompt 移植的学习率按前两任务的开发集分数选择。Ours 使用此前依据 TRACE 测试表现选定的总秩 32 谱分段配方。这一历史选择也适用于七方法主表。七方法对照匹配各任务的监督预算与解码协议，峰值可训练参数、累计状态和路由计算随方法而异。两个 prompt 基线在首次处理新指令时需要额外的一次四轮查询前向，实验中对该读出作共享缓存。谱段顺序、历史保护和优化参数各自对保持差异的贡献仍待机制对照识别。现有深度证据来自固定读出。更深循环、自适应退出、其他任务顺序与底座，以及较长上下文仍需进一步验证。 [两顺序 vLLM 结果](docs/studies/spectral-looplora/README.md) · [七方法协议](experiments/trace-crg-seven-methods-seed11/README.md)

项目更早的探索已接触部分 TRACE 官方测试数据，两组 TRACE 报告均应在这一背景下解读。第 4 节的冻结参考从锁定的 Ouro 快照重新生成，并与该节的 vLLM 轨迹核对模型、评测器、样本 ID 和样本数量。原始 Transformers 评测作为同检查点的历史比较，其冻结参考的源码指纹不可用。 [vLLM 核验与归档](experiments/trace-spectral-vllm-seed11/README.md) · [历史评测来源](docs/guides/reproduce-spectral-looplora.md)

另在相同数据和训练预算下，将谱分段限制在 InfLoRA 选出的输入子空间中，用 DualGPM 保护历史方向。与同顺序的静态 InfLoRA 相比，两条顺序的四轮最终均分分别下降 1.05 和 0.69 个百分点，两轮分别下降 4.89 和 3.27 个百分点。两轮的即时习得差距与最终差距接近。谱分段可以在保留输入子空间约束的条件下训练和推理。 [组合方法](docs/studies/spectral-inflora/method.md) · [两顺序配对结果](docs/studies/spectral-inflora/README.md)

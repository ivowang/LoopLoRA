# 跨轮预测残差 LoRA 实验方案

**第一步已完成。** [结果总览](../../../experiments/cross-loop-prediction-seed11/report/overview.md) · [18 页主图](../../../experiments/cross-loop-prediction-seed11/report/figures/mechanism.pdf) · [6 页补充图](../../../experiments/cross-loop-prediction-seed11/report/resolution/supplement.pdf) · [梯度分解](../../../experiments/cross-loop-prediction-seed11/report/gradient.md) · [实现与复算](../../../experiments/cross-loop-prediction-seed11/README.md)。第二步训练待讨论。Final Fisher 和 Multi-depth Fisher 仍为基线。

[文档索引](../../README.md) · [预测器与评测协议](protocol.md) · [基线矩阵](../../README.md#主结果与阶段矩阵) · [既有冻结检查点干预](../../../experiments/loop-interventions-seed11/report/overview.md)

## 要验证的假设

旧任务和新任务可能使用相同的表征方向，却以不同的方式沿这些方向演化。如果上一轮状态能够预测旧任务在下一轮的响应，预测误差中可能保留对新任务有用的信号。

**核心判据是相同旧任务代价下，新任务能多学多少。** 旧任务的残差下降只能说明预测有效。还要排除新旧任务一起衰减、首轮少写一次、固定做差已经足够、配对关系无关这四种解释。

## 候选方法

以同一序列、同一 token 位置、同一个物理 Q 或 V 投影为单位。$d$ 表示循环轮次，$k$ 表示任务阶段。$x_d$ 是该投影的实际输入，$z_{k,d}=A_kx_d$ 是秩 8 的低维状态。

第一个任务没有历史，使用现有逐任务无 Fisher 基线的首阶段普通 LoRA。此后每个新分支第一轮只记录 $z_{k,1}$，从第二轮开始写入

$$
\Delta y_{k,d}=B_k(z_{k,d}-R_k z_{k,d-1}),\qquad d=2,\ldots,D.
$$

$R_k$ 是用前 $k-1$ 个任务的相邻轮次统计量估出的 $8\times8$ 线性预测器。每个投影单独求解，各相邻轮次共享。训练只优化 $A_k,B_k$，只监督末轮。旧分支按原有规则参与每一轮，参数冻结，状态随当前输入重新计算。推理无需任务编号。

首轮始终执行底座和已生效的历史更新。“只观察”仅指从第二项任务起新增的分支在第一轮没有输出。首任务的分支在后续各阶段仍作用于全部轮次。

## 对照与归因

| 设置 | 新分支在第一轮 | 第 2 至 $D$ 轮送入 $B_k$ 的量 | 要回答的问题 |
|---|---|---|---|
| 全轮状态，复用无 Fisher 轨迹 | 写入 | $z_d$ | 逐任务追加 LoRA 的参照 |
| 首轮只观察 | 记录 | $z_d$ | 少写一次有多少影响 |
| 固定差分 | 记录 | $z_d-z_{d-1}$ | 相邻轮直接做差是否足够 |
| 打乱配对 | 记录 | $z_d-R_{\rm shuffle}z_{d-1}$ | 历史输入的边缘分布是否足以解释结果 |
| **真实配对** | 记录 | $z_d-R_{\rm hist}z_{d-1}$ | 历史中同一 token 的跨轮对应关系是否有价值 |

表中规则从第 2 项任务起生效。打乱仅发生在拟合历史统计量时，训练和解码都读取本 token 的上一轮状态。四个新增配置共享首阶段、各阶段样本顺序、初始化和优化预算，无辅助损失、Fisher 正则、正交投影或任务路由。

## 第一步，冻结检查点验证机制

复用两底座的无 Fisher 检查点，覆盖 TRACE 全部 7 次和 CRG 全部 9 次相邻切换，共 $2\times(7+9)=32$ 次。每次回到同一旧模型，从相同的新任务训练样本出发。只使用历史标定集、当前任务训练集和固定开发集，不做优化器更新，不用测试集选择方案。

| 问题 | 主要测量 | 必须同时看的反例 |
|---|---|---|
| 能否预测旧任务 | 留出旧题上的残差能量占比，按层、轮次、Q/V 拆分 | 只在拟合样本有优势，或固定差分同样好 |
| 新任务是否保留信号 | 新旧题各自的能量保留率及差值 | 新旧一起缩小，或新题仅仅有更大的激活 |
| 信号能否提高学习收益 | 在旧题末轮 KL 可比时，比较新题 NLL 降幅和实际生成增益 | 旧 KL 小了，但新任务得分也降了 |
| 收益是否依赖真实配对 | 真实配对与打乱配对、当前轮线性替代、固定差分逐切换比较 | 只读当前轮就能重现效果 |

主比较以旧题末轮平均 KL 约 0.01 nat 为目标。只用旧题的一部分确定干预幅度，再在留出旧题上验证实际 KL 和丢分，同时用新题测生成增益。另报完整曲线和不同代价下的结果。

**建议先审核这一步的结果再决定是否投入完整训练。** 若真实配对在两底座上都能改善相近旧任务代价下的新任务表现，再用第二步检验持续学习效果。若只有激活能量下降，或只有一个底座受益，单独报告失败的任务、轮次与压缩误差。冻结干预无法代替完整训练，也不产生新的 BWT。

详见[历史统计如何构造](protocol.md#历史统计与求解)、[如何匹配旧任务代价](protocol.md#冻结检查点的干预)及[判读规则](protocol.md#判读规则)。

### 第一步的结果入口

[Ouro TRACE](../../../experiments/cross-loop-prediction-seed11/report/ouro-trace.md) · [Ouro CRG](../../../experiments/cross-loop-prediction-seed11/report/ouro-crg.md) · [Inkling TRACE](../../../experiments/cross-loop-prediction-seed11/report/inkling-trace.md) · [Inkling CRG](../../../experiments/cross-loop-prediction-seed11/report/inkling-crg.md)

- [真实配对与只读当前轮的比较](../../../experiments/cross-loop-prediction-seed11/report/figures/13-cache.png)区分上一轮的实际状态和由当前轮反向回归得到的替代。图中同时给出严格正幅度子集，避免将选到零的折当作有效更新。
- [拆批](../../../experiments/cross-loop-prediction-seed11/report/figures/10-batch.png)和 [TRACE 文本格式](../../../experiments/cross-loop-prediction-seed11/report/figures/14-formatting.png)分别检查推理布局和首尾空白。原评分和主生成独立保留。
- [补充结果](../../../experiments/cross-loop-prediction-seed11/report/resolution/overview.md)单列 Inkling 四次切换上细化网格后的[分差](../../../experiments/cross-loop-prediction-seed11/report/resolution/21-effects.png)、[各旧任务的 KL 和丢分](../../../experiments/cross-loop-prediction-seed11/report/resolution/22-tasks.png)，以及六次切换上的[固定专家对照](../../../experiments/cross-loop-prediction-seed11/report/resolution/20-routing.png)。[按实际选定幅度固定专家](../../../experiments/cross-loop-prediction-seed11/report/resolution/23-matched.png)另做四次切换的直接对照。[触发规则](../../../experiments/cross-loop-prediction-seed11/resolution.md)及原始测量分别保留。
- [逐次对照](../../../experiments/cross-loop-prediction-seed11/report/resolution/24-joint.png)把答案位置的残差保留率与主生成、拆批得分放在同一列，每列对应一次切换。

## 第二步，完整持续学习（未启动）

四个新增配置各跑两底座与两个基准，共 **16 张阶段 × 任务矩阵**。每阶段评测全部已见和未见任务。下表为一条完整轨迹的主监督预算，包含共同首阶段。

| 底座与任务流 | 原生轮数 | 训练样本 × epoch | 优化步 | 监督 token | 每阶段测试题 | 矩阵 |
|---|---:|---:|---:|---:|---:|---:|
| Ouro-1.4B · TRACE 顺序 1 | 4 | 7,047 × 5 | 2,220 | 2,199,155 | 7,794 | 8 × 8 |
| Ouro-1.4B · CRG 发布顺序 | 4 | 16,000 × 3 | 3,000 | 865,647 | 4,000 | 10 × 10 |
| Inkling 2 Mini Base · TRACE 顺序 1 | 3 | 7,047 × 5 | 2,220 | 2,049,440 | 7,794 | 8 × 8 |
| Inkling 2 Mini Base · CRG 发布顺序 | 3 | 16,000 × 3 | 3,000 | 859,530 | 4,000 | 10 × 10 |

- **训练**　种子 11，有效批量 16，最长 2,048 token。循环核 Q/V 每任务秩 8，$\alpha_{\rm LoRA}=8$，缩放为 1。AdamW 学习率 $3\times10^{-4}$，权重衰减 0，梯度范数裁剪 1，每任务重置。每步按有效批的监督 token 总数归一化 $\mathrm{CE}_D$，全程反传。每阶段可训练参数为 Ouro 1,572,864、Inkling 835,584。
- **评测**　沿用原生末轮 vLLM 贪心解码，评测种子 3417，沿用各任务提示、生成上限与计分器。TRACE 报 OP 并另报去首尾空白敏感性，CRG 报宏平均 pass@1。统一给出[最终表现、即时表现、净习得、BWT、FWT](../../../paper.md#43-指标与矩阵)，另列排除共同首任务后的即时表现与净习得。
- **复用**　每组从对应无 Fisher 首任务检查点接续，核对模型、分支、样本 ID、监督步数、预测和评测器。TRACE 第一阶段 315 步，CRG 300 步。原始检查点和第一行满足一致性检查时，新增 128 个训练阶段、36,840 个优化步和 724,464 条测试生成。16 张完整表合计 144 行、1,312 个单元和 818,816 条生成记录，含复用的首行，不重复计作独立证据。冻结参照、开发诊断、预检与复测另计。
- **资源**　每次最多用物理 GPU 0–3 中的四张空卡。每个配置一条 SwanLab `loora` 训练记录，冻结诊断另记。逐阶段保存样本清单摘要、梯度、预测器谱、吞吐、峰值显存、缓存字节和标定开销。检查点和逐题预测放数据盘，报告与可复算索引归入主分支。

### 与已有方法比较

主要对照为 InfLoRA、Final Fisher、Multi-depth Fisher 秩 8。在四张主结果对比表中保留其余五种顺序基线，秩 32 和混合训练单列。下表是[既有结果](../../results.csv)，用于明确对比对象。

| 已有方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
|---|---:|---:|---:|---:|
| 逐任务无 Fisher，全部轮次写入 | 28.47 | 29.175 | 37.50 | 32.475 |
| InfLoRA | 56.03 | 43.600 | 64.24 | 47.925 |
| Final Fisher | 56.85 | 44.725 | 65.88 | 47.800 |
| Multi-depth Fisher | 56.73 | 48.300 | 65.58 | 47.850 |

对每个参照分别报告分差，将最终差值拆成即时分差与后续变化贡献。若末阶段收益来自降低遗忘，同时即时分数或净习得下滑，单独说明这项取舍。单种子、每基准单顺序的结论限于当前配方。

### 审核顺序与交付

1. 当前授权范围是第一步，冻结已有模型，计算干预方向、留出代价和生成得分。不启动第二步的训练。
2. 机制实验按模块复核历史状态、方向梯度、折隔离、vLLM 与评测一致性。完整训练需要单独核对可微历史求解及状态恢复。
3. 第一步交付四组逐切换表、旧新残差热图、旧 KL 对新任务收益曲线和配对差图。第二步交付 16 张完整矩阵、对照分差与旧题丢分和新增得分、资源表及复算索引。审核期间不将候选方法填入论文主表。

[末轮实验归档](../../../experiments/trace-native-ce-seed11/README.md) · [Ouro CRG 归档](../../../experiments/trace-crg-shared-fisher-seed11/README.md) · [样本与监督 token](../../../experiments/mixed-lora-seed11/report/supervision.md) · [训练程序](../../../looplora/training.py) · [基线参数量](../../../experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters)

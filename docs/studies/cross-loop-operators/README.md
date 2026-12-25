# 共享跨轮 Q/V 适配与持续学习

**2026-12-25 固定训练预算**　[本批固定配方、检查与复现命令](../../../experiments/shared_loop/README.md)。不使用任务编号、提示路由或任务专属的共享模块。独立版在训练分界只更新统计并按基线重置优化器。既有实验见 [paper.md](../../../paper.md)。

[方法与推导](method.md) · **[与 SD-LoRA 等方法联合训练](cooperation.md)** · [完整实验协议](protocol.md) · [实现验收](checks.md) · [固定输入检验](fixed-inputs.md) · [旧 WM 诊断](diagnosis.md) · [文档索引](../../README.md)

[旧题和当期题的分支变化](../../../experiments/shared_loop/report/local-sources.md) · [训练过程和历史项复算](../../../experiments/shared_loop/report/optimization.md) · [开发集分支回退](rollback.md) · [vLLM 调度测量](throughput.md)

**推理调度。** [八个末阶段检查点](throughput.md#已完成的调度对照)的开发集工程负载上，跨任务合并请求在 Inkling 加速 2.06–2.80 倍，在 Ouro 加速 1.09–1.56 倍。权重不变时换调度仍可改变判分。[12 个配对结果](../../../experiments/shared_loop/report/queue-comparison.pdf)独立于下列正式测试。

## 固定预算下的结果

[完整矩阵](../../../experiments/shared_loop/report/overview.md) · [逐项交互对比](../../../experiments/shared_loop/report/trajectories.html) · [配对区间](../../../experiments/shared_loop/report/paired.md) · [旧任务保留](../../../experiments/shared_loop/report/old-task-retention.pdf) · [分差图](../../../experiments/shared_loop/report/paired-effects.pdf) · [逐次切换图](../../../experiments/shared_loop/report/sd-switches.pdf)

Ouro 四轮、Inkling 三轮，均使用原生末轮监督和生成。每组使用种子 11 和一个顺序。共完成 20 条新增训练和 20 条同模式参照的全阶段评测。TRACE 每项 5 遍，CRG 每项 3 遍。下面是严格计分的最终均分差，单位为百分点，方法减参照。

| 方法 | 参照 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
|---|---|---:|---:|---:|---:|
| Lag | LoRA | +3.92 | −5.900 | +33.22 | +0.325 |
| Lag + LoRA | LoRA | +8.75 | +2.150 | +32.83 | −0.425 |
| Lag + InfLoRA | InfLoRA | −7.75 | −15.300 | −7.24 | −15.025 |
| Lag + SD-LoRA | SD-LoRA | +23.79 | −2.600 | +34.50 | +4.050 |
| 仅保护 SD-LoRA | SD-LoRA | +24.36 | −5.875 | +38.22 | −0.350 |
| Lag + SD-LoRA | 仅保护 SD-LoRA | −0.57 | +3.275 | −3.72 | +4.400 |

- **末任务与旧项**　[按评测任务列拆分](../../../experiments/shared_loop/report/task-contributions.csv)后，Inkling CRG 的 Lag + SD-LoRA 较 SD-LoRA 多答对 162 题，其中末任务 ab 多 177 题，其余九项合计少 15 题。Ouro CRG 的 Lag + LoRA 较 LoRA 多 86 题，对应末项多 147 题，旧九项少 61 题。
- **格式敏感性**　[同一批预测的首尾空白复核](../../../experiments/shared_loop/report/whitespace.md)保留严格计分，同时给出去空白后的区间。Inkling TRACE 的 Lag 相对 LoRA 分差从 +33.219 变为 +2.208。不同计分规则下的失答不应直接解释为知识损失。
- **同一批已答对的题**　在 CRG 旧九项中，Lag + InfLoRA 与 InfLoRA 刚学完时[共同答对](../../../experiments/shared_loop/report/crg-retention.csv)的题数为 Ouro 1,282 和 Inkling 1,306。两组最终分别失答 562 和 8 题、417 和 14 题。[两项矩阵题](../../../experiments/shared_loop/report/matrix-errors.md)合计分别贡献最终分差中的 −14.375 和 −11.075 分。[同一批题的阶段变化图](../../../experiments/shared_loop/report/matrix-retention.pdf)跟踪两组刚学完时均答对的题。
- **两条分支**　在 TRACE，Lag + SD-LoRA 相对仅保护组的旧项即时分在 Ouro 和 Inkling 分别高 5.70 和 2.29 分，旧项末分分别低 0.75 和 4.24 分。[最后一次切换](../../../experiments/shared_loop/report/final-switch.md)区分双方均保留、只有一方保留与双方均失答。联合组同时增加容量和跨轮输入，不能把对照差值单独归给上一轮缓存。
- **范围**　两种底座的五种新配置在两项基准上的最终均分均低于同设置的 InfLoRA 和两种 Fisher。训练量、顺序和种子固定。本批没有按训练量分档，没有测量随预算增加的峰值或峰后趋势。

## 固定权重的分支干预

[20 组干预和口径](rollback.md) · [末阶段关闭分支图](../../../experiments/shared_loop/report/rollback-dependence.pdf) · [切换与终点表](../../../experiments/shared_loop/report/rollback.md)

在开发集调参片上，独立训练的 Lag 关闭上轮读取后，Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 分别下降 6.09、9.69、26.63、8.12 分。Lag + InfLoRA 的完整得分减去关闭后得分分别为 −0.52、−0.62、+6.61、+6.41 分。前两组的配对区间均包含零。按两种更新顺序平均，联合训练的 Lag 分支对单次切换中当前任务的贡献为 +18.74 至 +36.64 分，对旧任务为 −3.23 至 −1.68 分。本次只交换已训练参数，主测试集上从头训练的配方比较见上表。

## 研究问题

1. 同一 token 再次经过同一物理层时，直接读取上一轮的低维表示，能否在相同参数预算下帮助模型学到更多？
2. 当训练时间变长时，约束两轮共同产生的输出变化，能否减少旧题失答？
3. 将同一模块放到现有方法上时，能否帮助已出现明显遗忘的方法，同时保有强基线的能力？

## 本批使用的跨轮适配器

每个冻结循环核 Q、V 投影上只增加 $A,B_0,B_1$，跨任务和循环共用。若原有持续学习方法贡献的增量为 $H$，单轮使用

$$
z_d=A x_d,\qquad z_0=0,\qquad
\boxed{y_d=W_{\rm base}x_d+H x_d+B_0z_d+B_1z_{d-1}} .
$$

- **独立使用**时 $H=0$。所有有效 token 在所有轮次都写入，首轮只有当前分支，后续读取同一 token 同一投影缓存的 5 个数。生成下一个 token 时清空这份临时状态。
- **联合使用**时 $H$ 是普通 LoRA、SD-LoRA 或 InfLoRA 按原生规则产生的完整映射。每道题都使用所有有效分支。原算法如果按阶段增加方向，训练时保留这一行为，组合整体的存储增长单列。
- **训练期间**始终用原生末轮答案 CE。历史项直接约束入口与当前的两路总映射变化，包括 $H$ 的变化。每个投影跨阶段累计两个输入的平均能量和平均内积。三项统计让代价可以区别跨轮误差的放大与抵消。它对真实方向分布作了简化。
- **分界时**模型参数原样延续，新增模块不清零，也不另外保存每个任务的权重。独立版的训练持久张量为 Ouro 1,474,704、Inkling 768,072 个 FP32 标量，另有一个计数。普通秩 8 LoRA 分别为 1,572,864、835,584。联合版另加原方法的全部状态。

## 原始基线与对照的选择

下表是之前种子 11 的独立基线净遗忘 $L=-{\rm BWT}$，正值越大表示旧项平均下降越多。来自[主表原始值](../../results.csv)。本节只列原生方法的历史口径。

| 原方法 | Ouro TRACE | Inkling TRACE | Ouro CRG | Inkling CRG | 用途 |
|---|---:|---:|---:|---:|---|
| SD-LoRA | 42.16 | 49.08 | 17.750 | 15.583 | 第一优先。检验保护能否缓解幅度变化和新方向干扰 |
| 普通 LoRA | 17.95 | 48.50 | 20.806 | 19.611 | 对共享因子直接更新时是否也能受益 |
| InfLoRA | 0.03 | −0.28 | 0.361 | 0.139 | 检验是否保持已有能力并改善即时分 |
| O-LoRA | 5.15 | 5.08 | 24.361 | 9.222 | 可选扩展。检查表现随基准变化的情况 |

[逐阶段复算](cooperation.md)显示，TRACE 上 SD-LoRA 的两个底座都在训练 20Minuten 时损失最多。CRG 上两者都在训练 caesar_cipher 时损失最多，尤其是刚学会的 binary_matrix。要检查不同机制，不能把一种现象外推到全部任务。

## 研究计划中的对照

本批已完整训练四种使用 Lag 的配置及仅保护 SD-LoRA。下表列出完整研究设计。Now2、无保护、去交叉项、改写提示和长程多预算均未在本批训练。

| 问题 | 直接对照 |
|---|---|
| 是否只是普通约束起作用 | 原方法、仅约束原方法的权重变化、完整组合。SD-LoRA 额外冻结或恢复旧幅度 |
| 是否只是多了一套参数 | 同等参数量的两路当前输入 Now2，对比真实上一轮 Lag。两者都覆盖有保护与无保护 |
| 两轮之间的相关性是否值得建模 | 保留和去掉同一个交叉项，检查两类输入的实际相关强度与交互效应 |
| 模块是否替代原方法 | 独立运行、联合训练、分别回退原方法和新增模块，配对比较新旧题 |
| 是否能泛化 | 原提示与等义改写、未训练任务前向迁移、匿名统一解码。去掉路由本身不能证明泛化更强 |
| 更多训练量时是否稳定 | 分开改变训练步数和独立训练题数。用即时分、最终分、净遗忘、共同答对后失答和逐任务矩阵复核 |

## 已有的逐次干预

[SD-LoRA 的 32 次切换](../../../experiments/shared_loop/report/sd-interventions.md)在调参片上分别改变旧方向的幅度和新增方向。Ouro TRACE 的旧题平均变化为 −6.85 分，其中按两种改变顺序取平均，旧幅度贡献 −4.81，新方向贡献 −2.04。Inkling CRG 的对应三项为 −4.96、+0.15、−5.11。单独恢复段初旧幅度时，Inkling CRG 相对段末的平均分差为 −1.42。两种统计所固定的新方向条件不同。[逐项明细](../../../experiments/shared_loop/report/sd-task-cells.csv) · [论文 §4.15](../../../paper.md#415-同一-token-的跨轮-qv-适配)

本批在四条主线之外，增加仅用相同的历史项保护原生 SD-LoRA 的对照。五组均在两底座和两基准上按固定预算训练，完整协议中的调参网格、替代输入与长程扩展另列。

## 与现有研究的关系

| 已有工作 | 影响本方案的地方 |
|---|---|
| [LaX，第 3.1 至 3.3 节](https://arxiv.org/pdf/2505.21732) | 已经将相邻层的低秩特征引入当前上投影，并讨论直接相加和门控。必须比较同轮相邻层和同层相邻轮。 |
| [How to Loop Your Transformer，第 3.3 节](https://arxiv.org/pdf/2610.40325) 与 [Ouroboros](https://arxiv.org/pdf/2604.02051) | 前者研究每轮独立 LoRA 与低秩分量的轮次混合，后者由当前状态和轮次调制低秩基。仅区分首轮、后续轮次和当前投影的对照不可省略。 |
| [Latent-LoRA](https://aclanthology.org/2026.findings-emnlp.1390.pdf)、[CAST](https://aclanthology.org/2026.emnlp-main.1570.pdf)、[Share](https://arxiv.org/pdf/2602.06043) | 这些工作分别涉及任务特有的小矩阵、语义路由或共享子空间更新。当前候选关注对所有请求生效的跨轮输入与输出保护，不能根据模板识别率论证贡献。 |

上一份[含提示选路的草稿](https://github.com/ivowang/LoopLoRA/tree/baac018ee10ba44fce6b5b9bb3944d6b39e75738/docs/studies/cross-loop-operators)已被替代。旧 WM 的分析和论文中的既有实验继续按原始方法保留。

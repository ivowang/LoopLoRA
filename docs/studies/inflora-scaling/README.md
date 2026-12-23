# 长程训练中，串行 InfLoRA 与混合 LoRA 如何随训练量和任务数变化？

若模型在一开始就能访问全部训练数据，采用现有 CL 方法分阶段学习是否仍有价值？我们在相同监督数据下，比较原始 LoRA 的批内混合训练与静态 InfLoRA 的串行训练。两条实验线分别改变每个任务的训练量和训练任务数。实验不依赖本工作的 LoopLoRA，不预设方向或分差门槛。

[配对进度、曲线与均分表](../../../experiments/inflora_scaling/report/README.md) · [论文第 4.9 节](../../../paper.md#49-混合训练与串行训练的数据量曲线) · [训练和评测代码](../../../experiments/inflora_scaling/README.md) · [旧版串行 LoopLoRA 归档](archive.md)

## 配对方案

| 底座 | 原生深度 | 基准与任务顺序 | 每个模型的开发题 | 固定任务数 | 改变任务数 |
| --- | ---: | --- | ---: | ---: | ---: |
| Ouro-1.4B Base | 4 | CRG Algorithmic | 2,560 | 9 档 | 2 × 10 阶段 |
| Ouro-1.4B Base | 4 | TRACE Order 1 | 1,683 | 9 档 | 2 × 8 阶段 |
| Inkling 2 Mini Base | 3 | CRG Algorithmic | 2,560 | 9 档 | 2 × 10 阶段 |
| Inkling 2 Mini Base | 3 | TRACE Order 1 | 1,683 | 9 档 | 2 × 8 阶段 |

两组从同一底座出发，种子 101。训练量是参与监督更新的样本暴露次数，重复样本每次计数，1k 等于 1,000 次。每个配对点逐任务核对样本 ID、重复次数及顺序，另核对全局更新数、有效批大小直方图与监督 token 总数。各模型用自身分词器，目标包含 EOS。标定单独计数，混合组不增加训练量。以下清单是计划，训练、独立合并重放和核算完成后才写入成绩。

### A　固定任务集合，增加样本暴露量

完整任务流的总预算依次为 1k、2k、4k、8k、16k、32k、64k、128k、256k。每档从冻结底座开始一次新的 InfLoRA 训练，按顺序学完全部任务，共 36 次。普通 LoRA 复用每个模型和基准已有的一条原生混合轨迹的九个快照。各档按相同开发题绘制两张逐任务曲线并比较宏平均。只读已核验的 mixed 结果，不读旧串行模型进行训练或选参。512k 排除在本轮之外。[36 个配对预算](budgets.csv)

CRG 十项依次为 base_conversion、binary_alternation、binary_matrix、caesar_cipher、cryptarithm、isomorphic_strings、jugs、rotate_matrix、string_manipulation、ab。每项分得总预算的十分之一，每项训练池有 1,600 条。TRACE 八项依次为 C-STANCE、FOMC、MeetingBank、Py150、ScienceQA、NumGLUE-cm、NumGLUE-ds、20Minuten。按各训练池大小分配，池大小依次为 1,000、1,000、1,000、1,000、1,000、154、893、1,000。每任务各自按种子洗牌，无放回读完后再洗牌。[数据切分与 ID](../peft-scaling-replication/splits.csv)

### B　固定各任务的分配，增加已训练的任务数

只使用 A 中完整预算 $B$ 为 128k 和 256k 的八次 InfLoRA 训练。第 $k$ 个任务合并后、读入第 $k+1$ 个任务前，保存推理权重。评测可在另一进程异步进行。后续训练不使用分数。第 $k$ 个横坐标对应的实际训练量是前 $k$ 项的暴露数之和 $N_{B,k}$。横轴是任务数，数据表同时列出实际累计样本、步数和监督 token。[所有阶段与标定](stages.csv) · [72 个阶段的配对清单](prefixes.csv)

| 完整预算 | 基准 | 已训练任务数 | 两组各自的累计暴露 | 两组各自的更新步数 |
| --- | --- | ---: | ---: | ---: |
| 128k | CRG | 1 | 12,800 | 800 |
| 128k | CRG | 2 | 25,600 | 1,600 |
| 256k | CRG | 2 | 51,200 | 3,200 |
| 128k | TRACE | 2 | 36,328 | 2,293 |
| 128k | TRACE | 6 | 93,617 | 5,921 |
| 256k | TRACE | 6 | 187,233 | 11,829 |

每个任务前缀都有专属的 mixed 对照。

1. 当 $k=1$ 时，从底座训练单任务原始 LoRA。InfLoRA 仍使用完整任务数对应的阈值日程。
2. 当 $1<k<T$ 时，从底座另起 LoRA，只训练这 $k$ 项。每个有效批含多个任务。先为各高频任务预留一个位置，再按截至当前应分配的剩余份额补齐其余位置。批内打乱任务标签，然后按各自样本流取样。TRACE 的 NumGLUE-cm 按实际份额进入部分批。没有任何未来任务样本进入该模型的优化。
3. 固定同一 $k$ 时，128k 档分给每项的批序列都是 256k 档该项批序列的严格前缀。先混合各项的第一段，到 $N_{128k,k}$ 存快照，再只混合各项增量，保持 AdamW 连续，到 $N_{256k,k}$ 存第二份。代码逐一验证两次停止位置。不同 $k$ 不接续权重。
4. 到 $k=T$ 时，两组均与 A 的同档终点共用权重、预测和分数。全任务 mixed 的早期快照不能替代 $k<T$ 的对照。

四组共新增 32 次 LoRA 训练，提供 64 个此前缺少的 mixed 点。两条线去重后共 100 对模型，其中静态 InfLoRA 100 份、原始 LoRA 新训 64 份及既有 36 份。[逐次训练清单](trials.csv) 中每行只计一次完整训练，以下工作量不含已复用的 36 份对照。

| 新增训练 | 轨迹数 | 样本暴露 | 更新步数 | 监督 token | 训练微批 | 评测模型 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 串行 InfLoRA | 36 | 2,044,000 | 128,498 | 79,985,018 | 347,612 | 100 |
| 前缀 LoRA | 32 | 4,207,650 | 264,150 | 129,559,955 | 798,349 | 64 |

训练微批是在显存约束下执行前向和反向的分块数。混合要求作用于一次优化器更新对应的整个有效批次。两种方法的样本组合和补齐长度不同，微批数可以不同。标定另计，InfLoRA 训练前和合并后各读取 40,444 条次。

## 训练方法与正确性

静态 InfLoRA 复用本仓库[主分支的输入方向和 DualGPM](https://github.com/ivowang/LoopLoRA/blob/5d7cff222163a39564138e41935c6a34f3872115/looplora/inflora.py)、[线性层](../../../looplora/inflora_layer.py)和 [AdapterBank](../../../looplora/training.py)。四组主实验配置都采用每任务每个循环核心 Q/V 投影秩上限 8，固定输入方向，零初始化输出因子，学习率 0.0005，每任务重建 AdamW。无 Fisher、逐轮残差、路由或浅层辅助监督。只训练输出因子，满秩时 Ouro 为 786,432 个参数，Inkling 为 393,216 个。原始 LoRA 秩 8，缩放 1，两个因子都参与训练，学习率 0.0003。两组只用原生末轮答案交叉熵，在有效批内按监督 token 总数归一，梯度裁剪 1，权重衰减 0。

**标定预算。** 每项只取分配给该任务的前至多 128 个不同训练样本，训练前及合并后各读同一批一次。标定前向包括提示、答案与 EOS，首轮标定会提前看到这些答案，不对其反传。避免小预算访问额外数据，尤其是 TRACE 主实验独立的标定集。按每一投影、每一原生循环轮次收集非补齐位置，FP64 累加未中心化 Gram。合并后重新统计，按 $0.95+0.05(i-1)/T$ 更新 DualGPM。$i$ 从 1 开始，$T$ 分别为 10、8。Q/V 分开统计。历史增量按任务顺序用 FP32 累加，一次加回冻结底座再转底座精度。

**实现边界。** 仓库使用投影后输入的主方向和迹能量，同时在保护空间与补空间两种表示下检查能量覆盖。它是适配循环语言模型的静态 InfLoRA。与作者视觉模型代码在投影、缩放、秩选择及目标层上有差异。[论文算法及附录](https://arxiv.org/html/2404.00228v3#S3.SS2.SSS2) · [作者发布版](https://github.com/liangyanshuo/InfLoRA/blob/e08b00edd54f2f10cf2f9826eae7d44fdcb6354b/methods/inflora.py) · [仓库实现说明](../spectral-looplora/baselines.md#inflora)

## 评测与解读

每份模型对同一套全部开发题原生贪心生成，独立合并再重放，保留题目顺序、回答、终止信息与 token 核对记录。Ouro 使用原生补齐 SDPA 与 Transformers 的 dynamic_full 缓存。Inkling 保持发布模型的 eager 注意力、grouped_mm、循环与读出，使用经核验的无损权重存储，TRACE 按原方案暂存冻结词表。按模型和基准分别报告，不跨基准混算。

A 报告全部任务的等权均分。B 的主比较是前 $k$ 项已见任务的等权均分，并列出逐项分数与全任务均分，区分旧任务、新任务和未见任务。CRG 用 pass@1，TRACE 用各项原指标的等权平均，保留原始回答空白与固定开发集中重复的提示。均分转为百分制，差值为 InfLoRA 减混合 LoRA 的百分点数，先相减再舍入。阶段评测是同一串行模型的纵向观测，混合组跨 $k$ 来自不同训练，不能据此计算混合组的遗忘。

观察到的分差反映两套完整配方，同时受到累计容量、历史约束、学习率、优化器切换和每批损失权重的影响。随 $k$ 增长，总预算和任务组成也会改变。均分变化不能单独说明遗忘或任务数的因果效应。单种子、单顺序，不预设成功标准。

## 进度和评分核查

[四组配对表](../../../experiments/inflora_scaling/report/README.md)汇总完成的终点，逐任务图、均分和原始生成记录分组保留在 [Ouro × CRG](../../../experiments/inflora_scaling/report/ouro-crg/README.md)、[Ouro × TRACE](../../../experiments/inflora_scaling/report/ouro-trace/README.md)、[Inkling × CRG](../../../experiments/inflora_scaling/report/inkling-crg/README.md)、[Inkling × TRACE](../../../experiments/inflora_scaling/report/inkling-trace/README.md)。只有一侧完成的点不计算分差。

**Ouro × CRG 的九档终点。** [逐任务曲线](../../../experiments/inflora_scaling/report/ouro-crg/exposure.png)和[均分表](../../../experiments/inflora_scaling/report/ouro-crg/README.md)覆盖 1k 至 256k。8k 时串行 InfLoRA 比混合 LoRA 高 1.88 个百分点，其余八档低 0.31 至 5.82 个百分点。以下两档的终点同时用于 A 和 B，每档只计一对。宏平均差按未舍入的分数计算。

| 总暴露量 | 每项遍数 | 混合 LoRA 命中 / 2,560 | 串行 InfLoRA 命中 / 2,560 | 混合均分 | 串行均分 | 差值 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128k | 8 | 1,305 | 1,286 | 50.98 | 50.23 | −0.74 |
| 256k | 16 | 1,413 | 1,405 | 55.20 | 54.88 | −0.31 |

两条[串行轨迹](../../../experiments/inflora_scaling/report/ouro-crg/serial.md)各评十次，每次都覆盖 2,560 道开发题。对前九项分别取训练刚结束时的正确数，和学完全部任务时同一项的正确数比较。128k 与 256k 时，前九项的合计正确数分别净减少 6 题和 3 题（共 2,304 题）。净变化会抵消不同任务上的增减，也不能表示最初学到了多少。例如 caesar_cipher 在两条轨迹上的正确数始终为零。

**Inkling × CRG 的 128k 终点。** [混合 LoRA 与串行 InfLoRA](../../../experiments/inflora_scaling/report/inkling-crg/README.md)分别答对 1,332 和 1,295 题，均分为 52.03 和 50.59，相差 37 题，其中 20 题来自最后一项 ab。沿[串行轨迹](../../../experiments/inflora_scaling/report/inkling-crg/serial.md)追踪，前九项各自刚学完时的正确数合计为 1,059，到第十阶段合计为 1,067，净增加 8 题。

**如何读任务数曲线。** 以 [Ouro × CRG 的 128k 轨迹](../../../experiments/inflora_scaling/report/ouro-crg/prefix.png)为例。第一个点两边各训练 12,800 条次 base_conversion。第二个点的 InfLoRA 接着训练 12,800 条次 binary_alternation。对应的 LoRA 从底座重新训练，每个有效批都包含这两项。两组在第二个点均累计 25,600 条次、1,600 步、88,304 个监督 token。以下列出[同一批开发题的命中数](../../../experiments/inflora_scaling/report/ouro-crg/tasks.csv)，每项 256 题。表中只展示已见任务。

| 已训练任务数 | 训练方法 | base_conversion | binary_alternation | 已见任务均分 |
| ---: | --- | ---: | ---: | ---: |
| 1 | 单任务 LoRA | 17 | — | 6.64 |
| 1 | 串行 InfLoRA | 15 | — | 5.86 |
| 2 | 混合 LoRA | 18 | 174 | 37.50 |
| 2 | 串行 InfLoRA | 13 | 105 | 23.05 |

第二个点的均分差为 −14.45 个百分点。两组在第一项相差 5 题，在第二项相差 69 题。单看串行轨迹，第一项从 15 题降到 13 题。这个例子区分了同一阶段的两种方法之差与同一模型对旧任务的保留情况。

在 256k 的独立串行训练中，第二个点对应累计 51,200 条次、3,200 步、176,608 个监督 token。混合 LoRA 两项分别答对 17、193 题，串行 InfLoRA 答对 10、194 题，已见均分分别为 41.02、39.84。沿这条串行轨迹看，第一项从 11 题降到 10 题。两个预算下，旧任务保留和新任务学习的变化幅度不同。

**TRACE 对空白的敏感性。** 观察到 Inkling × TRACE 的 1k 结果后，我们沿用旧版的[空白复算规则](../../../experiments/peft_replication/audit.py)，对两个底座、两个训练方案和所有归档配对做相同的补充检查。ScienceQA 的原指标读取生成回答的第一个字符，空格或换行也占一个字符。复算时先去掉开头空白。C-STANCE、FOMC 和两项 NumGLUE 在复算时先去掉首尾空白，仍要求全文精确匹配。其余三项分数不动。没有从长回答中提取数字或重新生成。曲线和均分表保留原指标。

在 Inkling × TRACE 的 1k 终点，串行 InfLoRA 的 ScienceQA 回答中，188 条以空格开头，68 条以换行开头，原始计分答对 0/256，复算答对 231/256。混合 LoRA 两次均为 232/256。串行组 NumGLUE-cm 和 NumGLUE-ds 的原始命中均为 0，复算分别为 9/41 和 1/162。八项均分的原始差值为 −26.42 个百分点，补充检查中为 −12.31 个百分点。因而不能把原始分差全部归为先前任务知识的遗忘。

下表列出 Inkling × TRACE 前四档串行模型的原始与去空白命中数，最后两列是八项均分差（串行减混合，百分点）。这四档的混合组命中数均未因复算改变。4k 时，ScienceQA 有 183 条串行回答以空白开头，去掉开头空白后，两组都答对 235 题。8k 时两组均无 ScienceQA 回答以空白开头，两种计分下都各答对 233 题。

| 暴露量 | ScienceQA（256 题） | NumGLUE-cm（41 题） | NumGLUE-ds（162 题） | 原始差值 | 复算差值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 0 → 231 | 0 → 9 | 0 → 1 | −26.42 | −12.31 |
| 2k | 0 → 233 | 0 → 21 | 22 → 70 | −32.32 | −10.84 |
| 4k | 71 → 235 | 21 → 29 | 97 → 97 | −13.44 | −2.99 |
| 8k | 233 → 233 | 30 → 30 | 103 → 103 | −1.73 | −1.73 |

[Ouro 的复算表](../../../experiments/inflora_scaling/report/ouro-trace/format.md) · [Inkling 的复算表](../../../experiments/inflora_scaling/report/inkling-trace/format.md) · [逐题复算程序](../../../experiments/inflora_scaling/trace_formats.py)

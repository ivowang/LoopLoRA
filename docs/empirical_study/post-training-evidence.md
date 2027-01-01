# 持续后训练的公开证据与数据核查

[研究入口](../../README.md) · [原实验协议](../motivation/protocol.md) · [已有 45 组对照](serial-vs-mixed.md) · [公开数据分组计数](dolci-reward-summary.csv)

2027-01-01 查阅。本文区分已有实验、外部论文和公开数据统计。数据核查读取的是发布方的统计列，没有在 Ouro 或 Inkling 上采样、训练或计分。

## 当前研究覆盖的范围

现有 [TRACE 和 CRG 实验](../motivation/protocol.md)均用原生末轮答案交叉熵。CRG 使用 Algorithmic 的十项任务。训练顺序、监督目标、可用数据和评测能力是四个可以分别改变的条件。沿用 CRG 的任务并不意味着沿用了其作者的强化学习训练过程。

| 文献 | 已考察的问题 | 解释范围 |
| --- | --- | --- |
| [Beyond Forgetting / Continual Reasoning Gym](https://arxiv.org/html/2608.18574v3#S4) | 五条文字或视觉推理序列上对比串行和多任务 RLVR，分别统计迁移、新任务学习和遗忘 | 论文报告有限的平均遗忘与仍存在的终点差距。仅在 CRG 上增加串行与混合 RLVR 会重复已有比较 |
| [When Domains Interact](https://arxiv.org/abs/2602.01365) | 数学、科学、逻辑和谜题等领域的 GRPO 顺序和混合实验 | 任务间迁移方向和训练顺序都能影响比较结果 |
| [Retaining by Doing](https://arxiv.org/abs/2510.18874) · [RL's Razor](https://arxiv.org/abs/2509.04259) | 适应新任务时比较 SFT 与 RL 的保留能力，分别研究在策略样本与策略分布变化 | 保留已有能力和接近同一目标下的混合训练是两个不同的测量问题 |
| [CoLES](https://arxiv.org/abs/2612.40958) | 持续后训练中的数学、代码、函数调用、翻译、规划和安全判别，比较参数更新方式与输出格式影响 | 论文在其模型与配方中观测到全参训练和共享 LoRA 的不同表现。共享 LoRA 的结果不能直接外推到全参训练 |
| [RLTT](https://proceedings.mlr.press/v306/williams26b.html) | 在 Ouro Thinking 上研究如何把奖励分配到循环轨迹 | 起点为 Thinking 检查点，训练集中在数学领域 |

本仓库用 [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) 和 [Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)。[Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking) 已经做过含数学和代码的监督后训练。三个检查点的初始能力和数据历史不能互换。

## Dolci-Think-RL-7B 数据核查

[OLMo 3 报告 §4.4](https://arxiv.org/html/2512.13961v1#S4.SS4)记载，7B Think 的筛题先从其初始策略每题采样八次，去掉通过率超过 62.5% 的题，之后还有数据混合等处理。[正式训练集](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B)共 102,014 行。下表按来源取数学、代码和精确指令遵循三类，共 81,378 行，排除 20,636 行 General。计数单位是数据行，未按题面去重。

### 筛题模型的得分分布

上游[候选池](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-DPO)的模型为 Olmo-3-7B-Think-DPO。占比以对应数据集该领域的全部记录为分母。

| 领域 | 候选池行数 | 候选池 `passrate` > 0.625 | 占比 | 正式集行数 | 正式集 `passrate` > 0.625 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 数学 | 209,885 | 151,711 | 72.28% | 30,180 | 0 |
| 代码 | 91,558 | 67,229 | 73.43% | 21,385 | 0 |
| 指令遵循 | 95,279 | 37,442 | 39.30% | 29,813 | 0 |

这是两个发布版本的分布对照。二者有来源关系，未逐题关联。行数的差异还包含去污染、采样配比等处理，不能全部归于阈值过滤。[候选池说明](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-DPO/blob/main/README.md)明确说明该版本尚未做评测集去污染。

### 正式训练集的奖励字段

令 $n$ 为 `total_rollouts`，$s$ 为 `total_correct_rollouts`。在 $n>0$ 的记录中，`passrate` 等于 $s/n$，核对的绝对误差容限为 $10^{-12}$。没有采样的行单列，不能与有采样但零分的行合并。

| 领域 | 行数 | 无采样 | 有采样且 $s=0$ | $0<s<1$ | $s\ge 1$ | 全部行中 $s$ 非整数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 数学 | 30,180 | 14 | 2,174 | 0 | 27,992 | 0 |
| 代码 | 21,385 | 48 | 7,182 | 16 | 14,139 | 47 |
| 指令遵循 | 29,813 | 3 | 4,194 | 912 | 24,704 | 13,836 |

最后一列在全部行上独立计数，判断条件为 $s$ 与最近整数相差超过 $10^{-6}$。它与前几列重叠。指令遵循中 46.41% 的行满足该条件。即使 $s$ 恰好是整数，组内总分也无法指出哪个候选严格通过。

公开文件包含 `outputs` 列和组级统计。把这些回答用作监督示范需要逐条验证。上表没有给出合格示范数，也无法据此估计任一循环模型的通过率。只保留有正分的记录时，三个领域分别剩下 27,992、14,155、25,616 行，筛选比例不同。

### 复核口径

1. [正式集固定版本](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B/tree/0fb6466d31ef3a9dd16985ef635e6429e05a6491)取 `train`，按 `dataset_source` 分组。数学为 `hamishivi/math_rlvr_mixture_dpo`，代码为 `hamishivi/code_rlvr_mixture_dpo`，指令遵循为 `hamishivi/IF_multi_constraints_upto5_filtered_dpo_0625_filter`。
2. [候选池固定版本](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-DPO/tree/c84f92b92e6e9b7ea177c49e6b01107d27c5b314)分别读取 `math`、`coding` 和 `if` 分区。两份数据只使用上面的归组信息和三个数值字段。
3. [汇总 CSV](dolci-reward-summary.csv)用 `source` 和 `final` 区分候选池与正式集。按上表的四个互斥区间计数，再独立统计非整数记录和 `passrate` 严格大于 0.625 的行。`total_recorded` 为 $n$ 的总和，`missing` 为缺失 `passrate` 的行数，`inconsistent_rate` 为有采样但 $s/n$ 与 `passrate` 不符的行数。六组记录的两个异常计数均为零。

## 能力测量与数据来源

[OLMo 3 评测表](https://arxiv.org/html/2512.13961v1#S4)将训练数据和外部能力评测分开。以下列出与三类任务相对应的公开检查方式及其边界。

| 能力 | 外部评测 | 核查要点 |
| --- | --- | --- |
| 数学 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) · [MathArena 按竞赛日期的试题](https://matharena.ai/) | 单独报告答案无法提取、数值等价和符号等价。时间切分需记录试题日期及训练数据来源 |
| 代码 | [EvalPlus](https://arxiv.org/abs/2305.01210) · [LiveCodeBench](https://livecodebench.github.io/) | 前者扩充函数级测试，后者可按出题日期考察新题。函数补全与标准输入输出应分列，记录版本、难度、测试和超时规则 |
| 精确指令遵循 | [IFEval](https://arxiv.org/abs/2311.07911) · [IFBench](https://arxiv.org/abs/2507.02833) | Dolci 的训练约束来自 IFEval 风格和 IFBench-Train。熟悉的约束类型与未见约束分列，逐项满足率和整题严格通过率分列 |
| 其他能力 | [MMLU-Pro](https://arxiv.org/abs/2406.01574) · [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) | 通识选择题与工具调用可单列为迁移观察。单轮调用的静态检查不能代表多轮工具执行 |

## 两种统计量的区别

对于同一提示、同一策略和相同解码设置，若独立采样 $g$ 次，严格奖励只取 0 或 1，单次成功概率为 $p$，则一组中同时出现成功和失败的概率为

$$
1-p^g-(1-p)^g.
$$

这是二值奖励在组内有差异的概率。对仅用组内相对奖励的 [GRPO](https://arxiv.org/abs/2402.03300)，全错和全对都会使组内相对优势为零。全错与全对的学习状态不同，其他损失项也可能继续产生梯度。部分得分需要直接统计组内奖励方差。仅有总分不能恢复组内方差。

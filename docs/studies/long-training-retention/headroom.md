# 长程训练中，改善旧题保留能增加多少分

[文档索引](../../README.md) · [分解与配对区间](../../../experiments/long_training_retention/report/learning-gaps/README.md) · [本机训练](../../../experiments/loop_adam/report/README.md) · [相邻阶段逐轮混合](../../../experiments/depth_mix/report/README.md)

本页复算既有开发集记录，种子 101。256k 指整条任务流的样本暴露次数，包含重复。未增加训练或推理。事后选择的分数只用于计算差距，不加入主表。

## 256k 下的两个差距

$M$ 是混合 LoRA 终点。$A$ 取顺序学习各任务刚学完时的分数再等权平均。$P$ 是顺序学习全部完成后的任务均分。$M-P=(M-A)+(A-P)$，最后一项也计入分母。$M-A$ 同时受到训练顺序、训练方法、进入任务时的模型状态和混合训练所见其他数据的影响。$A-P$ 是净变化，允许先前答错的题在后续学会。

| 底座与基准 | 混合 $M$ | InfLoRA $A$ | InfLoRA $P$ | $M-A$ | $A-P$ | Multi-depth Fisher 8 原机终点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro × CRG | 55.20 | 55.00 | 54.88 | +0.20 | +0.12 | 54.14 |
| Ouro × TRACE | 57.30 | 52.94 | 51.05 | +4.36 | +1.90 | 52.67 |
| Inkling × CRG | 52.89 | 50.16 | 49.88 | +2.73 | +0.27 | 51.99 |
| Inkling × TRACE | 65.42 | 65.86 | 64.68 | −0.44 | +1.18 | 63.75 |

前三行的 InfLoRA 和四行 Fisher 取[高预算汇总](../../../experiments/long_training_retention/report/learning-gaps/summary.csv)的原机记录。Fisher 取 S 列，A800 复评的 P 列单列在源表。Inkling × TRACE 的 InfLoRA 取[动机实验原始分项](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/tables/inkling-trace/immediate.csv)。按未舍入分数计算，TRACE 各任务的指标与样本数不同。跨环境记录不用于归因单个方法改动的效果。

## Ouro × CRG 中的逐题得失

[历史逐项分数](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/tables/ouro-crg/immediate.csv) · [同题对齐的变化](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/tables/ouro-crg/changes.csv)

十项各有 256 题。末项的即时与最终回答相同。下表包含末项，正确题数除以 25.6 得到百分制宏平均。

| 256k 历史轨迹 | 即时正确 | 对变错 | 错变对 | 最终正确 | 即时均分 | 终点均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 顺序 LoRA | 1,402 | 770 | 32 | 664 | 54.77 | 25.94 |
| InfLoRA | 1,408 | 26 | 23 | 1,405 | 55.00 | 54.88 |

在 InfLoRA 的同一份终点答卷上做两种算术替换。

- 如果每项终点得分等于刚学完时的得分，净增加 3 题，即 0.12 个百分点。
- 如果只把全部 26 道对变错改回正确，保留 23 道错变对，终点为 1,431 题，55.90 分，增加 1.02 个百分点。

以提高 2.00 个百分点为例，需要净增加至少 52 题。即使完成第二种替换，也需要其余题净增加至少 26 题。两种替换都固定了已有轨迹，训练干预能改变各阶段的答卷。

## 每项取两条轨迹里较高的即时分数

设 $a_{I,t}$ 和 $a_{L,t}$ 为 InfLoRA 与顺序 LoRA 学完第 $t$ 项时在该项上的正确题数，$p_{I,t}$ 为 InfLoRA 的最终正确题数。首项沿用 InfLoRA，后九项逐项取较大的即时正确题数，并假设这些分数一直不变。

$$
U=\sum_{t=1}^{10}a_{I,t}+\sum_{t=2}^{10}\max(0,a_{L,t}-a_{I,t}),\qquad
\Delta=(U-\sum_t p_{I,t})/25.6.
$$

这是事后取两个标量的较大值，各项可能来自不同历史。该数值无法代表一个可部署模型，也没有限制新方法能达到的分数。取较高分时没有把两个模型答对的题目取并集。

| 来源与预算 | InfLoRA 即时 | InfLoRA 最终 | 第 2–10 项正差之和 | 最大单项正差 | $U$ | $U/25.6$ | $\Delta$ |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 历史 64k | 1,208 | 1,210 | 98 | ab 43 | 1,306 | 51.02 | +3.75 |
| 历史 128k | 1,292 | 1,286 | 119 | binary_alternation 88 | 1,411 | 55.12 | +4.88 |
| 历史 256k | 1,408 | 1,405 | 43 | string_manipulation 31 | 1,451 | 56.68 | +1.80 |
| 本机 256k | 1,306 | 1,304 | 117 | binary_alternation 81 | 1,423 | 55.59 | +4.65 |

历史 256k 第 2–10 项的正差来自 isomorphic_strings 3 题、rotate_matrix 2 题、string_manipulation 31 题和 ab 7 题。若首项也取较高者，另加 9 题，得到 1,460 题，57.03 分。若首项保持 InfLoRA 且把净变化固定为零，离提高 2.00 个百分点所需的 1,457 题还差 6 题。正向迁移、提高即时得分或改变首项都可能改变这笔账。

## 即时分差中的起点与当期变化

每项在刚进入时的正确题数记为 $e$，当期净增量为 $a-e$。下表的差均按顺序 LoRA 减 InfLoRA 计算。历史数据用[完整阶段表](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/docs/motivation/tables/ouro-crg/serial.csv)第 $t-1$ 行与第 $t$ 行的同一个任务列。本机用[逐项记录](../../../experiments/loop_adam/report/tasks.csv)中 `lora-adam` 与 `inflora-adam` 两行的 `entry` 和 `immediate` 字段。表中任务是看过结果后选取的例子。

| 任务 | 来源与预算 | LoRA 进入 → 学完 | InfLoRA 进入 → 学完 | 起点差 | 当期净增量差 | 即时差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| string_manipulation | 历史 64k | 10 → 144 | 7 → 129 | +3 | +12 | +15 |
| string_manipulation | 历史 128k | 43 → 147 | 8 → 125 | +35 | −13 | +22 |
| string_manipulation | 历史 256k | 5 → 153 | 0 → 122 | +5 | +26 | +31 |
| string_manipulation | 本机 256k | 16 → 140 | 4 → 120 | +12 | +8 | +20 |
| isomorphic_strings | 历史 256k | 135 → 235 | 44 → 232 | +91 | −88 | +3 |
| binary_alternation | 历史 256k | 18 → 189 | 32 → 194 | −14 | +9 | −5 |
| binary_alternation | 本机 256k | 0 → 204 | 0 → 123 | 0 | +81 | +81 |
| jugs | 历史 256k | 4 → 64 | 2 → 96 | +2 | −34 | −32 |

起点差与当期净增量差相加等于即时差。起点较高还会缩小可获得的净增量。要把某种更新规则的影响从历史状态差异中分离出来，需要在相同的训练起点比较。

## 两种方法各自能学会哪些题

[八条轨迹的逐题对错](ouro-crg-answers.csv.gz) · [历史训练与评分来源](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e/experiments/inflora_scaling) · [本机 LoRA](../../../experiments/loop_adam/records/lora-adam.json.gz) · [本机 InfLoRA](../../../experiments/loop_adam/records/inflora-adam.json.gz)

以下为事后配对。学习一项任务前，先筛出两种方法在上一阶段都答错的同一道题。第 1 项没有统一的上一阶段，故只看第 2–10 项。“独有”指某方法在该任务刚结束时答对，另一方法从该任务结束直至终点的每个阶段都答错。“再失答”指独有题中该方法自己到终点也答错的题。中间步骤没有评测。末项没有后续阶段，所以对两种方法的再失答数都贡献零。

| 两条轨迹的来源 | 进入时都错 | 刚学完都对 | 仅 LoRA 当时对 | 仅 InfLoRA 当时对 | LoRA 独有 | 其中再失答 | InfLoRA 独有 | 其中再失答 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 64k | 2,070 | 902 | 175 | 93 | 165 | 82 | 77 | 4 |
| 历史 128k | 2,060 | 983 | 163 | 104 | 153 | 101 | 83 | 6 |
| 历史 256k | 2,035 | 1,018 | 121 | 134 | 109 | 73 | 95 | 8 |
| 本机 256k | 2,095 | 1,053 | 167 | 67 | 149 | 102 | 51 | 3 |

历史 256k 中，109 道 LoRA 独有题里有 43 道 string_manipulation，33 道 binary_alternation，17 道 jugs。95 道 InfLoRA 独有题里有 41 道 jugs，21 道 binary_matrix，18 道 binary_alternation。限制为有后续训练的第 2–9 项，独有题分别为 98 和 91 道，再失答分别为 73 和 8 道。

### 相同题目在两次 256k 训练中是否呈现相同差异

对齐历史和本机的四条轨迹，使用相同的种子 101。此处的“共同学会”限定为四条轨迹在进入任务时都错、刚学完时都对。“两次都保住”要求两条 InfLoRA 轨迹都在终点答对，且两条 LoRA 轨迹都在终点答错。反向互换两种方法。末两列另外取两次同一方法的独有题交集，和共同学会的集合不重叠。

| 任务 | 进入时四条都错 | 共同学会 | 仅 InfLoRA 两次都保住 | 反向 | 两次 LoRA 独有 | 两次 InfLoRA 独有 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| binary_alternation | 211 | 53 | 28 | 0 | 7 | 0 |
| binary_matrix | 251 | 230 | 208 | 0 | 0 | 1 |
| caesar_cipher | 256 | 0 | 0 | 0 | 0 | 0 |
| cryptarithm | 256 | 0 | 0 | 0 | 0 | 0 |
| isomorphic_strings | 50 | 41 | 28 | 0 | 0 | 1 |
| jugs | 250 | 27 | 18 | 0 | 3 | 7 |
| rotate_matrix | 210 | 204 | 146 | 0 | 0 | 0 |
| string_manipulation | 233 | 79 | 1 | 0 | 8 | 1 |
| **第 2–9 项** | **1,717** | **634** | **429** | **0** | **18** | **10** |
| ab | 256 | 220 | 0 | 0 | 1 | 0 |
| **第 2–10 项** | **1,973** | **854** | **429** | **0** | **19** | **10** |

第 2–9 项的 634 题中，历史与本机 LoRA 终点各失答 476 和 482 题，InfLoRA 各失答 6 和 7 题。429 题中有 354 题来自两项矩阵任务，去掉两项后对应 75/200。按相同题目配对不保证训练时的隐状态或参数相同。两次训练使用相同种子，不能估计跨种子方差。这一筛选依赖两种基线的输出，不作为训练样本、调参依据或新方法的主评分集合。

### 从逐题文件复算

每行由任务序号 `position`、任务名 `task`、任务内从 0 开始的 `item` 和八列对错组成。列名含来源、预算（千次）与方法。对错字段从 `s` 开始，其后十位是第 1–10 项结束后该题的 pass@1。整个文件含 2,560 道题、204,800 个对错记录。解压后文件的 SHA-256 为 `8568e772d03f938c0b0bb803b7efe9bdcde403434bd8c4fc87f5aa2df2eaa831`。

对第 $t$ 项，用 $L_k,I_k$ 表示两种方法在第 $k$ 项结束时对该任务答对的题集，$Q$ 为该任务全部题目。先取 $Z=Q\setminus(L_{t-1}\cup I_{t-1})$。共同学会为 $Z\cap L_t\cap I_t$。LoRA 独有为

$$
U_L=(Z\cap L_t)\setminus\bigcup_{k=t}^{10}I_k.
$$

其中再失答为 $U_L\setminus L_{10}$，互换 $I,L$ 即得反向。跨两次训练用上标 $h,r$ 区分历史和本机。共同学会取两次共同学会的交集 $C$，仅 InfLoRA 两次都保住为 $(C\cap I_{10}^h\cap I_{10}^r)\setminus(L_{10}^h\cup L_{10}^r)$。两次独有题为 $U_L^h\cap U_L^r$ 及其反向。

历史数据取所链接版本的 `plain/records` 和 `records/ouro-crg`，64k InfLoRA 的第 1–9 阶段取 `extra/records/ouro-crg/recovered-64000.zip`。第 1–9 项即时命中与 `diagonal/records/ouro-crg` 逐题核对。所有历史文件的同任务题目 ID 列表相同。本机按相同顺序使用 `cells[].pass`，逐格核对 ID 列表摘要。八条轨迹共 800 格分数均与原阶段表或本机记录一致。只存对错，不存提示或答案。

## InfLoRA 每个任务的实际秩

[历史 256k 标定日志](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/experiments/inflora_scaling/evidence/ouro-crg/inflora-256000-10.json) · [统计口径](https://github.com/ivowang/LoopLoRA/blob/b861352f560c14cd3a9341646d3663e24578ef7e/experiments/inflora_scaling/ledger.py#L26-L46)

48 个 Q/V 投影在十项开始时的最小和最大秩均为 8。每次任务结束并更新历史子空间后，在 48 个投影上取剩余维数的最小值，依次为 1,764、1,607、1,439、1,038、822、726、544、443、225、113。第九项后的 225 对应进入第十项的可用维数下限。最小值可能来自不同投影。这些数值不衡量可用方向与新任务梯度的对齐程度。

## 三个容易混淆的参照

1. 历史 InfLoRA 原机终点为 1,405 题，54.88 分。[历史权重复评](../../../experiments/lgr/report/README.md)为 1,406 题，54.92 分。[本机重新训练](../../../experiments/loop_adam/README.md)为 1,304 题，50.94 分。复评与重训相差 102 题，其中 binary_alternation 贡献 74 题。现有记录无法把差距归因于单一环境因素。
2. [只混合已见任务的对照](../../../experiments/long_training_retention/report/learning-gaps/prefix.md)在 256k 下给出 56.25 的分项即时均值，各阶段分别训练。它与一个混合模型训练完全部任务后的 55.20 分分属不同计算。
3. [相邻快照混合](../../../experiments/depth_mix/report/README.md)的当期均分只计第 2–10 项，旧项按每次切换等权。混合安排只作用于本次推理，未带入后面的训练。本页的 $A$ 和 $P$ 按全部十项等权计算。

# Scaling Continual Learning on Looped Transformers

**在 Looped Transformer 上，什么条件下串行学习可以接近混合训练？**

[问题与分解图](docs/empirical_study/README.md) · [逐题训练量分析](docs/empirical_study/exposure-dynamics/README.md) · [逐轮权重干预](docs/empirical_study/recurrent-switch/README.md) · [逐轮读出](docs/empirical_study/loop-readout/README.md)

[实验协议](docs/motivation/protocol.md) · [训练量曲线](docs/motivation/exposure/README.md) · [任务数曲线](docs/motivation/task-count/README.md) · [逐任务查分](docs/motivation/README.md#按训练量查逐任务分数) · [各档分差](docs/empirical_study/serial-vs-mixed.md) · [三领域 SFT 与 GRPO](docs/empirical_study/ouro-pilot/results.md) · [复现记录](docs/studies/motivation-handoff/README.md)

## 比较设置

原实验使用 Ouro-1.4B Base 的四轮循环和 Inkling 2 Mini Base 的三轮循环。两者只在原生末轮计算答案交叉熵。CRG Algorithmic 的十项任务按发布顺序排列，TRACE 的八项任务采用顺序 1。下表使用原机开发集结果，训练种子为 101。CRG 统计各任务的 pass@1，TRACE 统计各任务的原始指标。均在基准内等权平均并换算为百分制。

- **训练量。** 固定完整任务集合，总样本暴露量从 1k 到 256k 逐档翻倍。1k 表示参与监督更新的 1,000 条次，重复样本重复计数。CRG 的训练池共 16,000 条，TRACE 共 7,047 条。每档串行训练从底座独立开始，混合组取同一条全任务训练轨迹上的对应快照。
- **已见任务数。** 在 Ouro × CRG 上，分别固定每项 400、1,600、6,400、12,800 和 25,600 条次，依次加入任务。第 $k$ 阶段只比较前 $k$ 项。混合对照仅用相同的 $k$ 项及相同的累计暴露量训练。
- **训练方式。** 批内混合 LoRA 和串行原始 LoRA 全程训练同一组 rank-8 Q/V 因子，学习率 0.0003，AdamW 连续更新。串行原始 LoRA 只覆盖 Ouro × CRG。串行 InfLoRA 在四组上均有记录，每项每个投影的秩上限为 8，固定输入方向，训练输出因子，学习率 0.0005，每项重建 AdamW。标定前向单列。每组对照按任务匹配训练样本和重复次数，并匹配总更新步数和监督 token 总量。批内按监督 token 数归一化。

## 即时成绩、最终成绩与混合对照

令 $P_{j,i}$ 为串行训练学完第 $j$ 项后在任务 $i$ 上的分数。$M_i$ 为相同预算下混合模型的分数，$I_i=P_{i,i}$ 为刚学完该任务时的分数，$F_i=P_{T,i}$ 为学完全部 $T$ 项后的分数。用 $M,I,F$ 表示各自的任务均值。$I$ 汇总了不同阶段的检查点，$M$ 和 $F$ 各对应一个终点模型。

$$
F-M = (I-M) + (F-I).
$$

沿用原报告的串行减混合方向。$I-M$ 比较两个训练时点和数据历史不同的模型。$F-I$ 是同一串行轨迹上各项后续变化的均值，含末项的零变化。净变化允许得分与失分相抵。表中分差按未舍入值计算，单位为百分点。

### 总暴露量 256k

| 底座 × 基准 | 串行方法 | 混合 $M$ | 即时 $I$ | 最终 $F$ | $I-M$ | $F-I$ | $F-M$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro × CRG | 原始 LoRA | 55.20 | 54.77 | 25.94 | −0.43 | −28.83 | −29.26 |
| Ouro × CRG | InfLoRA | 55.20 | 55.00 | 54.88 | −0.20 | −0.12 | −0.31 |
| Ouro × TRACE | InfLoRA | 57.30 | 52.94 | 51.05 | −4.36 | −1.90 | −6.26 |
| Inkling × CRG | InfLoRA | 52.89 | 50.16 | 49.88 | −2.73 | −0.27 | −3.01 |
| Inkling × TRACE | InfLoRA | 65.42 | 65.86 | 64.68 | +0.44 | −1.18 | −0.74 |

[原机未舍入均分](docs/studies/motivation-handoff/archive/exposure.csv) · [逐项原始分数](docs/studies/motivation-handoff/archive/tasks.csv) · [逐题得失](docs/motivation/notes/plain.md)

### 均分与逐任务分差

四组共 36 个 InfLoRA 终点，其中 12 个的最终平均分与混合组相差不超过 1 分。这 12 个终点中有 9 个至少一项任务落后混合组超过 5 分。把均分范围扩至 2 分，对应计数为 24 和 19。以上是对原有曲线的事后计数。原实验未预设等效界限，同一组中的九个混合终点共享训练轨迹。[分档明细和计算口径](docs/empirical_study/serial-vs-mixed.md)

在 [Ouro × CRG 16k](docs/motivation/notes/task-count.md#从九项到十项)，InfLoRA 与十任务混合模型相比，前九项共多答对 34 题。最后一项 `ab` 在两组中分别答对 131 和 197 题，各 256 题，分差为 −25.78 分。该项的即时检查点即最终检查点。十项合计少答对 32 题，均分相差 −1.25 分。

在 [Ouro × TRACE](docs/motivation/exposure/ouro-trace/immediate.md)，64k 与 256k 两档的 $F-M$ 分别为 +0.40 和 −6.26 分。对应的 $I-M$ 分别为 +0.19 和 −4.36 分，$F-I$ 分别为 +0.21 和 −1.90 分。两档串行模型独立训练。

### 固定题目后的即时与最终表现

Ouro × CRG 的前九项共 2,304 题。第十项学完时即为最终模型，故在此项分析中单独排除。普通串行 LoRA 刚学完某一项时答对、最终答错记为丢题，反向变化记为补对。对这九项的正确题数有 $F-M=(I-M)-\text{丢题}+\text{补对}$。下表的最后一列只以混合终点答对且串行终点答错的题为分母。

| 暴露量 | 即时差 $I-M$ | 丢题 | 补对 | 最终差 $F-M$ | 混合独对中串行即时答对 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4k | −226 | 224 | 103 | −347 | 131 / 411（31.87%） |
| 256k | −7 | 770 | 32 | −745 | 673 / 789（85.30%） |

逐一去掉前九项中的任一项，最后一列从 4k 到 256k 的变化在 +42.09 至 +59.75 个百分点之间。256k 时，串行普通 LoRA 与静态 InfLoRA 共同即时答对 1,012 题，其中两者最终分别丢 667 题和 12 题。两种方法的累计容量和训练设置不同。

对两个独立训练预算，在两边即时答对的同一批题上统计丢题差，另计仅一侧即时答对的题所贡献的净变化。16k 与 256k 两档普通串行的丢题数相差 +222 题，其中共同的 832 题贡献 +37 题，仅一侧即时答对的题贡献 +185 题。128k 与 256k 相差 +59 题，其中共同的 1,021 题贡献 +61 题，另两组净贡献 −2 题。共同题丢题率差在两处分别为 +4.45 和 +5.97 个百分点。逐一剔除任务后的范围分别为 [−2.83, +7.58] 和 [+1.03, +9.23] 个百分点。

![各档训练量之上共同题的丢题变化和即时正确题构成的变化](docs/empirical_study/exposure-dynamics/figures/decomposition.png)

以上为种子 101、一个任务顺序的事后分析。训练预算间不共享串行轨迹，九个混合对照来自同一轨迹。[逐题联合分布、五档阶段路径与区间](docs/empirical_study/exposure-dynamics/README.md)

### 计分与换机复现

- [TRACE 格式复算](docs/motivation/notes/trace.md)保留原回答。Inkling × TRACE 2k 的 InfLoRA 与混合终点差值，按原指标为 −32.32 分，按五项任务的空白复算规则为 −10.84 分。原表保留原指标。
- [固定权重复评](docs/studies/motivation-handoff/replication/README.md)在 A800 上重新合并原机因子并生成。Inkling × TRACE 256k 的 InfLoRA 与混合组分差在原机为 −0.739 分，在接收端为 +0.104 分。复评与重训数据单独保存。

## 固定相邻检查点，改变四轮中使用新权重的位置

Ouro × CRG 串行 LoRA 在四项开发任务和 16k、128k、256k 三档上逐题替换各轮的 Q/V。每项 256 题。固定四轮总计算，末轮读出。以给定正确前缀的答案正文平均对数概率计，更新前两轮减更新后两轮在 12 组中有 10 组为正。使用同一对 128k 的第 8、9 阶段权重时，字符串同构为 −0.621，矩阵旋转为 +0.024 nat/token。逐题配对 95% 区间分别为 [−0.884, −0.377] 和 [0.009, 0.039]。四项任务按已有阶段变化选取，使用单种子单顺序。

在 256k，二进制矩阵分别更新前半与后半的对数概率变化之和为 −0.171，四轮一起更新为 −0.586。矩阵旋转的相应变化为 −0.158 与 −0.539。[16 种轮次组合、逐题区间与分项](docs/empirical_study/recurrent-switch/README.md)

## 三领域持续后训练

[实验结果和逐项观察](docs/empirical_study/ouro-pilot/results.md) · [训练成本](docs/empirical_study/ouro-pilot/costs.md) · [复现与核验](docs/empirical_study/ouro-pilot/reproduction.md)

在 Ouro-1.4B Base 上交叉比较训练目标与数据顺序。模型迭代四轮，训练信号只来自末轮。先用 1,152 道独立示范做 96 步共同的混合监督热身，冻结该增量，再为四组创建初始值相同的 rank-8 Q/V LoRA。训练题来自 [Dolci 候选池](docs/empirical_study/post-training-evidence.md)，按问题划分，示范经过相应的数学、程序或指令核验。四组在每个领域各用相同的 768 道题，每题出现一次，合计每组 2,304 道题、192 步。优化器在全部阶段连续更新。两组正式 SFT 的监督 token 数均为 883,929。各领域的示范 token 数依次为 480,169、109,270 和 294,490。[实际预算与过滤统计](docs/empirical_study/ouro-pilot/data.md)

| 目标 | 串行 | 混合 | 每题回答数 | 学习率 |
| --- | --- | --- | ---: | ---: |
| 监督微调 | 数学、代码、指令依次各 64 步 | 每步每领域 4 题 | 1 条已核验示范 | 0.0002 |
| 可验证奖励强化学习 | 同一顺序与阶段长度 | 每步每领域 4 题 | 8 条在线采样 | 0.00005 |

监督微调对每条回答取末轮 token 交叉熵均值。强化学习用二值奖励和按题标准化的组内优势，整批样本做一次 GRPO 更新，参照策略固定为共同起点。两种目标均先对单条回答的 token 损失取均值，再等权平均回答。训练提示数及更新步数相同，两种目标的生成量、训练 token 数及计算开销另计。[训练协议与损失](docs/empirical_study/ouro-pilot.md) · [外部评测集](docs/empirical_study/public-data.md)

对领域 $i$，令 $S^a_{t,i}$ 表示轨迹 $a$ 在第 $64t$ 次更新后的分数，$s_i$ 为该领域在串行轨迹中的阶段编号，$\Delta$ 表示相同训练目标下串行减去混合。两条轨迹使用相同的阶段窗口。终点差可以分解为

$$
\Delta S_{3,i} = \Delta S_{s_i-1,i}
+\Delta(S_{s_i,i}-S_{s_i-1,i})
+\Delta(S_{3,i}-S_{s_i,i}).
$$

三项分别为进入该阶段前的分差、该窗口内的增益差，以及此后到终点的净变化差。混合训练在每个窗口都接触全部领域。最后一个窗口没有后续训练。各深度的推理比较使用同一份四轮训练的权重。

### 共同起点的读出与解码

固定每个领域 96 道开发题，在不同读出轮数下从头生成。表内三个数分别是贪心单答通过率、温度 1 的采样通过率、每题八次采样中至少通过一次的题目比例，单位均为 %。

| 读出轮数 | 数学 | 代码 | 指令 |
| ---: | ---: | ---: | ---: |
| 1 | 5.21 / 0.00 / 0.00 | 36.46 / 11.20 / 21.88 | 13.54 / 12.11 / 18.75 |
| 2 | 26.04 / 4.95 / 16.67 | 65.63 / 37.37 / 59.38 | 23.96 / 13.67 / 27.08 |
| 3 | 36.46 / 22.40 / 56.25 | 70.83 / 54.95 / 80.21 | 31.25 / 23.96 / 48.96 |
| 4 | 33.33 / 27.47 / 61.46 | 68.75 / 56.90 / 83.33 | 32.29 / 26.56 / 52.08 |

在原生四轮，数学、代码、指令分别有 58、54、41 题的八次采样中同时出现 0 和 1 的奖励。数学从三轮到四轮的贪心单答通过数从 35 降至 32，采样通过数从 172/768 升至 211/768。[逐题配对、格式与长度统计](docs/empirical_study/ouro-pilot/observations.md) · [图](docs/empirical_study/ouro-pilot/figures/initial-depth.png)

### 四轮开发集首评

以下均分按数学、代码、指令等权计算。ARC-Challenge 单独使用 297 道保留开发题，对合法单字母选项做贪心选择。贪心单答的分差为串行减混合，按未舍入的分数计算。

| 目标及顺序 | 数学 | 代码 | 指令 | 三领域均分 | ARC-Challenge |
| --- | ---: | ---: | ---: | ---: | ---: |
| 共同起点 | 33.33 | 68.75 | 32.29 | 44.79 | 87.88 |
| SFT 串行 | 44.79 | 72.92 | 34.38 | 50.69 | 88.55 |
| SFT 混合 | 40.63 | 72.92 | 37.50 | 50.35 | 86.53 |
| SFT 分差 | +4.17 | 0.00 | −3.13 | +0.35 | +2.02 |
| GRPO 串行 | 38.54 | 70.83 | 43.75 | 51.04 | 87.88 |
| GRPO 混合 | 36.46 | 72.92 | 41.67 | 50.35 | 87.54 |
| GRPO 分差 | +2.08 | −2.08 | +2.08 | +0.69 | +0.34 |

SFT 在三领域的 288 道题中有 19 题仅串行组通过、18 题仅混合组通过。按领域分层、按题配对重采样 10,000 次，均分差的 95% 百分位区间为 [−3.82, +4.51]。该区间的重采样单位为开发题，固定训练种子和顺序。指令题中分别有 4 条和 7 条回答在达到生成上限时仍通过约束核验。若对所有因长度上限而停止的回答（`end=length`）记零分，两组指令均为 29/96。[各读出轮数和训练阶段](docs/empirical_study/ouro-pilot/stages.md) · [同题比较](docs/empirical_study/ouro-pilot/tables/paired-effects.csv) · [截断复算](docs/empirical_study/ouro-pilot/tables/cap-sensitivity.csv)

GRPO 在上述 288 道题中有 17 题仅串行通过、15 题仅混合通过，均分差的 95% 区间为 [−3.13, +4.51]。GRPO 的串行减混合分差再减去 SFT 对应分差是 +0.35 个百分点，以同题的四个判分结果计算，95% 区间为 [−5.56, +6.25]。GRPO 的指令开发题中，串行和混合分别有 4、7 条截断通过。将这些项改判为失败后，指令通过数分别为 38/96 和 33/96。

两组 GRPO 各生成 18,432 条训练回答。串行和混合的训练回答 token 分别为 7,420,409 和 7,387,932。2,304 道训练题中，1,101 题两组的八条回答均出现不同奖励，174 题仅串行组出现，173 题仅混合组出现，856 题两组均未出现。训练过程中在线采样的回答与开发集贪心单答分开计数。[逐领域采样记录](docs/empirical_study/ouro-pilot/observations.md#三领域完成后的在线奖励) · [匹配训练题](docs/empirical_study/ouro-pilot/tables/rl-matched.csv)

### 读出轮数与训练阶段

第 64 步时，串行训练使用了 768 道数学题，混合训练每领域已使用 256 题。原生四轮下，SFT 串行与混合分别通过 130/288、131/288 道三领域开发题，GRPO 分别通过 135/288、136/288 道。同一时点，SFT 有 45 道开发题在两组间判分不同，GRPO 有 21 道。[第一个窗口的在线奖励和开发成绩](docs/empirical_study/ouro-pilot/observations.md#grpo-的第一个-64-步窗口) · [逐题配对统计](docs/empirical_study/ouro-pilot/tables/interim-effects.csv)

固定四轮训练权重，在各深度分别从第一个答案 token 开始生成。下表以数学、代码和指令为三个等权领域。分差为三领域均分之差，按串行减混合计算，单位为百分点。ARC 单列在[各轮任务表](docs/empirical_study/ouro-pilot/stages.md)。

| 读出轮数 | SFT 串行 | SFT 混合 | SFT 分差及 95% 区间 | GRPO 串行 | GRPO 混合 | GRPO 分差及 95% 区间 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.01 | 18.40 | −1.39 [−4.51, +1.74] | 20.83 | 21.88 | −1.04 [−3.47, +1.39] |
| 2 | 36.11 | 36.46 | −0.35 [−4.51, +3.47] | 41.32 | 40.28 | +1.04 [−2.43, +4.51] |
| 3 | 46.88 | 46.53 | +0.35 [−3.82, +4.17] | 48.61 | 49.31 | −0.69 [−4.51, +3.13] |
| 4 | 50.69 | 50.35 | +0.35 [−3.82, +4.51] | 51.04 | 50.35 | +0.69 [−3.13, +4.51] |

数学在串行 SFT 第 64 步到第 192 步之间，三轮读出由 37/96 变为 37/96，9 题新增通过、9 题不再通过。四轮由 31/96 变为 43/96，16 题新增通过、4 题不再通过。相同训练阶段内的净变化在两个读出轮数间相差 12.50 个百分点，同题重采样的 95% 区间为 [0.00, +25.00]。[读出轮数与阶段分差图](docs/empirical_study/ouro-pilot/figures/time-depth.png) · [逐阶段变化差](docs/empirical_study/ouro-pilot/tables/stage-interaction.csv)

原生四轮下，串行 GRPO 在数学阶段结束和最终分别答对 36、37 题，5 题不再通过、6 题新增通过。代码阶段结束和最终均答对 68 题，2 题不再通过、2 题新增通过。指令开发题从共同起点的 31 题变为第 128 步的 39 题，再变为第 192 步的 42 题。串行前 128 步只接触数学和代码。相应混合轨迹的指令通过数依次为 31、38、40。[四组训练曲线](docs/empirical_study/ouro-pilot/figures/stage-scores.png) · [阶段增益分解](docs/empirical_study/ouro-pilot/figures/gap-components.png)

### ARC 开发集的选项顺序检查

串行 SFT 在第 64、128、192 步的三轮读出分别答对 262、241、260 道 ARC 开发题，分母为 297。第 64 到 128 步有 29 题改选，其中 23 题由对变错，19 题由对变错且改选 D。29 题在第 192 步均恢复第 64 步的选项。四轮读出在相同的三个时间点分别答对 260、252、263 题。

在看到原序差异后，对 293 道四选题做补充检查。保留字母标签，将内容循环移位并同步调整正确选项。每个选项在每个位置出现一次。表中每组三个百分数依次对应第 64、128、192 步。四序均分使用 1,172 个版本，正确选项非 D 的版本共 879 个，内容一致率按 293 道题计算。

| 串行 SFT 读出 | 四序平均正确率 | 正确选项非 D 时选 D | 四序均选择相同内容 |
| --- | ---: | ---: | ---: |
| 三轮 | 84.39 / 79.01 / 86.43 | 8.08 / 18.32 / 5.80 | 73.38 / 61.77 / 78.16 |
| 四轮 | 85.67 / 82.94 / 87.97 | 5.57 / 7.96 / 5.12 | 76.45 / 70.31 / 81.57 |

D 同时是第四个字母和最后位置。此检查没有交换字母与位置的映射。所有主结果使用最初的选项顺序。[四组统计、排除引用题后的复算及区间](docs/empirical_study/ouro-pilot/arc-check.md) · [选项轮换图](docs/empirical_study/ouro-pilot/figures/arc-order.png)

### 原生四轮外部评测

共同起点和各终点分别评测 16,648 道外部题目。数学、编程和指令遵循使用贪心单答，生成上限为 1,024 token。MMLU-Pro 和 ARC-Challenge 在合法字母中选择。LiveCodeBench 使用 v6 中 2025 年 1–4 月的 182 道题。指令遵循使用严格题目通过率。[11 套外部评测、通过题数与配对区间](docs/empirical_study/ouro-pilot/external.md) · [各终点相对共同起点的变化](docs/empirical_study/ouro-pilot/figures/versus-start.png)

表中为首评通过率和同目标下的串行减混合分差。分差单位为百分点，按题目计数计算。每套评测使用本实验的提示、生成和计分协议。

| 外部测试集 | 题数 | 共同起点 | SFT 串行 | SFT 混合 | SFT 差 | GRPO 串行 | GRPO 混合 | GRPO 差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH-500 | 500 | 70.20 | 69.40 | 70.20 | −0.80 | 70.60 | 68.60 | +2.00 |
| GSM8K | 1,319 | 88.86 | 87.87 | 87.64 | +0.23 | 89.23 | 88.70 | +0.53 |
| AIME 2024 | 30 | 6.67 | 6.67 | 6.67 | 0.00 | 6.67 | 3.33 | +3.33 |
| AIME 2025 | 30 | 6.67 | 6.67 | 13.33 | −6.67 | 6.67 | 6.67 | 0.00 |
| HumanEval+ | 164 | 73.17 | 72.56 | 72.56 | 0.00 | 71.34 | 70.73 | +0.61 |
| MBPP+ | 378 | 57.94 | 56.35 | 56.08 | +0.26 | 59.79 | 58.73 | +1.06 |
| LiveCodeBench v6 子集 | 182 | 17.58 | 18.68 | 16.48 | +2.20 | 16.48 | 15.38 | +1.10 |
| IFEval | 541 | 55.08 | 57.12 | 57.67 | −0.55 | 55.82 | 59.33 | −3.51 |
| IFBench | 300 | 21.00 | 19.67 | 18.33 | +1.33 | 21.33 | 24.00 | −2.67 |
| MMLU-Pro | 12,032 | 37.28 | 36.61 | 36.63 | −0.02 | 36.28 | 40.87 | −4.59 |
| ARC-Challenge | 1,172 | 86.77 | 87.12 | 86.77 | +0.34 | 87.03 | 86.60 | +0.43 |

MMLU-Pro 中，共同起点、串行 SFT、混合 SFT 依次答对 4,486、4,405、4,407 道，分母为 12,032。仅串行终点答对 259 道，仅混合终点答对 261 道。HumanEval+ 中，两个 SFT 终点均答对 119/164 道，各有 6 道仅本组答对。

MMLU-Pro 上 GRPO 串行和混合分别有 226 和 778 题仅本组答对。在共同起点答错的题中，分别有 64 和 569 题仅本组答对。在起点答对的题中，这两个计数为 162 和 209。两部分的净差为 −505、−47 题，合计 −552 题，分差 −4.59 个百分点，95% 区间 [−5.10, −4.07]。两组选择 A 的次数分别为 5,178 和 3,391。[按起点拆分的逐项计数](docs/empirical_study/ouro-pilot/tables/gap-sources.csv) · [选项顺序核验](docs/empirical_study/ouro-pilot/mmlu-check.md)

IFEval 上 GRPO 的串行和混合分差为 −3.51 个百分点。两组因长度上限停止且通过全部约束的回答分别有 55 和 72 条。将这部分记零分，分差为 −0.37 个百分点。IFBench 上分别有 11 和 17 条，分差由 −2.67 变为 −0.67 个百分点。以上复算使用同一批回答。[截断敏感性](docs/empirical_study/ouro-pilot/tables/cap-sensitivity.csv)

### MMLU-Pro 选项位置与起点拆分

在外部首评之后增加选项顺序检查。每题有 $K$ 个选项，$3\leq K\leq10$。对同一道题的选项内容做 $K$ 次循环移位，含原序。字母固定，每个选项内容在各位置出现一次，金标随内容移动。对共同起点和四个终点共生成 569,950 个单字母选择。每一题在同一进程中评测全部权重和全部移位，固定六处归约分块为 1024。先在题内平均，再在 12,032 道题之间等权平均。区间按问题配对重采样。

| 目标 | 同进程原序差 | 循环串行 | 循环混合 | 循环差与 95% 区间 | 循环差减原序差与 95% 区间 |
| --- | ---: | ---: | ---: | --- | --- |
| SFT | −0.17 | 36.92 | 36.58 | +0.34 [+0.20, +0.48] | +0.51 [+0.18, +0.86] |
| GRPO | −4.76 | 36.43 | 40.99 | −4.56 [−4.79, −4.32] | +0.21 [−0.25, +0.65] |

首评中，共同起点错选 A 的 3,718 道题里，串行 GRPO 和混合 GRPO 在终点分别答对 20 和 463 道。共同起点选其他错误字母的 3,828 道题里，分别答对 136 和 198 道。起点答对的 4,486 道题里，分别仍答对 4,209 和 4,256 道。三组净差依次为 −443、−62 和 −47 道。

对循环移位的每个版本按对应的共同起点分组。三组对全体题的 GRPO 分差贡献依次为 −3.57、−0.58 和 −0.42 个百分点，使用未舍入值求和为 −4.56 个百分点。金标非 A 时的误选 A 比例先在题内计算再平均，串行和混合分别为 39.01% 和 23.27%。选项内容在每种字母位置下均有观察，字母和位置始终绑定。按文本规则筛选后保留 10,456 道题，GRPO 循环差为 −4.62 个百分点。按题干和选项多重集将全体题合并为 11,874 组后，等权分差为 −4.60 个百分点。[完整计数与复算口径](docs/empirical_study/ouro-pilot/mmlu-check.md) · [起点分差来源图](docs/empirical_study/ouro-pilot/figures/mmlu-origins.png) · [按位置的选择与正确率](docs/empirical_study/ouro-pilot/figures/mmlu-positions.png)

### 字母偏好与实际改选

在固定归约、原始题序的 12,032 题中，SFT 串行与混合选择不同字母的有 1,110 题，其中 249 题仅串行正确、270 题仅混合正确。GRPO 有 2,351 题选择不同字母，206 题仅串行正确、779 题仅混合正确。GRPO 混合选其他字母、串行选 A 的 1,882 题中，有 648 题仅混合正确、124 题仅串行正确、1,110 题均错。

设串行只在混合的合法选项分数上增加一组与题目无关的字母常数 $b$，两个模型采用相同的固定字母优先级来处理平局。若从混合的 $i$ 换到串行的 $j$，必有 $b_j>b_i$。在每个选项数内，按所有可能的偏好顺序求最少的逆向改选数，再对选项数求和。SFT 至少 254 次改选、GRPO 至少 204 次改选无法用上述固定偏好复现。若仅在两个模型对错不同的题上单独计算，不能复现串行所选具体字母的下界分别为 122 / 519 和 80 / 985。进一步放宽为只复现正确与否，允许答错时改选任一错误字母，下界分别为 45 / 519 和 50 / 985。[计算与方向分解图](docs/empirical_study/loop-readout/label-bound.md)

### 同一检查点的第 3 轮与第 4 轮

种子 101，MMLU-Pro 的 1,536 道十选一题，每题作十个循环移位。本表使用同一前向中的逐轮合法字母分数。[固定归约 vLLM 的末轮对照](docs/empirical_study/loop-readout/tables/pilot-backend-change.csv)另列。下表按题和排列的 15,360 个组合统计。第 3、4 轮之间没有训练。百分比按未舍入计数计算。

| 目标 | 调度 | 第 3 轮 | 第 4 轮 | 双方第 3 轮均错后纠正率 | 双方第 3 轮均对后保留率 | 所有对转错次数 |
|---|---|---:|---:|---:|---:|---:|
| SFT | MCI | 34.96 | 35.23 | 5.73 | 90.22 | 642 |
| SFT | MIX | 35.19 | 34.80 | 5.30 | 90.08 | 711 |
| GRPO | MCI | 34.21 | 34.51 | 4.87 | 90.51 | 560 |
| GRPO | MIX | 37.88 | 40.12 | 8.09 | 94.56 | 564 |

GRPO 的串行减混合从 −3.68 变为 −5.61 个百分点，差值变化为 −1.93，95% 逐题配对区间为 [−2.52, −1.35]。第 3 轮共同错误的 9,176 次中，第 4 轮有 108 次仅串行答对、403 次仅混合答对。共同正确的 4,889 次中，串行改错 464 次、混合改错 266 次。第 3 轮仅各自答对的组合又分别贡献了 96 和 298 次改错。这一条件分组在观察逐轮分差后补充。[按题分组、计数与区间](docs/empirical_study/loop-readout/README.md)

![同一检查点的两次读出](docs/empirical_study/loop-readout/figures/pilot-moves-MCI.png)

### 同一题的新排列

从十个循环移位中估计每道题各位置的平均分，另在三个从未出现的排列上读出。每个排列都对十个合法字母的分数做中心化。全局偏好来自独立 512 道校准题。错配对照使用同类别其他 8 道题，各自校正后对正确率取平均。下表为第 4 轮，所有偏好估计均不使用正确答案。本题校正需要该题原十次额外前向。

| 读出 | SFT · MCI | SFT · MIX | GRPO · MCI | GRPO · MIX | GRPO 差 |
|---|---:|---:|---:|---:|---:|
| 原始读出 | 35.05 | 34.35 | 34.27 | 39.78 | −5.51 |
| 减全局偏好 | 38.67 | 38.93 | 38.85 | 42.51 | −3.67 |
| 减同领域其他题的偏好 | 37.87 | 37.93 | 38.53 | 41.25 | −2.72 |
| 减本题偏好 | 41.17 | 40.86 | 41.78 | 42.86 | −1.09 |

GRPO 串行与混合相对各自原始读出分别增加 7.51 和 3.08 分。分差变化为 +4.43 [3.21, 5.66]，相对去全局偏好的分差变化为 +2.58 [1.50, 3.65]。SFT 分差相对原始读出变化为 −0.39 [−1.28, +0.48]。区间以同一道题的全部排列为抽样单位。[新排列协议](docs/empirical_study/loop-readout/permutation-protocol.md) · [全部读出与分解](docs/empirical_study/loop-readout/README.md)

固定第 3 轮的原始分组，在 4,608 次新排列上对比 GRPO 第 4 轮减本题偏好前后的答对次数。串行净增 346 次，混合净增 142 次。分差变化来自下列四组。表中贡献为两侧净增次数之差除以 4,608 再乘 100。

| 第 3 轮 | 次数 | 串行净增 | 混合净增 | 分差变化贡献 |
|---|---:|---:|---:|---:|
| 双方都错 | 2,769 | +351 | +313 | +0.82 |
| 双方都对 | 1,464 | −78 | −137 | +1.28 |
| 仅串行对 | 93 | −56 | −25 | −0.67 |
| 仅混合对 | 282 | +129 | −9 | +2.99 |

双方都对组的正确率在校正前为 89.75% 和 93.78%，校正后均为 84.43%。双方都错组从 4.80% 和 7.91% 变为 17.48% 和 19.21%。另取 128 题，每题 90 个错位字母编号与内容位置组合。按标准编号时对应的字母减去本题偏好，较按物理位置减去偏好，GRPO 串行和混合分别高 4.35 [3.13, 5.56] 和 4.31 [3.13, 5.50] 分。[分组协议](docs/empirical_study/loop-readout/matched-protocol.md) · [分组逐项表](docs/empirical_study/loop-readout/tables/pilot-held-strata.csv) · [编号对照](docs/empirical_study/loop-readout/tables/pilot-numbering.csv)

### 相同权重的重复解码

在 13 个四轮检查点上额外进行换卡、正序配对、逆序配对三次贪心生成。配对将同目标和步数的串行与混合权重放入同一引擎依次加载。每次使用相同的 288 道三领域开发题和 297 道 ARC 开发题。下表为三领域中串行减混合的答对题数。按题重采样的区间固定该次解码结果，未覆盖重新生成或训练的变动。

| 目标与步数 | 首评 | 换卡 | 正序配对 | 逆序配对 |
| --- | ---: | ---: | ---: | ---: |
| SFT 第 192 步 | +1 | +1 | −1 | +1 |
| GRPO 第 128 步 | +9 | +11 | −2 | +11 |
| GRPO 第 192 步 | +2 | +2 | +2 | −8 |

GRPO 终点在首评中，串行和混合分别通过 147 和 145 题，在逆序配对中分别通过 143 和 151 题。四次均由串行单独答对 6 题，均由混合单独答对 13 题。将底座及适配器在 CPU 独立合并，13 份检查点各自的 QKV 摘要均与两种配对生成一致。另对 6 处归约分块分别进行单项控制，首评没有逐进程记录这些分块。[配对结果、控制条件及计算开销](docs/empirical_study/ouro-pilot/decode-check.md) · [固定归约设置复核](docs/empirical_study/ouro-pilot/fixed-decode.md)

另一组复核将六处归约分块均固定为 1024，对同一任务的串行与混合面板使用同一进程依次加载两组权重，共计 107 个面板、90,845 条回答。四轮三领域终点的 SFT 串行和混合分别为 143/288、149/288，分差 −2.08 个百分点，95% 区间 [−6.60, +2.08]。GRPO 分别为 147/288、152/288，分差 −1.74 个百分点，95% 区间 [−5.56, +2.08]。两者的分差均比首评少 7 题。MMLU-Pro 上 GRPO 分别为 4,351/12,032、4,924/12,032，分差 −4.76 个百分点，95% 区间 [−5.27, −4.25]。[两种设置下的逐题分差变化](docs/empirical_study/ouro-pilot/tables/fixed-pairs.csv) · [分差图](docs/empirical_study/ouro-pilot/figures/fixed-gaps.png)

固定设置的 HumanEval+ 上，串行和混合 GRPO 分别通过 119 和 117 题，分差 +1.22 个百分点。混合组有两次复判通过 116 题，对应分差 +1.83 个百分点。五组依次全量复判时各自的通过数与初次判分一致。[计分差异与复查记录](docs/empirical_study/ouro-pilot/fixed-decode.md#计分复查记录)

### 指令约束数量与组合

事后按发布方的约束标识符分组，参考集合为热身和正式训练中的 1,152 道指令题。比较同一题内约束的标识符及重复次数，忽略排列、参数值和题面。组合出现过要求标识符多重集与一道训练题的完整标识符多重集相同。IFEval 的 25 种约束中有 23 种在参考集合出现过。下表列出 GRPO 终点的严格通过数。后三行将 236 道多约束题分组。

| IFEval | 题数 | 首评串行 | 首评混合 | 固定设置串行 | 固定设置混合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单约束 | 305 | 227 | 226 | 227 | 229 |
| 多约束 | 236 | 75 | 95 | 73 | 85 |
| 组合在训练中出现过 | 50 | 16 | 19 | 15 | 17 |
| 单项均出现过，组合未出现 | 163 | 54 | 69 | 53 | 63 |
| 仅部分单项出现过 | 23 | 5 | 7 | 5 | 5 |

50 道训练中出现过的组合均有两个不同标识符。163 道单项已见且组合未见的题目中，111 道有两项，52 道有三项，17 道含重复标识符。在这 163 道题中，只保留包含两个不同标识符且各出现一次的 104 道题，串行和混合首评分别通过 40、50 道，固定设置分别为 39、47 道。其中 79 道题的两项标识符在更长的训练组合中共现过，两个版本的净差分别为 −9、−8 题。其余 25 道题的两项标识符没有共现过，净差分别为 −1、0 题。在全部 IFEval 题目上，固定设置下将所有因长度上限停止的回答记零，串行和混合分别通过 235、250 题，分差 −2.77 个百分点。

IFBench 的 58 种标识符与参考集合无交集。其 44 道双约束题在两版生成的五个权重状态上均无严格整题通过。首评中两组 GRPO 分别有 12 和 14 题满足其中一项，按宽松标准分别有 2 和 2 题整题通过。标识符相等不要求参数和实现相同，标识符不同的约束也可能相近。[两种训练目标的全部子组和配对区间](docs/empirical_study/ouro-pilot/rules.md)

## 调度与训练量的配对比较

第二阶段沿用共同热身、训练池和评测，正式训练使用 211、307、401 三个种子。每个种子内，正式适配器的初值、领域内题序和逐题在线采样的随机源配对。热身后正式使用 576、1,152 和 2,304 题，分别更新 48、96 和 192 步。三档分别比较数学 → 代码 → 指令的分块训练（MCI）、每步单领域的循环轮换（RR）和每步三个领域各 4 题的混合训练（MIX）。完整预算覆盖全部六种分块顺序。分块的共享首段从相同的适配器和 AdamW 状态分叉。RR 和 MIX 的低预算取长轨迹的相应快照。

在每个预算上计算 $S_{\mathrm{MCI}}-S_{\mathrm{MIX}}=(S_{\mathrm{MCI}}-S_{\mathrm{RR}})+(S_{\mathrm{RR}}-S_{\mathrm{MIX}})$。MCI 与 RR 使用相同的单领域批次，批次之间的次序不同。RR 与 MIX 每连续三个对齐步骤使用相同的题，单步的领域构成不同。完整预算另报各分块次序与六序等权平均。外部评测按任务单列。逐题预测的变化保留同种子及跨种子配对。[调度与预算](docs/empirical_study/order-scale/protocol.md) · [逐题重现](docs/empirical_study/order-scale/reproducibility.md) · [外部任务](docs/empirical_study/order-scale/transfer.md)

<details>
<summary>历史稿件 · LoopLoRA 方法、seed 11 实验与原数据量曲线（第 4.9 节）</summary>

## LoopLoRA 用多深度 Fisher 约束循环语言模型的持续更新

## 摘要

LoopLoRA 在冻结循环语言模型的 Q/V 投影上为每个任务增加一组 LoRA 因子。每轮复用同一组投影权重。任务交叉熵只在原生最后一轮计算。每个任务训练结束后，从多个循环深度的预测分布抽样，估计共享投影的输入侧 Fisher 摘要。后续任务的损失包含相对各历史检查点的累计权重位移正则。推理时将各任务增量合并到共享投影。

实验使用 Ouro-1.4B 和 Inkling 2 Mini Base，在 TRACE 官方顺序 1 与 CRG Algorithmic 发布顺序上分别训练和评测。种子为 11。主实验包括秩 8 和秩 32 的 LoopLoRA 以及六个顺序训练基线。另设普通 LoRA 的离线混合训练对照。Ouro 另有三组秩 8 消融。

## 实验结果汇总

### 表 1 两个底座上的最终表现

TRACE 报告 8 项任务的平均分 OP，CRG 报告 10 项任务的平均 pass@1，均以百分制表示。每个数都来自固定训练预算最后一步的全量评测。离线混合训练从一开始就可以使用全部任务的训练样本。 [混合训练矩阵](docs/README.md#离线混合训练) · [逐阶段矩阵与实验日志](docs/README.md#主结果与阶段矩阵) · [五项指标与训练资源](experiments/trace-native-ce-seed11/report/comparison.md)

<!-- results overview -->

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 42.09 | 26.775 | 22.89 | 30.625 |
| O-LoRA | 52.23 | 24.300 | 60.42 | 35.850 |
| SD-LoRA | 20.82 | 23.550 | 20.67 | 27.250 |
| InfLoRA | 56.03 | 43.600 | 64.24 | 47.925 |
| HiDe-Prompt | 49.99 | 25.950 | 52.63 | 33.800 |
| CODA-Prompt | 29.73 | 10.175 | 29.19 | 9.075 |
| Ours，秩 8 | 56.73 | 48.300 | 65.58 | 47.850 |
| Ours，秩 32 | 57.91 | 50.000 | 66.50 | 48.575 |
| LoRA + mixed training（离线） | 57.12 | 46.725 | 64.07 | 47.000 |

### 表 2 Ouro 秩 8 的 Fisher 标定读出

四组配置使用相同的逐任务秩 8 LoRA、训练样本和末轮监督。含 Fisher 的配置每个标定批次使用六次探针观测。BWT 为旧任务最终分数减即时分数的平均值，单位为百分点。 [消融设置与逐阶段结果](#45-ouro-上秩-8-的机制消融)

<!-- results ouro-ablations -->

| 秩 8 的标定读出 | TRACE 最终 OP | TRACE BWT | CRG 最终 pass@1 | CRG BWT |
| --- | ---: | ---: | ---: | ---: |
| Ours，Fisher(2,3,4) | 56.73 | +0.29 | 48.300 | +0.056 |
| 无 Fisher | 28.47 | -34.22 | 29.175 | -19.306 |
| Fisher(4) | 56.85 | -1.16 | 44.725 | -1.278 |
| Fisher(2,4) | 58.28 | +0.20 | 48.950 | +0.111 |

## 1. 任务定义

令 $D$ 为底座的原生循环轮数，$K$ 为任务数。模型依次学习 $K$ 项任务。第 $k$ 个阶段使用当前任务的训练数据、前 $k-1$ 项任务的低秩增量和 Fisher 摘要。循环核在 $D$ 轮计算中复用相同的参数。 [Ouro](https://arxiv.org/abs/2510.25741)

每个阶段训练结束后，在全部任务的固定测试集上用第 $D$ 轮读出进行贪心解码。LoopLoRA 评测时使用全部已训练分支的增量之和，输入中不提供任务编号。

即使所有任务的数据在训练前都已可用，仍然可以选择把各项样本放在同一批中，或先集中学习一项、保留其更新后再转向下一项。这两种选择在相同样本预算下分别能学到什么？我们在第 4.9 节用 Ouro 和 Inkling 上的静态 InfLoRA 与混合 LoRA，分别考察每项任务训练量与已训练任务数增加时的表现。

## 2. 方法与基准来源

LoRA 冻结底座并以低秩因子学习矩阵增量。O-LoRA 正则化新旧任务输入因子间的重叠。InfLoRA 用 DualGPM 保存历史输入空间，并从其正交补选择当前任务的输入方向。SD-LoRA 冻结历史低秩方向并继续学习共享幅度。 [LoRA](https://arxiv.org/abs/2106.09685) · [O-LoRA](https://arxiv.org/abs/2310.14152) · [InfLoRA](https://arxiv.org/abs/2404.00228) · [SD-LoRA](https://proceedings.iclr.cc/paper_files/paper/2025/file/92f43b1d33fae4aa1958f75317f0cec1-Paper-Conference.pdf)

EWC 用 Fisher 信息度量对历史任务敏感的参数变化。LoopLoRA 使用多个读出的输入侧 Fisher 摘要。HiDe-Prompt 和 CODA-Prompt 则通过可扩展的输入提示适配任务。实验使用 TRACE 的生成式持续学习任务流与 CRG Algorithmic 的逐题可验证算法任务。 [EWC](https://doi.org/10.1073/pnas.1611835114) · [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [TRACE](https://arxiv.org/abs/2310.06762) · [CRG Algorithmic](https://arxiv.org/html/2608.18574v3#A1)

## 3. 方法

### 3.1 逐任务共享 LoRA

在阶段 $k$，循环核每轮对投影 $\ell$ 使用同一个有效权重

$$
W_{k,\ell}=W_{0,\ell}+\sum_{j=1}^{k} B_{j,\ell}A_{j,\ell}.
$$

$W_{0,\ell}$ 是冻结投影。每项任务使用一组秩 $r$ 的普通因子，取 $\alpha=r$。$A_{k,\ell}$ 用 Kaiming-uniform 初始化，$B_{k,\ell}$ 置零。每个阶段只更新当前分支，旧分支冻结。各轮对相同因子求导，输入状态和影响输出的路径随循环深度变化。

### 3.2 共享权重的多读出 Fisher

任务 $i$ 训练完毕后，在标定样本的有效答案位置使用真实 token 前缀。对每个标定读出 $d$，从该读出的预测分布抽样 $\tilde y$。记模型分数关于投影的共享权重梯度为 $G_{i,\ell}^{(d)}=\nabla_{W_{i,\ell}}\log p_i^{(d)}(\tilde y\mid x)$。若临时以 $W_{i,\ell,t}$ 记第 $t$ 轮的权重副本，则

$$
G_{i,\ell}^{(d)}
=\left.\sum_{t=1}^{d}\nabla_{W_{i,\ell,t}}\log p_i^{(d)}(\tilde y\mid x)
  \right|_{W_{i,\ell,t}=W_{i,\ell}}.
$$

同一读出内，各轮的梯度先相加，所以单个末轮读出的二阶矩已包含跨轮项。多个读出之间则分别计算二阶矩，再等权混合。对固定的任务和投影，省略下标 $i,\ell$，用 $\mathcal D$ 表示标定读出的集合。输入侧 Fisher 的目标矩阵为

$$
F_{\mathrm{in}}=\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D}
\mathbb E_{x}\,\mathbb E_{\tilde y\sim p^{(d)}(\cdot\mid x)}
\left[(G^{(d)})^\top G^{(d)}\right].
$$

这里 $x$ 取自标定集的有效答案位置。每个批次在各读出上使用相同的位置与相等的观测次数。一次观测 $o$ 选定读出 $d_o$，在该批次的 $N_o$ 个位置独立抽样。设投影有 $m$ 个输出维和 $n$ 个输入维。在所有循环轮次的同一投影上加入探针 $H_o M_o$，其中 $H_o\in\{-1,+1\}^{m\times p}$ 的元素独立等概率取值，$M_o\in\mathbb R^{p\times n}$ 初始化为零。对抽样 token 的对数概率之和关于 $M_o$ 求导，得到

$$
R_o=H_o^\top\sum_{z=1}^{N_o}G^{(d_o)}(z),\qquad
C_{i,\ell}C_{i,\ell}^\top\ \approx\
\frac{\sum_o R_o^\top R_o}{p\sum_o N_o}.
$$

式中 $G^{(d_o)}(z)$ 是位置 $z$ 的共享权重梯度。实现按批次拼接 $R_o$ 的行，累积到至少 $2q$ 行时压缩为前 $q$ 个主方向，保留对应的奇异值尺度。最后一次压缩与归一化得到至多 $q$ 列的摘要 $C_{i,\ell}$。 [推导](docs/studies/shared-fisher-lora/method.md) · [探针与标定](looplora/shared_fisher.py) · [行压缩](looplora/fisher.py)

### 3.3 历史正则与合并

到阶段 $k$ 时，历史模型 $i$ 的权重位移由 $i$ 之后的增量组成。使用以下训练目标

$$
\mathcal L_k
=\mathrm{CE}_{D}
+\frac{\lambda}{k-1}
 \sum_{i<k}\sum_\ell
 \left\|\left(\sum_{i<j\le k} B_{j,\ell}A_{j,\ell}\right)C_{i,\ell}\right\|_F^2.
$$

首阶段仅优化 $\mathrm{CE}_{D}$，上式用于 $k>1$。例如学习第三项任务时，相对第一项任务的位移包含第二、三项增量，相对第二项任务的位移只包含第三项增量。第二项增量已冻结，仍参与前一个惩罚项的计算。

每个投影和历史任务分别存储 $r(m_\ell+n_\ell)$ 个 LoRA 系数与至多 $qn_\ell$ 个摘要系数，其中 $m_\ell,n_\ell$ 是输出与输入维度。正则可直接由低秩因子计算，无需显式构建稠密位移。推理时将已学分支的乘积之和合并到原始 Q/V 投影。vLLM 按底座的原生轮数运行，循环核的各轮复用合并后的权重。

## 4. TRACE 与 CRG 主实验

### 4.1 实验设置

每个基准固定样本划分和种子 11。持续学习实验使用固定的任务顺序。设底座的原生轮数为 $D$。所有方法均在原生最后一轮计算任务监督交叉熵，并在同一底座上对齐训练样本、主监督训练步数、目标 token 数、测试样本及逐任务生成上限。方法各自的标定与回放计算另计。有效训练批量为 16，文本上限为 2,048 个 token。评测始终在该底座的第 $D$ 轮做贪心生成，逐阶段覆盖该任务流的全部固定测试样本。

| Benchmark | 任务流 | 每阶段监督训练 | 损失读出 | 每阶段测试 |
| --- | --- | --- | --- | --- |
| TRACE | 官方顺序 1，8 项任务 | 至多 1,000 条，5 个 epoch | $\mathrm{CE}_D$ | 全部 7,794 条 |
| CRG Algorithmic | 发布顺序，10 项任务 | 1,600 条，3 个 epoch | $\mathrm{CE}_D$ | 每任务 400 条，共 4,000 条 |

低秩方法只在冻结底座的循环核 Q/V 投影上加适配器。Ours 并列名义秩 8 与 32，后者每任务使用前者四倍的 LoRA 参数。两档均使用学习率 $3\times10^{-4}$、历史强度 $\lambda=0.1$、摘要秩上限 $q=24$ 和探针宽度 $p=8$。Fisher 每任务标定至多 128 条样本，每批做六次探针观测。中间读出用于 Fisher 标定，任务监督统一在最终读出。TRACE 的标定样本从训练源单独留出，CRG 的标定样本来自当前任务训练集。CRG 沿用原研究的算法任务顺序，使用固定的 Reasoning Gym 生成实例做监督微调与贪心评测。 [TRACE 数据](docs/studies/spectral-looplora/protocol.md) · [CRG 划分与校验器](experiments/crg-algorithmic-seed11/README.md)

| 底座 | 原生轮数 $D$ | 循环核 Q/V 投影数 | Ours 的等权 Fisher 读出 | 评测后端 |
| --- | ---: | ---: | --- | --- |
| Ouro-1.4B | 4 | 48 | 第 2、3、4 轮 | vLLM 0.18.0 |
| Inkling 2 Mini Base | 3 | 24 | 第 2、3 轮 | vLLM 0.35.0 |

### 4.2 对比基线

顺序 LoRA 在每个 Q/V 投影上维护一组秩 8 的因子，第一次以 Kaiming-uniform 初始化输入因子，输出因子置零。取 $\alpha=r$，每轮使用同一个 $BA$ 增量。各阶段从上一阶段的适配器权重开始，在当前任务上继续更新同一组因子。 [LoRA](https://arxiv.org/abs/2106.09685) · [顺序训练设置](docs/studies/spectral-looplora/baselines.md#顺序-lora)

**LoRA + mixed training** 使用与顺序 LoRA 相同的秩 8 因子、初始化和学习率。在各基准内将全部任务的训练样本分层混合，每轮无放回采样。TRACE 每轮 7,047 条，5 轮共 35,235 次样本使用、2,220 个优化步。每轮 444 个有效批中，290 批覆盖七项任务，154 批覆盖全部八项任务。CRG 每轮 16,000 条，3 轮共 48,000 次样本使用、3,000 个优化步，每批均覆盖十项任务。两套底座共享样本分组。先混合任务构造有效批，再按长度拆成微批累积梯度。单个微批可只含一项任务。每步按有效批内全部答案 token 数归一化交叉熵。联合训练始终保留 AdamW 状态，顺序 LoRA 在切换任务时重建优化器。 [分批与预算](experiments/mixed-lora-seed11/README.md)

O-LoRA 保存每个任务的输入、输出因子，训练当前任务时冻结已归档分支。每个投影在所有轮次使用各分支之和 $\sum_{i\le k}(32/8)B_{i,\ell}A_{i,\ell}$。采用发布实现的输入 dropout 0.1，并对新旧输入因子的交叉积加入逐元素 L1 损失，系数为 0.5。历史损失按旧任务与投影求和。发布版使用 L1，论文 Eq. 8 写为平方形式。 [O-LoRA 论文](https://arxiv.org/abs/2310.14152) · [发布版损失](https://github.com/cmnfriend/O-LoRA/blob/07117e1fc4a5f5ad9308a815a42cee8f46502dc8/src/uie_trainer_lora.py#L90-L109)

SD-LoRA 采用论文式（4）的自回归移植。对每个任务 $i$ 和投影 $\ell$ 学习单位 Frobenius 范数的方向 $\widehat Z_{i,\ell}=B_{i,\ell}A_{i,\ell}/\|B_{i,\ell}A_{i,\ell}\|_F$。配置为每任务每投影秩 8。在阶段 $k$，每个投影的增量为 $\sum_{i=1}^{k}\alpha_i \widehat Z_{i,\ell}$，在所有轮次复用。每任务用一个跨全部 Q/V 投影共享的实数幅度 $\alpha_i$。当前方向以非零因子初始化，新增幅度初始化为零，阶段起点保持既有函数。训练更新当前方向和全部已见任务的幅度，历史方向固定。方向和幅度的学习率分别为 $10^{-3}$ 和 $8\times10^{-3}$。监督目标使用共同的冻结词表头。静态增量在推理前合并至底座投影。作者发布的视觉版采用不同的方向归一化、初始化与训练设置。 [SD-LoRA 原文](https://arxiv.org/html/2501.13198v3#S3.SS2) · [移植与核验](docs/studies/spectral-looplora/sd-lora-audit.md)

InfLoRA 在阶段开始时采集当前任务标定样本在各原生轮次的非 padding 投影输入。对输入 Gram 矩阵 $C$ 计算 $PCP$，其中 $P$ 投影到 DualGPM 未保护的空间。取主特征方向构成冻结的输入因子，只优化零初始化的输出因子。阶段结束后合并增量，再以当前阶段模型重估标定激活及历史空间。采用论文的激活迹能量定义，阈值为 $0.95+0.05(i-1)/K$。 [InfLoRA 论文](https://arxiv.org/html/2404.00228v3#S3.SS2.SSS2) · [移植细节](docs/studies/spectral-looplora/baselines.md)

四个顺序训练的低秩基线和离线混合 LoRA 的名义秩均为 8。顺序 LoRA、混合 LoRA 和 O-LoRA 使用 $3\times10^{-4}$ 的学习率，InfLoRA 使用 $5\times10^{-4}$。InfLoRA 只训练 $B$，在 Ouro 上每阶段训练参数数目是秩 8 Ours 的一半。 [各方法参数量](experiments/trace-native-ce-seed11/report/comparison.md#peak-trainable-parameters) · [末轮监督实验配置](experiments/trace-native-ce-seed11/README.md)

两个提示基线各使用 32 个连续输入位置，保留原始文本和解码预算。路由查询取冻结底座原生最终读出在最后一个有效指令位置的状态。评测路由只依赖待解指令。两个移植版本均采用自回归输入和词表预测。 [提示方法移植说明](experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro)

CODA-Prompt 对各已引入分量计算 $w_i=\cos(q\odot A_i,K_i)$ 并组合 $\sum_iw_iP_i$。TRACE 和 CRG 每项任务分别新增 12 和 10 个分量。新分量相对历史空间正交初始化，正交惩罚系数为 0.1。历史分量冻结，仍参与组合。每个阶段以 $2\times10^{-3}$ 的学习率起步，逐步按余弦退火。 [CODA-Prompt](https://arxiv.org/abs/2211.13218) · [监督训练](looplora/prompt_train.py)

HiDe-Prompt 首阶段直接训练新提示。后续阶段用上一个提示初始化新提示，按固定权重 0.9 和 0.1 组合可训练的新提示和冻结的历史提示均值。主监督训练采用因果交叉熵和源位置对比正则。提示学习率在 TRACE 和 CRG 上分别为 $2\times10^{-3}$ 和 $10^{-2}$，秩 8 词表残差的学习率为 $3\times10^{-4}$。

从第二个阶段起，HiDe-Prompt 在主监督训练结束后从冻结查询的高斯分布回放特征，拟合任务路由器（TII）。每个阶段还按目标 token 回放带提示的隐状态，校准共享词表残差（TAP）。两项学习率分别为 $10^{-2}$ 和 $10^{-3}$。每个底座在 TRACE 上额外执行 448 步 TII 和 576 步 TAP，在 CRG 上额外执行 576 步 TII 和 880 步 TAP。 [HiDe-Prompt](https://arxiv.org/abs/2310.07234) · [校准步数与实现](experiments/trace-native-ce-seed11/README.md#hide-prompt-校准更新)

### 4.3 指标与矩阵

在持续学习实验中，每学完一项任务，用该阶段的检查点评测全部任务，包括序列中尚未训练的任务。矩阵的第 $k$ 行对应训练完第 $k$ 项任务的检查点，第 $i$ 列对应第 $i$ 项任务的固定测试集。阶段 0 是同一底座、同一任务流各方法共享的冻结参照。

离线混合训练在相同累计优化步数保存检查点，逐次评测全部测试任务。各任务从训练开始即可访问，因此联合训练只报告各检查点的逐任务分数和宏平均，不计算即时表现、净习得、BWT 和 FWT。

TRACE 每项任务沿用其相应指标并缩放至 0–100，等权平均得到总体分数 OP。主结果在 C-STANCE、FOMC、NumGLUE-cm 和 NumGLUE-ds 上采用 TRACE 发布的严格字符串匹配。对这四项任务另报告去首尾空白后的敏感性分析。CRG 用固定的格式与答案校验器判定单个生成，在任务内求 pass@1，再对任务取宏平均。 [TRACE 空白敏感性分析](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

令 $P_{k,i}$ 为阶段 $k$ 在底座原生最终读出下对任务 $i$ 的分数，$K$ 为任务流长度。最终分数 $A$、即时分数 $I$、净习得 $G$ 及前后向迁移定义为

$$
\begin{aligned}
A &= \frac{1}{K}\sum_{i=1}^K P_{K,i},\qquad
I = \frac{1}{K}\sum_{i=1}^K P_{i,i},\\
G &= \frac{1}{K}\sum_{i=1}^K (P_{i,i}-P_{i-1,i}),\\
\operatorname{BWT} &= \frac{1}{K-1}\sum_{i=1}^{K-1}(P_{K,i}-P_{i,i}),\\
\operatorname{FWT} &= \frac{1}{K-1}\sum_{i=2}^{K}(P_{i-1,i}-P_{0,i}).
\end{aligned}
$$

净习得、BWT 与 FWT 均以百分点计。分析最终分差时，$A=I+(K-1)\operatorname{BWT}/K$ 将即时分数与后续变化的贡献对应到同一量纲。结果中的差值由未四舍五入的分数计算。 [任务评分](looplora/scoring.py) · [CRG 校验器](looplora/crg_scoring.py) · [阶段指标](looplora/metrics.py)

为定位旧任务表现发生变化的阶段，我们将 BWT 写为各阶段贡献 $C_k=\sum_{i<k}(P_{k,i}-P_{k-1,i})/(K-1)$ 之和。图中分别累计各旧任务在相邻阶段的正、负分数变化。 [两底座的逐阶段分解图](experiments/trace-native-ce-seed11/report/stage-transfer.md)

### 4.4 Ouro-1.4B 主结果

两套基准都只在第 4 轮计算任务交叉熵。TRACE 的两档 Ours 和六条顺序训练基线均从冻结 Ouro 重新训练，在 64 个训练阶段检查点上合计评测 498,816 条输入。CRG 的八条持续学习轨迹沿用原有的末轮监督，合计评测 320,000 条输入。 [CRG 主结果和资源统计](experiments/trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [TRACE 末轮监督的复现设置](experiments/trace-native-ce-seed11/README.md)

#### TRACE 官方顺序 1

可从[结果索引](docs/README.md#主结果与阶段矩阵)逐项查阅每个训练阶段在全部任务上的得分。

<!-- results ouro-trace -->

| 方法 | 最终 OP | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 42.09 | 57.80 | +34.27 | -17.95 | +15.61 |
| O-LoRA | 52.23 | 56.74 | +33.91 | -5.15 | +14.81 |
| SD-LoRA | 20.82 | 57.71 | +35.66 | -42.16 | +13.92 |
| InfLoRA | 56.03 | 56.06 | +40.28 | -0.03 | +6.76 |
| HiDe-Prompt | 49.99 | 50.72 | +29.57 | -0.83 | +12.89 |
| CODA-Prompt | 29.73 | 48.64 | +34.27 | -21.62 | +5.15 |
| Ours，秩 8 | 56.73 | 56.48 | +34.46 | +0.29 | +13.88 |
| Ours，秩 32 | 57.91 | 58.30 | +36.20 | -0.45 | +13.98 |
| LoRA + mixed training（离线） | 57.12 | — | — | — | — |

在这一顺序与种子上，秩 8 Ours 的最终 OP 比 InfLoRA 高 0.70 个百分点。即时分差和后续阶段的任务保持分别贡献 0.42 和 0.28 个百分点。 [Ours 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank8.md) · [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/inflora.md)

秩 32 Ours 比秩 8 的最终 OP 高 1.18 个百分点，即时分数高 1.82 个百分点，BWT 低 0.73 个百分点。 [秩 32 Ours 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/ours-rank32.md)

顺序 LoRA 在四项整串匹配任务上去除预测与参考的首尾空白后，最终 OP 为 46.24，BWT 为 -13.21 个百分点。 [LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/lora.md)

严格计分下，O-LoRA 的即时分数比顺序 LoRA 低 1.05 个百分点，BWT 提高 12.80 个百分点。两种计分下，O-LoRA 的最终 OP 均为 52.23，BWT 均为 -5.15 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/o-lora.md)

SD-LoRA 学完 20Minuten 后，前七项任务的均分由 52.78 降至 18.14。去除首尾空白后，八项任务的最终 OP 为 30.31，BWT 为 -31.31 个百分点。同一阶段中，七个历史方向逐位一致，合计历史增量的 Frobenius 范数由 11.47 降至 4.37。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/sd-lora.md) · [训练检查点核验](docs/studies/spectral-looplora/sd-lora-audit.md#原生第四轮监督重跑)

HiDe-Prompt 在最后阶段为 7,794 条测试样本中的 7,764 条选中了对应任务的提示，样本准确率为 99.62%。与 HiDe-Prompt 相比，秩 8 Ours 的最终 OP 高 6.74 个百分点，其中即时分数相差 5.76 个百分点，后续变化贡献 0.98 个百分点。 [HiDe-Prompt 完整矩阵与任务路由](experiments/trace-native-ce-seed11/report/ouro-trace/hide-prompt.md)

CODA-Prompt 学完第三项任务 MeetingBank 后，C-STANCE 上输出单个合法选项的比例从 99.65% 降至 0.10%，FOMC 从 100% 降至 0.81%。这里先去掉首尾空白，再检查输出是否恰为 A、B 或 C。末阶段这两项任务的严格得分均为零，去掉首尾空白后的得分分别为 0 和 10.28。八项任务的最终 OP 从 29.73 变为 31.17，BWT 从 -21.62 变为 -19.97 个百分点。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/coda-prompt.md) · [输出格式复算](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

#### CRG Algorithmic

<!-- results ouro-crg -->

| 方法 | 最终 pass@1 | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 26.775 | 45.500 | +39.400 | -20.806 | +6.778 |
| O-LoRA | 24.300 | 46.225 | +40.125 | -24.361 | +6.778 |
| SD-LoRA | 23.550 | 39.525 | +33.250 | -17.750 | +6.972 |
| InfLoRA | 43.600 | 43.925 | +35.975 | -0.361 | +8.833 |
| HiDe-Prompt | 25.950 | 26.850 | +26.850 | -1.000 | +0.000 |
| CODA-Prompt | 10.175 | 27.200 | +20.425 | -18.917 | +7.528 |
| Ours，秩 8 | 48.300 | 48.250 | +39.425 | +0.056 | +9.806 |
| Ours，秩 32 | 50.000 | 50.250 | +41.825 | -0.278 | +9.361 |
| LoRA + mixed training（离线） | 46.725 | — | — | — | — |

CRG 上，秩 8 和秩 32 LoopLoRA 与 InfLoRA 的最终 pass@1 分差分别为 +4.700 和 +6.400 个百分点，即时分差分别为 +4.325 和 +6.325 个百分点。秩 8 LoopLoRA 在 `ab` 和 `binary_alternation` 上相对 InfLoRA 的分差分别为 +35.50 和 +15.25 个百分点。 [CRG 八张完整矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md)

前九个任务共 3,600 道题。秩 8 LoopLoRA 即时答对 1,581 道，其中 52 道在最终阶段答错，另有 54 道从错变对。InfLoRA 即时答对 1,550 道，其中 29 道在最终阶段答错，另有 16 道从错变对。 [CRG 逐题比较](experiments/trace-native-ce-seed11/report/crg-pairs.md)

### 4.5 Ouro 上秩 8 的机制消融

四组配置均在第 4 轮计算任务交叉熵，每项任务单独增加一个秩 8 分支。启用正则时，当前任务的 Fisher 在该任务训练结束后标定，从下一项任务起参与历史约束。表中列出每个标定批次的探针观测次数。

| 配置 | $\lambda$ | 第 2 轮 | 第 3 轮 | 第 4 轮 | 每批累计循环次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fisher(2,3,4) | 0.1 | 2 | 2 | 2 | 18 |
| 无 Fisher | 0 | 0 | 0 | 0 | 0 |
| Fisher(4) | 0.1 | 0 | 0 | 6 | 24 |
| Fisher(2,4) | 0.1 | 3 | 0 | 3 | 18 |

[表 2](#表-2-ouro-秩-8-的-fisher-标定读出)列出四组配置的最终分数与 BWT。

在 TRACE 上，Fisher(2,3,4) 减去 Fisher(4) 的即时分差为 −1.383 个百分点，后续变化项为 +1.264 个百分点，最终 OP 分差为 −0.118 个百分点。NumGLUE-cm 共 81 题，Fisher(4) 的即时和最终答对数分别为 45 和 39，Fisher(2,3,4) 均为 37。 [末轮 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/final-fisher.md)

在 TRACE 上，Fisher(2,4) 减去 Fisher(2,3,4) 的最终 OP 分差为 +1.545 个百分点。NumGLUE-cm 上，两个配置的最终答对数分别为 50 / 81 和 37 / 81。按八项任务等权计算，NumGLUE-cm 对应的分差为 +2.006 个百分点，另七项合计 −0.461 个百分点。 [两读出 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/fisher24.md)

在 TRACE 上，三读出 LoopLoRA 与无 Fisher 的首阶段 LoRA 参数和 7,794 条测试生成完全一致。加入 Fisher 后，平均即时分数低 1.94 个百分点，旧任务后续变化的贡献高 30.20 个百分点，最终 OP 高 28.26 个百分点。 [无 Fisher 阶段矩阵](experiments/trace-native-ce-seed11/report/ouro-trace/without-fisher.md)

学完 20Minuten 后，无 Fisher 在四项整串匹配任务上以换行结尾的预测从 0 条增至 2,297 条，共 2,902 条。去掉预测与参考的首尾空白后，无 Fisher 的最终 OP 从 28.47 变为 49.35，BWT 从 −34.22 变为 −10.37 个百分点。三读出版本的两项分数均未变化，去除首尾空白后的最终分差为 7.38 个百分点。 [计分敏感性](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

秩 8 下，三读出 Ours 相对无 Fisher 在 CRG 上的最终分差为 19.13 个百分点。按第 4.3 节的分解，后续阶段的分数变化贡献 17.43 个百分点。以 CRG 的 binary_matrix 为例，无 Fisher 从学完该任务时的 96.75% 降至最后阶段的 16.75%，Ours 从 94.00% 变为 91.25%。

在 CRG 上，Fisher(2,4) 的最终分数比 Fisher(4) 高 4.225 个百分点，比 Fisher(2,3,4) 高 0.650 个百分点。 [CRG 消融指标与耗时](experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md#crg-algorithmic) · [CRG 对照矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

### 4.6 Inkling 2 Mini Base 跨底座比较

Inkling 2 Mini Base 在第 6 至 17 层之间执行原生三轮循环，层号从 0 开始。前六层和末六层各执行一次。两档 Ours、四个顺序低秩基线和离线混合 LoRA 均适配循环核的 24 个 Q/V 投影，两个提示基线使用 32 个连续输入位置。Ours 等权标定第 2、3 轮，每批各三组探针观测，摘要秩、探针宽度和历史强度沿用 Ouro 配方。每个读出经过底座的末六层和词表头。 [模型配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/blob/b733a3f3232b24bf3f8015d80ca16705d972d40a/config.json)

16 条持续学习轨迹和两条离线混合训练轨迹采用同一冻结 Inkling 快照作为起点，使用第 4.1 节的样本划分、种子 11、有效训练批量 16 和逐任务生成上限。监督 token 由各底座的原生 tokenizer 编码，并在同一底座的各方法之间对齐。Inkling 训练采用官方专家权重的 BF16 反量化值，评测加载发布时的 NVFP4 与 MXFP8 打包权重。所有方法在 vLLM 中按输入长度稳定排序，每批至多提交 64 条请求。 [末轮监督配方](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg) · [冻结权重和训练一致性检查](experiments/trace-native-ce-seed11/inkling-storage.md)

两个基准的 144 个持续学习阶段使用相同的末轮监督规则。TRACE 上八种持续学习配置各完成 2,220 次主监督更新，监督 2,049,440 个目标 token。CRG 上各完成 3,000 次主监督更新，监督 859,530 个目标 token。两种秩的 LoopLoRA 均使用 TRACE 独立标定集上的 53,038 个目标位置和 CRG 训练集上的 23,192 个目标位置来估计 Fisher。八种持续学习配置在 TRACE 和 CRG 上分别生成并核验了 498,816 和 320,000 条阶段预测。 [统一监督的复现设置](experiments/trace-native-ce-seed11/README.md) · [CRG 真权重预检](experiments/inkling-mini-trace-crg-seed11/report/preflight-receipt.json) · [TRACE 分阶段训练统计](experiments/trace-native-ce-seed11/report/efficiency.md#inkling-trace-的两种秩与训练耗时)

#### Inkling 在 TRACE 官方顺序 1 上的结果

<!-- results inkling-trace -->

| 方法 | 最终 OP | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 22.89 | 65.32 | +39.19 | -48.50 | +17.92 |
| O-LoRA | 60.42 | 64.86 | +43.37 | -5.08 | +12.61 |
| SD-LoRA | 20.67 | 63.61 | +47.62 | -49.08 | +6.34 |
| InfLoRA | 64.24 | 64.00 | +47.22 | +0.28 | +7.23 |
| HiDe-Prompt | 52.63 | 57.57 | +30.15 | -5.65 | +19.39 |
| CODA-Prompt | 29.19 | 62.40 | +45.61 | -37.96 | +7.25 |
| Ours，秩 8 | 65.58 | 65.44 | +48.93 | +0.16 | +6.93 |
| Ours，秩 32 | 66.50 | 66.34 | +49.13 | +0.19 | +7.71 |
| LoRA + mixed training（离线） | 64.07 | — | — | — | — |

顺序 LoRA 在严格匹配下的最终 OP 为 22.89，BWT 为 -48.50 个百分点。学完最后一个任务 20Minuten 后，四个整串匹配任务中有 2,850 / 2,902 条生成以换行结尾，前一阶段为 0 条。去除这四项任务预测与参考的首尾空白后，最终 OP 为 53.90，BWT 为 -13.06 个百分点。 [完整阶段矩阵和逐任务计数](experiments/trace-native-ce-seed11/report/inkling-trace/lora.md)

秩 8 LoopLoRA 的最终 OP 在两种计分下均为 65.58，BWT 均为 +0.16 个百分点。去除首尾空白后，它比顺序 LoRA 的即时分数高 0.12 个百分点，最终分数高 11.68 个百分点。其中 11.56 个百分点来自旧任务在后续训练中的分数变化。 [秩 8 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank8.md) · [计分敏感性分析](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

O-LoRA 与秩 8 LoopLoRA 都为每项任务增加可训练的输入和输出因子，各更新 835,584 个参数。LoopLoRA 的最终分数高 5.16 个百分点，即时分差贡献 0.58，后续训练中的变化贡献 4.58。O-LoRA 在 Py150 和 MeetingBank 上从即时到最终分别下降 12.85 和 11.21 个百分点，LoopLoRA 分别上升 0.27 和 0.03 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/o-lora.md)

SD-LoRA 学完 20Minuten 后，ScienceQA 的得分从 88.45 变为 0，NumGLUE-cm 从 69.14 变为 8.64，NumGLUE-ds 从 66.46 变为 0.31。去掉四项整串匹配任务预测与参考的首尾空白后，最终 OP 从 20.67 变为 26.74，BWT 从 −49.08 变为 −42.14 个百分点。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/sd-lora.md) · [两种计分的复算](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

HiDe-Prompt 在末阶段为 7,794 个样本中的 7,751 个选中对应任务的提示，按样本计算的准确率为 99.45%，按任务等权为 98.38%。43 次任务选择错误中有 37 次来自 NumGLUE-ds。ScienceQA 的 2,000 个样本在末阶段均选中对应提示，该任务的即时分数和最终分数分别为 81.70 和 54.95。 [HiDe-Prompt 完整矩阵与路由统计](experiments/trace-native-ce-seed11/report/inkling-trace/hide-prompt.md)

CODA-Prompt 学完第 4 项任务 Py150 后，C-STANCE 上仅输出单个合法选项的比例从 99.90% 变为 8.35%，FOMC 从 92.54% 变为 0.60%。最后阶段这两个比例分别为 52.90% 和 5.04%。去掉四项整串匹配任务预测与参考的首尾空白后，最终 OP 从 29.19 变为 29.47。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/coda-prompt.md) · [逐阶段的合法选项输出率](experiments/trace-native-ce-seed11/report/trace-whitespace.md)

相比同秩 InfLoRA，秩 8 LoopLoRA 在八个任务中有七个最终分数更高，Py150 低 0.10 个百分点。最终 OP 高 1.34 个百分点，其中即时分数贡献 +1.45 个百分点，旧任务的后续变化贡献 −0.11 个百分点。NumGLUE-cm、C-STANCE 和 NumGLUE-ds 的即时分差分别为 +4.94、+2.95 和 +2.46 个百分点。两种方法的最终 OP 与 BWT 均不受去除首尾空白影响。 [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/inflora.md) · [逐阶段变化](experiments/trace-native-ce-seed11/report/stage-transfer.md#trace)

将 LoopLoRA 的秩从 8 提升到 32，最终 OP 从 65.58 升至 66.50，即时分数提高 0.89 个百分点。最终分数在四项任务上升、四项下降。NumGLUE-cm 有 81 个样本，两个版本分别答对 60 和 65 题。由于 OP 对任务等权，这五题的差距对总体分数贡献了 0.77 个百分点。 [秩 32 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-trace/ours-rank32.md)

学完 C-STANCE、尚未学习 FOMC 时，秩 8 LoopLoRA 和 InfLoRA 各自的 496 条 FOMC 输出均以空格开头，严格得分均为 0。去除首尾空白后分别答对 277 和 311 题。学完 FOMC 后，两者的输出均不再以空格开头，分别答对 340 和 337 题。 [两种计分下的即时分数、净习得和 FWT](experiments/trace-native-ce-seed11/report/trace-whitespace.md#学习前的输出格式影响净习得和前向迁移)

#### Inkling 在 CRG Algorithmic 上的结果

每种方法合计执行 3,000 次主监督更新，监督 859,530 个目标 token。最终 pass@1 每变化 0.025 个百分点，对应 4,000 道题中答对题数相差一道。

<!-- results inkling-crg -->

| 方法 | 最终 pass@1 | 即时 | 净习得 | BWT | FWT |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoRA | 30.625 | 48.275 | +37.900 | -19.611 | +11.528 |
| O-LoRA | 35.850 | 44.150 | +34.925 | -9.222 | +10.250 |
| SD-LoRA | 27.250 | 41.275 | +35.600 | -15.583 | +6.306 |
| InfLoRA | 47.925 | 48.050 | +39.275 | -0.139 | +9.750 |
| HiDe-Prompt | 33.800 | 34.950 | +27.225 | -1.278 | +8.583 |
| CODA-Prompt | 9.075 | 21.375 | +14.875 | -13.667 | +7.222 |
| Ours，秩 8 | 47.850 | 48.175 | +38.175 | -0.361 | +11.111 |
| Ours，秩 32 | 48.575 | 48.325 | +38.500 | +0.278 | +10.917 |
| LoRA + mixed training（离线） | 47.000 | — | — | — | — |

顺序 LoRA 和秩 8 LoopLoRA 的即时分数分别为 48.275 和 48.175。两者最终分数分别为 30.625 和 47.850。在前九项任务中，顺序 LoRA 有 849 道题从对变错，143 道从错变对。在 `binary_matrix` 的 400 道题中，它刚学完时答对 375 道，最后答对 30 道。 [顺序 LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/lora.md)

O-LoRA 和秩 8 LoopLoRA 每阶段各训练 835,584 个参数。LoopLoRA 减去 O-LoRA 的即时分差为 +4.025 个百分点，旧任务后续变化项为 +7.975 个百分点，最终分差为 +12.000 个百分点。 [O-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/o-lora.md)

SD-LoRA 在前九项任务的 3,600 道题中，有 650 道从学完该任务时答对变为最终答错，89 道从错变对。学习 `ab` 前后，前九项任务的方向保持不变，合计历史增量的 Frobenius 范数从 6.78 变为 5.94。 [SD-LoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/sd-lora.md) · [两个底座的历史增量核验](docs/studies/spectral-looplora/sd-lora-audit.md#两个底座的历史增量)

HiDe-Prompt 在末阶段选对任务提示的样本数为 3,950 / 4,000，答对题数为 1,352 / 4,000。最后一项任务 `ab` 共 400 道题，其中 351 道选中对应提示，55 道答对。 [HiDe-Prompt 完整矩阵与路由统计](experiments/trace-native-ce-seed11/report/inkling-crg/hide-prompt.md)

CODA-Prompt 在前九项任务中有 637 道题从对变错，145 道从错变对。`rotate_matrix` 的即时分数和最终分数分别为 53.50 和 12.75，`string_manipulation` 分别为 41.00 和 0.25。 [CODA-Prompt 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/coda-prompt.md) · [逐题计数](experiments/trace-native-ce-seed11/report/crg-pairs.md)

与同秩 InfLoRA 相比，秩 8 Ours 的即时分数高 0.125 个百分点，最终分数低 0.075 个百分点，对应 4,000 道题中少答对 3 道。Ours 在 `ab` 上高 12.25 个百分点，InfLoRA 在 `binary_alternation`、`binary_matrix` 和 `jugs` 上分别高 5.75、3.00 和 3.00 个百分点。 [Ours 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank8.md) · [InfLoRA 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/inflora.md)

秩 8 Ours 与 InfLoRA 在 341 道题上的对错不同，其中 169 道仅 Ours 答对，172 道仅 InfLoRA 答对。前九个任务从学完该任务到最终阶段，Ours 有 50 道题从对变错、37 道从错变对，InfLoRA 分别为 26 道和 21 道。 [逐题计数与复算](experiments/trace-native-ce-seed11/report/crg-pairs.md)

秩 32 Ours 的最终 pass@1 为 48.575%，比秩 8 Ours 高 0.725 个百分点，比秩 8 InfLoRA 高 0.650 个百分点。相对 InfLoRA，最后一项任务 `ab` 多答对 58 道，前九项任务合计少答对 32 道。秩 32 Ours 在前九项任务上有 39 道题从对变错、49 道从错变对，因而 BWT 为 +0.278 个百分点。 [秩 32 完整矩阵](experiments/trace-native-ce-seed11/report/inkling-crg/ours-rank32.md) · [逐任务配对](experiments/trace-native-ce-seed11/report/crg-pairs.json)

### 4.7 同秩的 LoopLoRA 与 InfLoRA

两种方法的单任务更新秩均为 8。按第 4.3 节的恒等式，对每组实验分别用 LoopLoRA 减去 InfLoRA，得到下表。单位为百分点，各列使用未舍入的分数独立计算。

| 底座与基准 | 最终分差 $\Delta A$ | 即时分差 $\Delta I$ | 旧任务后续变化 $(K-1)\Delta\mathrm{BWT}/K$ |
| --- | ---: | ---: | ---: |
| Ouro TRACE | +0.697 | +0.421 | +0.277 |
| Ouro CRG | +4.700 | +4.325 | +0.375 |
| Inkling TRACE | +1.338 | +1.448 | −0.109 |
| Inkling CRG | −0.075 | +0.125 | −0.200 |

按任务分数计算时，各任务权重为 $1/K$。 [逐任务矩阵](docs/README.md#主结果与阶段矩阵) · [各阶段的影响](experiments/trace-native-ce-seed11/report/stage-transfer.md)

InfLoRA 固定输入因子，LoopLoRA 同时学习输入、输出因子。单任务更新秩均为 8。Ouro 上两者每阶段分别训练 786,432 和 1,572,864 个参数，Inkling 上分别训练 393,216 和 835,584 个参数。

若要在最后一项任务后继续学习，需保留适配器及其历史状态。按检查点中这些张量的字节数计算，在 TRACE 上，秩 8 LoopLoRA 和 InfLoRA 分别占用 120.0 和 108.4 MiB（Ouro）、66.0 和 55.1 MiB（Inkling）。在 CRG 上，分别为 150.0 和 233.1 MiB（Ouro）、82.5 和 106.4 MiB（Inkling）。该统计包含历史摘要，排除底座与文件元数据。推理时两种方法都可以将更新合并到冻结投影。

### 4.8 普通 LoRA 的离线混合训练

混合训练和顺序训练的普通 LoRA 全程各使用一组秩 8 因子。Ours 的秩按单任务计算，推理时合并所有已学分支。四种配置在同一底座和基准上使用相同的主监督样本、目标 token 数和优化步数。下表用混合训练的最终分数减去对照方法的最终分数，单位为百分点，各列在舍入前计算。 [最后一步逐任务分差](experiments/mixed-lora-seed11/report/comparison.md)

| 底座与基准 | 混合 − 顺序 LoRA | 混合 − Ours 秩 8 | 混合 − Ours 秩 32 |
| --- | ---: | ---: | ---: |
| Ouro TRACE | +15.03 | +0.38 | -0.80 |
| Ouro CRG | +19.950 | -1.575 | -3.275 |
| Inkling TRACE | +41.18 | -1.51 | -2.43 |
| Inkling CRG | +16.375 | -0.850 | -1.575 |

混合训练的两个 TRACE 运行各评测 8 个检查点，两个 CRG 运行各评测 10 个，共 36 个检查点、328 个逐任务分数、204,704 条生成记录。图中第 0 步为冻结底座，每个点均为全部测试任务的宏平均，包括顺序训练尚未学习的任务。横轴按累计优化步数对齐，各检查点已经接触的训练任务和监督 token 组成可以不同。 [四张完整矩阵](docs/README.md#离线混合训练)

![混合与顺序 LoRA 及两档 LoopLoRA 的全测试集分数随优化步数的变化](experiments/mixed-lora-seed11/report/performance-by-step.svg)

两种训练均按有效批中的答案 token 数归一化交叉熵。在 Ouro TRACE 中，ScienceQA 和 FOMC 各使用 5,000 条次样本。顺序 LoRA 中两项各占 14.19% 的优化步。混合训练中，两项在每步监督 token 中的占比对所有步取平均后分别为 47.58% 和 0.48%。该占比描述交叉熵的归一化权重。 [两套底座上的逐任务监督量](experiments/mixed-lora-seed11/report/supervision.md)

在相同主监督预算下，批内样本长度分布随分组改变。计入提示、答案和填充后，混合训练处理的 token 数在 Ouro TRACE、Ouro CRG、Inkling TRACE、Inkling CRG 上分别为顺序 LoRA 的 1.640、1.950、1.157、1.303 倍。 [有效批和微批统计](experiments/mixed-lora-seed11/report/supervision.md#有效批和微批)

### 4.9 混合训练与串行训练的数据量曲线

[实验报告总入口](docs/motivation/README.md) · [方法与训练预算](docs/motivation/protocol.md) · [结果解读](docs/motivation/notes/README.md)

在所有任务从一开始就可用的条件下，采用现有持续学习方法逐项训练，与普通 LoRA 在批内混合任务相比，模型能学到什么？我们在两个底座和两个基准上比较静态 InfLoRA 和混合 LoRA，并在 Ouro × CRG 上加入串行原始 LoRA，区分改变数据顺序与引入持续学习机制这两种干预。

- [**增加每项任务的训练量。**](docs/motivation/exposure/README.md) 固定完整任务序列，在 1k 至 256k 的九个总样本暴露量下比较开发集终点成绩。每个串行点从底座独立训练，混合点来自同一条训练轨迹。
- [**增加已训练的任务数。**](docs/motivation/task-count/README.md) 仅在 Ouro × CRG 的 4k、16k、64k、128k、256k 五档完整预算下，逐阶段比较前 $k$ 项的等权均分。训练到第 $k$ 项时，对照模型只混合相同的前 $k$ 项，逐项匹配实际样本、重复次数与任务内顺序。以 4k 档为例，第二个点各组暴露 800 条次，每项 400。两个串行组均沿用第一项实验中的同档训练，复用已有的混合模型。

两种串行方法均记录各任务刚学完时的即时分 $P_{i,i}$ 和训练结束时的最终分 $P_{T,i}$。即时均分取各任务即时分的等权平均。混合训练没有逐项结束的边界。串行原始 LoRA 沿用混合组的一组 rank-8 Q/V 因子和学习率 0.0003，AdamW 跨任务连续，无标定、正则化或任务专属适配器。[新增九次训练的计划](docs/studies/inflora-scaling/sequential-lora.csv)

Ouro 和 Inkling 分别使用原生四轮和三轮，种子均为 101。每对模型匹配更新数、有效批大小分布与监督 token 总数。InfLoRA 每任务固定输入方向、训练输出因子并更新 DualGPM。静态 InfLoRA 与混合 LoRA 在优化器状态、学习率、累计容量和批内损失权重上也有差异。这组对照不能单独识别训练顺序、循环或任务数的因果效应。[方案与预算](docs/motivation/protocol.md) · [旧版 LoopLoRA 曲线归档](docs/motivation/archive/looplora/README.md)

<!-- scores -->

下表每组的三项分数依次为**混合 LoRA 终点 / 串行 InfLoRA 即时 / 串行 InfLoRA 最终**。最后一列单列 Ouro × CRG 的**串行原始 LoRA 即时 / 最终**。均为开发集等权均分。点击列名可查看每项任务的即时分和最终分。

| 总暴露 | [Ouro × CRG](docs/motivation/exposure/ouro-crg/immediate.md) | [Ouro × TRACE](docs/motivation/exposure/ouro-trace/immediate.md) | [Inkling × CRG](docs/motivation/exposure/inkling-crg/immediate.md) | [Inkling × TRACE](docs/motivation/exposure/inkling-trace/immediate.md) | [Ouro × CRG 串行原始 LoRA](docs/motivation/exposure/ouro-crg/immediate.md) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 18.44 / 15.31 / 15.27 | 47.02 / 37.38 / 36.99 | 20.39 / 14.41 / 14.22 | 52.81 / 26.37 / 26.39 | 12.70 / 16.09 |
| 2k | 20.98 / 15.12 / 15.16 | 47.23 / 45.57 / 45.72 | 22.89 / 22.03 / 21.91 | 60.52 / 28.28 / 28.19 | 15.43 / 13.28 |
| 4k | 26.99 / 25.82 / 25.86 | 49.31 / 46.17 / 46.70 | 32.27 / 30.78 / 31.48 | 61.07 / 47.37 / 47.63 | 18.20 / 13.48 |
| 8k | 32.27 / 34.18 / 34.14 | 54.31 / 48.50 / 49.52 | 36.17 / 37.27 / 36.60 | 63.29 / 62.44 / 61.55 | 29.84 / 17.97 |
| 16k | 42.54 / 41.25 / 41.29 | 55.06 / 51.52 / 51.44 | 45.08 / 43.95 / 44.45 | 64.31 / 65.14 / 65.72 | 39.69 / 19.34 |
| 32k | 46.52 / 45.00 / 45.31 | 56.48 / 57.43 / 57.01 | 47.27 / 48.48 / 48.20 | 65.10 / 65.18 / 65.36 | 45.35 / 25.43 |
| 64k | 49.06 / 47.19 / 47.27 | 57.20 / 57.39 / 57.60 | 51.09 / 48.83 / 49.22 | 67.06 / 65.85 / 65.71 | 50.74 / 27.46 |
| 128k | 50.98 / 50.47 / 50.23 | 56.75 / 55.23 / 54.91 | 52.03 / 50.27 / 50.59 | 65.67 / 66.31 / 66.42 | 54.14 / 27.30 |
| 256k | 55.20 / 55.00 / 54.88 | 57.30 / 52.94 / 51.05 | 52.89 / 50.16 / 49.88 | 65.42 / 65.86 / 64.68 | 54.77 / 25.94 |

[逐任务曲线](docs/motivation/exposure/README.md) · [逐阶段比较](docs/motivation/task-count/README.md) · [未舍入分数](docs/motivation/tables/means.csv)

<!-- /scores -->

四组共 36 个完整任务终点。InfLoRA 的最终均分在 8 个终点高于混合 LoRA，在 28 个终点低于混合 LoRA。各档混合模型共享训练轨迹，这些计数仅描述本次实验。对串行学习更直接的检验是，在相同数据顺序下加入持续学习机制后，刚学完的表现与全部学完后的表现分别怎样变化。我们只在 Ouro × CRG 上做了这一对照。

[Ouro × CRG 的十任务均分图](docs/motivation/figures/ouro-crg/means.png)显示，只更新一组共享的原始 LoRA 因子时，串行组在九档预算下的最终分均低于同预算混合组。串行组的即时均分随预算增加从 12.70 升至 54.77，最终均分在 64k、128k 和 256k 分别为 27.46、27.30 和 25.94。

沿[同一条串行训练轨迹](docs/motivation/task-count/ouro-crg/4k.md#逐任务矩阵)可以区分即时学习与后续变化。例如在 4k 下，原始 LoRA 在第三项 binary_matrix 结束时答对 33/256，第四项结束时为 0/256，到全程终点为 17/256。仅凭中间阶段的低分，无法判断这项能力在终点保留了多少。

在 128k 下，串行原始 LoRA 的即时均分为 54.14，高于 InfLoRA 的 50.47。学完十项后，前者为 27.30，后者为 50.23，混合 LoRA 为 50.98。将[前九项的 2,304 题](docs/motivation/exposure/ouro-crg/immediate.md#前九项中同一道题的答对情况)在各自轨迹内逐题配对，原始 LoRA 有 711 题由对变错、24 题由错变对，InfLoRA 分别为 22 题和 16 题。原始 LoRA 由对变错的题中有 602 题在终点仍满足 CRG 的输出格式要求。

在 [256k 的十任务训练](docs/motivation/exposure/ouro-crg/immediate.md#总暴露量-256k)中，两种串行方法的即时均分接近，原始 LoRA 为 54.77，InfLoRA 为 55.00。全程结束后，原始 LoRA 为 25.94，InfLoRA 为 54.88，混合 LoRA 为 55.20。固定看前三项的 768 题，从第三阶段到第四阶段再到全程结束，原始 LoRA 的命中数为 306、42、38，InfLoRA 为 464、463、460。这个固定子集能区分旧任务得分的变化与均分中加入新任务的影响。

[Ouro × CRG 的九档结果](docs/motivation/figures/ouro-crg/exposure.png)中，串行 InfLoRA 在 8k 时的均分高 1.88 个百分点，其余八档低 0.31 至 5.82 个百分点。128k 和 256k 时，两组分别相差 19 题和 8 题（共 2,560 题）。在 256k，InfLoRA 模型在 binary_alternation 多答对 15 题，在 string_manipulation 少答对 19 题。接近的均分下仍有逐任务差异。

[Inkling × CRG](docs/motivation/figures/inkling-crg/exposure.png)在 128k 和 256k 的终点分差分别为 −1.45 和 −3.01 个百分点。以 256k 档的 jugs 为例，混合组答对 112/256，InfLoRA 组答对 84/256。对照[即时分与最终分](docs/motivation/exposure/inkling-crg/immediate.md)，刚学完 jugs 时答对 86 题，继续学完三项后净少 2 题。这一任务的终点组间差为 28 题。

[Ouro × TRACE](docs/motivation/exposure/ouro-trace/README.md)在 128k 和 256k 的终点分差分别为 −1.84 和 −6.26 个百分点。256k 时，InfLoRA 组在 MeetingBank 从刚学完时的 50.96 降至终点的 39.50。NumGLUE-cm 在这两个阶段均答对 19/41，混合组终点答对 26/41。[逐项即时与最终分](docs/motivation/exposure/ouro-trace/immediate.md)

[Inkling × TRACE](docs/motivation/exposure/inkling-trace/README.md)在 128k 时，InfLoRA 即时和最终均分为 66.31 和 66.42，混合 LoRA 为 65.67。256k 时，InfLoRA 即时和最终均分为 65.86 和 64.68，混合 LoRA 为 65.42。按未舍入值算，两个预算下的终点分差分别为 +0.76 和 −0.74 个百分点。

TRACE 的原始指标对回答格式敏感。Inkling × TRACE 在 1k 下刚学完 ScienceQA 时，InfLoRA 原指标为 0/256，去掉开头空白后为 232/256。学完其余三项时，256 条回答均以空白开头，原指标仍为 0/256，去掉开头空白后为 231/256。混合 LoRA 终点在两种口径下均答对 232 题。这一档的零分在学习后续任务之前已经出现。两组同时对 ScienceQA 去掉开头空白，并对四项精确匹配任务去掉首尾空白，八项终点均分差由 −26.42 变为 −12.31 个百分点。到 8k 时，两组终点在 ScienceQA 均答对 233 题，复算前后的八项均分差均为 −1.73 个百分点。表与图保留原始计分。[补充核查与逐项计数](docs/motivation/notes/trace.md)

Ouro × CRG 的[五档任务数曲线](docs/motivation/task-count/README.md)显示，组间分差随训练量和任务集合变化。第一阶段，五档串行原始 LoRA 均与单任务 LoRA 的更新、权重和逐题回答一致。第二阶段，串行原始 LoRA 仅在 64k、128k 的已见均分高于混合 LoRA。从第三阶段到第十阶段，五档串行原始 LoRA 的已见均分均低于另外两组。差距随阶段波动，同一档的十个观测共用一条串行轨迹，不能视作十次独立重复。

比较串行 InfLoRA 与混合 LoRA，在 [4k、16k 和 64k](docs/motivation/figures/ouro-crg/prefix-extra.png) 下，InfLoRA 的已见均分分别在 1、7 和 6 个阶段较高，三档的十任务终点均为混合组较高。在 [128k 和 256k](docs/motivation/figures/ouro-crg/prefix.png) 下，128k 档 InfLoRA 组的已见均分在十个阶段都低于混合组。256k 档 InfLoRA 组在第 3、6、7、8 阶段较高，第 5 阶段持平，其余阶段较低。

任务数增加时，我们将新任务的学习和旧任务的保留分开看。以 [Ouro × CRG 的前两项](docs/motivation/notes/task-count.md#前两项的配对)为例，每项有 256 道开发题。在 128k 轨迹上，学完第二项时两组各暴露 25,600 条次。只混合这两项的 LoRA 均分为 37.50，串行 InfLoRA 为 23.05。InfLoRA 组在第二项少答对 69 题，在第一项少答对 5 题。换到 256k 轨迹，两组各暴露 51,200 条次，均分为 41.02、39.84。InfLoRA 组在第二项多答对 1 题，在第一项少答对 7 题。沿两条[串行轨迹](docs/motivation/task-count/README.md)分别追踪，学完第二项后，第一项的命中数分别下降 2 题和 1 题。组间分差不能直接度量遗忘。

## 5. 实验范围与重复计量

主实验每套任务流使用一个顺序和一个训练种子。第 4.9 节在独立设置下使用另一种子，未对主实验做多种子重复。输入侧 Fisher 将权重敏感度压缩为逐投影的低秩近似。Ouro 上三组启用 Fisher 的秩 8 配置对齐标定样本、观测次数和摘要秩，前后向的总循环次数随标定深度而变。无 Fisher 配置跳过标定。项目早期对 TRACE 的结构与超参探索接触过官方测试集。不同底座上的结果各自对应其原生轮数、tokenizer 和评测精度。

在 Ouro 的每个基准内，四组秩 8 配置的首阶段 LoRA 因子逐张量一致。在同一 CPU 环境下按评测代码重建的 48 个 Q/V 投影也具有相同摘要。以下列出首阶段检查点在全部任务上的平均分，以及独立 vLLM 贪心评测中与 Fisher(2,3,4) 的输出文本不同的样本数。 [逐任务计数和权重摘要](experiments/trace-native-ce-seed11/report/first-stage.json) · [核验程序](experiments/trace-native-ce-seed11/first_stage.py)

| 配置 | TRACE 首阶段 OP | 文本不同数 / 7,794 | CRG 首阶段 pass@1 | 文本不同数 / 4,000 |
| --- | ---: | ---: | ---: | ---: |
| Fisher(2,3,4) | 16.728 | 0 | 7.825 | 0 |
| 无 Fisher | 16.728 | 0 | 7.825 | 0 |
| Fisher(4) | 16.680 | 1,156 | 7.750 | 408 |
| Fisher(2,4) | 16.648 | 1,151 | 7.875 | 415 |

离线混合训练的主结果采用主评测流程在固定末步的首次全量生成。另起一个 vLLM 进程直接加载末步检查点，保持权重不变，按原顺序用相同的贪心解码配置连续生成两次。两次复测共用该进程。Inkling 的主评与复测在不同 GPU 上并行启动。表中两列文本不同数的分母为单次评测的样本数。复测沿用同一训练种子和检查点，不参与主表计分。 [逐任务核验记录](experiments/mixed-lora-seed11/report/repeats/)

| 底座与基准 | 主评 | 复测 1 | 复测 2 | 主评与复测 1 文本不同数 | 两次复测文本不同数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 57.12 | 56.89 | 56.89 | 549 / 7,794 | 0 / 7,794 |
| Ouro CRG | 46.725 | 46.750 | 46.750 | 400 / 4,000 | 0 / 4,000 |
| Inkling TRACE | 64.07 | 64.07 | 64.07 | 0 / 7,794 | 0 / 7,794 |
| Inkling CRG | 47.000 | 47.000 | 47.000 | 0 / 4,000 | 0 / 4,000 |

所有复测进程中实测的 Q/V 投影都与从冻结权重及 LoRA 因子独立计算的权重逐位一致。Ouro 的两个基准还分别用另一个新进程生成末步结果，再评测倒数第二个检查点并切回末步。该进程的末步分数为 TRACE 56.78、CRG 46.825，切换前后的末步输出逐条相同。与表中复测 1 相比，TRACE 有 573 条、CRG 有 400 条文本不同。 [复测设置与检查点切换](experiments/mixed-lora-seed11/README.md#最后一步的重复生成)

旧版 TRACE 辅助监督实验、早期硬谱分段、路由探索和多深度对照保存在独立实验归档。 [补充实验与历史记录](docs/archive.md)

</details>

# 超过 Mixed LoRA 两分需要改变哪些分数

[文档索引](../../README.md) · [原实验与复算入口](../../../experiments/depth_reuse/README.md) · [逐任务数据](diagnostics/trajectory-scores.csv) · [损失系数](diagnostics/batch-weights.csv) · [密文任务逐题标记](diagnostics/crg-cipher.csv)

2026-12-30。回看已完成的 Ouro-1.4B、四轮、末轮监督、种子 101、256k 样本暴露的开发集实验。训练检查点和生成均未更改。以下目标在这批结果可见后确定，不能追溯为原实验的预注册判据。

## 1　终点与即时成绩

新目标是 **CRG 和 TRACE 的最终任务宏平均各自超过同预算普通 Mixed LoRA 至少 2.00 个百分点**，同时报告同容量 Mixed。后者需要单独测量。现有普通 Mixed 在另一台机器上训练，本机原生 vLLM 统一解码。下表据此换算差距。正式比较使用配对重跑的 Mixed 终点，按未取整数值判断。TRACE 两套训练计算路径各自成组，主表用去补齐组。

| 组别 | 普通 Mixed $M$ | 目标 $M+2$ | 逐轮复用即时 $A$ | 逐轮复用终点 $P$ | 最高单条 $A$ | 最高单条 $P$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CRG 原生](../../../experiments/depth_reuse/report/crg/README.md) | 55.469 | 57.469 | 55.234 | 46.445 | 55.625 Fisher | 54.922 历史 InfLoRA |
| [TRACE 去补齐](../../../experiments/depth_reuse/report/trace/README.md) | 55.641 | 57.641 | 55.453 | 50.378 | 57.283 LoRA | 53.599 InfLoRA |
| [TRACE 原生复核](../../../experiments/depth_reuse/report/trace-native/README.md) | 57.249 | 59.249 | 55.047 | 49.925 | 55.047 逐轮复用 | 53.573 Fisher |

最高值按整条已完成的顺序训练轨迹分别取最大，含补测，三个组分别有 12、9、3 条。Fisher 指 Multi-depth Fisher 8。CRG 的七条主比较中最高终点为 Fisher 的 54.219。历史 InfLoRA 与本机 InfLoRA 8 分开统计，二者[终点相差 102 题](../../../experiments/depth_reuse/report/crg/reference.md)。

令 $s_{t,k,i}$ 是学完任务 $k$ 后在任务 $t$ 第 $i$ 题上的百分制得分。按任务等权，$A$ 取对角线 $k=t$，$P$ 取最后一行。包含末项。恒有

$$
P-M=(A-M)+(P-A).
$$

若每个任务刚学完的分数原样保持，表中没有一条轨迹达到目标。若总净降 $A-P=1$ 分，CRG 和 TRACE 去补齐组需要的 $A$ 分别约为 58.47 和 58.64。若后续学习带来净增长，所需的 $A$ 相应降低。这里的净降同时包含旧题上的失分和得分。

## 2　已有答卷上能找回多少分

对每条轨迹，只观察第 $t$ 项学完起的阶段，定义两个事后统计量

$$
T=\frac{1}{K}\sum_t\max_{k\geq t}\frac{1}{n_t}\sum_i s_{t,k,i},
\qquad
E=\frac{1}{K}\sum_t\frac{1}{n_t}\sum_i\max_{k\geq t}s_{t,k,i}.
$$

$T$ 允许每项挑一个阶段，$E$ 甚至允许每题挑不同阶段。它们只描述现有答卷，使用了开发集答案，不能部署，也不限定新训练能达到的成绩。

### CRG

十项各 256 题，$M=1,420/2,560$。要达到至少多 2 分的目标，至少要答对 **1,472 题**，即 57.50 分。下表均为题数。最后一列问的是在 Mixed 对、该方法终点错的题中，有多少题在该方法学完相应任务后始终没有答对。

| 轨迹 | 即时 $A$ | 终点 $P$ | 逐项挑阶段 $T$ | 逐题挑阶段 $E$ | 终点独对 | 仅 Mixed 对 | 其中学后从未对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA | 1,422 | 725 | 1,423 | 1,536 | 62 | 757 | 68 |
| 本机 InfLoRA 8 | 1,306 | 1,304 | 1,311 | 1,347 | 83 | 199 | 172 |
| 历史 InfLoRA 8 | 1,413 | 1,406 | 1,424 | 1,446 | 125 | 139 | 120 |
| Multi-depth Fisher 8 | 1,424 | 1,388 | 1,426 | 1,457 | 105 | 137 | 96 |
| 逐轮复用 | 1,414 | 1,189 | 1,415 | 1,480 | 101 | 332 | 100 |

- 在 Fisher 的答卷上，把学完后曾经答对的题全部保住可得 56.91 分，距目标仍差 15 题。以实际终点作起点，需要净增加 84 题。
- 逐轮复用从终点到 $E$ 有 291 道可恢复题。若其他答案不变，达到目标需要找回其中 283 道。按整项选择阶段时，$T$ 只比 $A$ 多 1 题。
- 即使在十二条轨迹中为每个任务挑最高的终点分，结果也只有 56.37。挑最高即时分并假定无净降可得 58.59，较 Mixed 多 80 题。其中 55 题来自 [binary_alternation](../../../experiments/depth_reuse/report/crg/first-switch.md) 的共享方向组，该组刚学完为 239/256，终点为 101/256，Mixed 为 184/256。去掉这条训练轨迹再挑最高即时分，结果为 57.34。所有计算均保留十个任务。

下表区分两种缺口。每项共 256 题。最后一列统计 Mixed 答对、但 Fisher 在该项学完后的所有阶段均未答对的题数。[完整分差](../../../experiments/depth_reuse/report/crg/mixed-gaps.csv)

| 任务 | Mixed | Fisher 即时 → 终点 | 逐轮复用即时 → 终点 | Mixed 对且 Fisher 学后从未对 |
| --- | ---: | ---: | ---: | ---: |
| base_conversion | 15 | 22 → 16 | 10 → 2 | 9 |
| binary_alternation | 184 | 207 → 189 | 204 → 140 | 20 |
| binary_matrix | 255 | 255 → 252 | 253 → 126 | 1 |
| caesar_cipher | 0 | 0 → 0 | 0 → 0 | 0 |
| cryptarithm | 0 | 0 → 0 | 1 → 0 | 0 |
| isomorphic_strings | 229 | 232 → 228 | 217 → 213 | 8 |
| jugs | 90 | 75 → 70 | 93 → 79 | 26 |
| rotate_matrix | 250 | 256 → 256 | 254 → 249 | 0 |
| string_manipulation | 142 | 127 → 127 | 132 → 130 | 26 |
| ab | 255 | 250 → 250 | 250 → 250 | 6 |

逐轮复用在 binary_matrix 上相比 Mixed 少答对 129 题，这 129 题在它自己的轨迹中全部曾经答对过。Fisher 在 jugs、string_manipulation 和 binary_alternation 三项中有 72 题从未答对，占最后一列 96 题的 75%。最后一列只看 Mixed 答对的题，双方都错的题不在其中。

### TRACE

去补齐组普通 LoRA 的 $A=57.28$，$T=58.08$，$P=45.91$。九条轨迹逐任务挑最高终点可得 57.25，逐任务挑最高即时分可得 59.98。两项均使用开发集选取。NumGLUE-cm 只有 41 题，一题改变任务宏平均 $100/(41\times8)=0.305$ 分。

| 任务 | Mixed | LoRA 即时 → 终点 | InfLoRA 8 即时 → 终点 | Fisher 即时 → 终点 | 逐轮复用即时 → 终点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C-STANCE | 51.17 | 43.36 → 37.89 | 47.66 → 49.22 | 48.44 → 46.88 | 47.66 → 44.14 |
| FOMC | 63.28 | 73.05 → 45.70 | 71.48 → 71.88 | 71.09 → 67.19 | 69.53 → 67.58 |
| MeetingBank | 53.29 | 54.03 → 17.81 | 49.76 → 40.42 | 52.65 → 46.01 | 49.57 → 29.05 |
| Py150 | 47.05 | 51.30 → 39.91 | 50.92 → 50.16 | 49.83 → 49.93 | 46.47 → 46.43 |
| ScienceQA | 88.28 | 84.77 → 78.52 | 81.64 → 80.86 | 88.67 → 84.77 | 76.95 → 74.61 |
| NumGLUE-cm | 53.66 | 53.66 → 51.22 | 60.98 → 51.22 | 48.78 → 41.46 | 60.98 → 51.22 |
| NumGLUE-ds | 49.38 | 58.64 → 56.79 | 48.15 → 46.30 | 49.38 → 49.38 | 53.70 → 51.23 |
| 20Minuten | 39.01 | 39.45 → 39.45 | 38.75 → 38.75 | 39.42 → 39.42 | 38.76 → 38.76 |

[全部逐项分差](../../../experiments/depth_reuse/report/trace/mixed-gaps.csv) · [MeetingBank 长度及首步停止](../../../experiments/depth_reuse/report/trace/lengths.md)。逐轮复用的 MeetingBank 终点没有首步停止。即使把该项恢复到本方法刚学完的 49.57，其他项不动，宏平均只会上升约 2.57 分，达到 52.94。

## 3　训练上的低损失与新题上的正确率

[CRG 分段训练日志](../../../experiments/depth_reuse/report/crg/training.csv) · [训练 CE 的统计方式](../../../experiments/depth_reuse/report.py#L485-L499) · [原评分器](../../../looplora/crg_scoring.py) · [数据清单](../../../experiments/crg-algorithmic-seed11/data-manifest.json)

取本组 `training.csv` 收录的七条 CRG 轨迹，加上[原优化器逐步记录](../../../experiments/loop_adam/records/logs/)的 `lora-adam`、`inflora-adam`、`inflora-penalty` 三条轨迹。十条轨迹在 `caesar_cipher` 最后 100 个有效步按监督 token 加权的平均训练 CE 介于 0.000314 和 0.000627 nat/token 之间。此处是每一步更新前相应训练批次的教师强制损失。刚学完、最后一次生成，以及两者之间的所有阶段，十二条顺序轨迹均为 0/256。Mixed 同样为 0/256。

训练集的 1,600 题包含 95 种完整明文，开发集的 256 题包含 41 种完整明文，集合不相交。两边都覆盖了 1 至 25 的全部位移。按位移与密文字母组成二元组，开发集 580 种中有 579 种在训练中出现过，255 道开发题的全部非空格位置均有相应二元组。原评分器复判 1,600 条训练标准答案和 256 条开发标准答案全部通过。

对同一批生成去掉首尾的空格、制表符、回车和换行，直接检查完整字符串是否等于训练集中某条标准答案。原判分保持不变。下表分母均为 256。

| 方法 | 刚学完命中训练答案 | 终点命中训练答案 | 终点照抄输入密文 | 终点格式合法 |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 247 | 0 | 245 | 251 |
| InfLoRA 8 | 247 | 215 | 0 | 256 |
| InfLoRA 10 | 244 | 230 | 0 | 255 |
| 历史 InfLoRA 8 | 250 | 199 | 0 | 254 |
| Multi-depth Fisher 8 | 220 | 191 | 0 | 256 |
| 逐轮复用 | 250 | 2 | 0 | 233 |
| Mixed LoRA | — | 246 | 0 | 254 |

这个任务的分数始终相同，输出行为发生了变化。对照另两项开发标准答案也都没有出现在训练集的任务，Mixed 在 `binary_matrix` 上答对 255 题，在 `rotate_matrix` 上答对 250 题。完整答案不重合本身不能解释正确率。密文任务的结果也不能直接外推到其他任务。对于只有两个合法标签的分类题，命中训练答案本来就很常见。

## 4　暴露次数相同，任务在损失中的权重仍可不同

[18 项完整系数](diagnostics/batch-weights.csv) · [CRG 原批次统计](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/ouro_peft_scaling/report/ce_weights.csv) · [TRACE 原训练归一化](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/peft_replication/engine.py#L105-L120) · [本机去补齐路径](../../../experiments/depth_reuse/packed.py#L104-L117)

两个日程在每个任务内部的样本 ID 序列一致。每个有效批把读出交叉熵总和除以全批的监督 token 数，包含 EOS。令 $n_{bt}$ 表示第 $b$ 批来自任务 $t$ 的监督 token 数，$B$ 为有效批数。把批内 CE 写成各任务批内 token 平均损失的加权和后，任务 $t$ 在各步的平均系数为

$$
w_t=\frac{1}{B}\sum_{b=1}^B\frac{n_{bt}}{\sum_u n_{bu}}.
$$

顺序训练同一有效批只有一个任务，该系数等于该任务的步数占比。Mixed 在同一批内混合任务，分母包含其他任务的答案。这些值不包含学习率、裁剪、梯度方向、AdamW 状态或历史惩罚，不能据此推断实际更新大小及分差的原因。

| 基准 | 任务 | 暴露次数 | 监督 token | Mixed 系数 | 顺序系数 | 顺序 / Mixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CRG | binary_alternation | 25,600 | 53,904 | 1.211% | 10.000% | 8.26 |
| CRG | binary_matrix | 25,600 | 1,180,256 | 25.079% | 10.000% | 0.40 |
| TRACE | C-STANCE | 36,328 | 72,656 | 0.494% | 14.174% | 28.72 |
| TRACE | FOMC | 36,328 | 72,656 | 0.494% | 14.181% | 28.70 |
| TRACE | MeetingBank | 36,328 | 3,625,612 | 22.892% | 14.181% | 0.62 |
| TRACE | ScienceQA | 36,327 | 7,829,992 | 47.227% | 14.187% | 0.30 |
| TRACE | NumGLUE-cm | 5,594 | 18,997 | 0.128% | 2.283% | 17.83 |

两组任务系数的总变差距离 $\tfrac12\sum_t|w_t^{\mathrm{seq}}-w_t^{\mathrm{mix}}|$ 在 CRG 为 36.83%，在 TRACE 为 52.15%。若只做算术替换，把公式中的监督 token 数改成样本数，分别为 0.00% 和 0.096%。后者对应先在样本内平均再在批内平均，同时改变了同一任务内长短答案的相对权重。没有据此重新训练。

C-STANCE 和 FOMC 的顺序系数均约为 Mixed 的 29 倍，顺序 LoRA 的即时成绩相对 Mixed 在前者低 7.81 分，在后者高 9.77 分。要区分任务时间顺序和批内权重，可以固定原单任务批次的全部内容，只改变这些批次在任务之间的交织顺序，并保持相同的初始化、优化器和学习率日程。这一对照与普通 Mixed、同容量 Mixed 各自回答不同问题。

## 5　复核入口与边界

- [逐任务 CSV](diagnostics/trajectory-scores.csv) 共 216 行，按计算路径、方法和任务分组。原始逐题分数来自 [scores.existing](../../../experiments/depth_reuse/scores.py#L113-L128) 中的 CRG 存档和 [records](../../../experiments/depth_reuse/records/) 中各组的 `*-scores.json.gz`。按 [indexed](../../../experiments/depth_reuse/analysis.py#L29-L62) 对齐各阶段的题序，只计完成相应任务后的格子。`best_task_stage` 和 `best_item_stage` 分别对应 $T$ 和 $E$ 的分任务值。末三列是逐题的 $(P_i-M_i)_+$、$(M_i-P_i)_+$、$(M_i-\max_{k\geq t}s_{t,k,i})_+$ 各自先取正部再平均，$x_+=\max(x,0)$。CRG 各列乘以 $256/100$ 可换回该任务的题数。
- [密文任务 CSV](diagnostics/crg-cipher.csv) 共 85 行，十二条顺序轨迹各有第 4 至 10 阶段七行，Mixed 只有终点。每行的两个掩码均按开发集原序逐题写 0 或 1，对应命中训练标准答案、照抄当前密文。生成存档的 SHA-256 与已发布的原始单元格核对，题目 ID 与开发集逐行核对，重新运行判分并核对合法和正确标记。CSV 可直接复算计数。独立重建掩码需相同摘要的本地生成文本及原数据，仓库未发布题面或生成文本。
- [批次 CSV](diagnostics/batch-weights.csv) 按[冻结日程](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/peft_replication/protocol.py#L139-L169)的 `cl256` 和 `mixed` 前缀逐步重建。[CRG 仅复用样本索引日程](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/inflora_scaling/protocol.py#L44-L49)。监督长度一律取 [Ouro 长度表](../../../experiments/mixed-lora-seed11/logs/lengths/) 中相应任务和样本的第二列。逐一核对[顺序日程摘要](../../../experiments/depth_reuse/forecast_report.py#L25-L28)、[Mixed 日程摘要](../../../experiments/depth_reuse/scores.py)、任务内逐样本索引和批宽分布。CRG 共 16,000 步、4,616,784 个监督 token，TRACE 共 16,163 步、15,981,753 个监督 token。两者各有 256,000 次样本暴露。
- 上述单种子开发集对比只描述现有答卷。普通 Mixed 和同容量 Mixed 应分别报告。容量核对需区分每步可训练参数、累计的有效秩与存储量、推理计算量。若方法逐阶段冻结并增加适配器，只对齐某一阶段的秩不能确保累计容量相同。

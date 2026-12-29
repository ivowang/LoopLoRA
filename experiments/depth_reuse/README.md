# Ouro 的逐轮历史子空间复用实验

[结果、阶段矩阵与成本](report/README.md) · [方法与局部最优性](../../docs/studies/depth-reuse/method.md) · [逐题动机](../../docs/studies/long-training-retention/headroom.md) · [实现计划](../../docs/superpowers/plans/2026-12-28-depth-reuse.md)

## 从远程 main 复核全部结果表

在仓库根目录使用 Python 3.11.15、NumPy 2.4.3 和 Matplotlib 3.10.8 执行以下命令。图文件按字节比对，字体、绘图环境及压缩库版本会影响输出。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.depth_reuse.verify
```

[核验程序](verify.py)只读取仓库内的归档。它会检查两套主表、原生复核、补充训练、分阶段开关、forecast、误差分解、SwanLab 回执、图表和 `paper.md` §4.21 的自动生成部分。无需 GPU、模型权重、开发题原文或远程凭证。该命令复算统计结果，训练及生成复现需使用后文列出的数据和模型。两项主实验共 277,691 题次，复评和干预另计。

## 预先固定的比较

Ouro-1.4B Base，Q/V，原生四轮，训练与推理相同，唯一监督为末轮交叉熵。主分析使用种子 101、原训练顺序、完整 256k 样本暴露和开发集，结果不与种子 11 的测试集拼表。高预算指重复的样本暴露量。CRG 包含 10 项，每项 1,600 条训练样本重复 16 次，共 16,000 步、4,616,784 个监督 token。TRACE 使用 Order 1 全 8 项、16,163 步、15,981,753 个监督 token。两组都保留既有的逐批次编号和学习率设置。

| 运行名 | 机制 | 用途 |
| --- | --- | --- |
| lora | 连续秩 8 的原始 LoRA，AdamW 学习率 0.0003 | 无保护参照 |
| inflora | 任务局部秩 8 的静态 InfLoRA，AdamW 学习率 0.0005 | 同机强基线 |
| r10 | 静态 InfLoRA 每项上限 10 | 增加可训练参数的对照 |
| tied | 共享 8 加共用同一个输入方向组的 2 | 共享最优解 |
| pooled | 共享 8 加逐轮 2，历史二阶矩按轮汇总 | 逐轮自由度的对照 |
| ours | 共享 8 加逐轮 2，历史二阶矩分轮估计 | 主方法 |
| fisher | Multi-depth Fisher 8 | 既有强基线 |
| mixed | 混合 LoRA | 同预算非顺序参照 |

InfLoRA 各组沿用标定上限 128、DualGPM、任务边界重置 AdamW、总梯度裁剪 1、权重衰减 0。tied、pooled、ours 的首任务与 inflora 完全相同，从第 2 项起才使用历史。每次任务结束训练至最后一步。记录实际秩、校准量、时间、显存与固定因子大小。训练过程不读取开发题。训练和评测记录到 SwanLab 项目 `loora`，归档文件保存实际来源。既有记录明确标注是否同机、是否重新生成、是否仅为原机外部参照。

### 补充参照

在新方法首轮训练尚未完成、未执行开发集解码时，另列既有同机 [InfLoRA 8 + 历史响应正则](../loop_adam/report/README.md) 和跨训练机器的历史 InfLoRA 8。前者是此前同机十条优化器对照中终点最高的一条，离开前九项时各额外访问当期 1,600 条训练记录，计算量另计。后者使用相同 vLLM 配方在本机复评。两者均限 CRG 的补充表，TRACE 原生复核另有其对应的历史模型。原表的八个方法和开发目标不变。比较现有顺序学习高分时同时列出补充参照。

## Forecast

[实测报告、逐次切换与离线复算](report/forecast/README.md) · [小步长补测及误差分解](report/forecast/locality/README.md)

以静态 InfLoRA 学完第 $k-1$ 项时的真实模型为起点，覆盖每次切换。128 条当前训练记录用于计算方向。另取不在该项标定集中的固定训练题，当前最多 64，历史每项最多 16。历史题曾参与原轨迹训练，和本次方向标定题分离。旧任务 CE 在全部旧题的监督 token 上加权，另列每项 CE。旧题只做离线打分，不参与方向构造、训练或选模。各候选共用相同输入。先测量预测收益、受保护梯度能量、跨轮相干程度、历史分轮差异，再临时施加实际更新，测量新旧末轮 CE 的变化并还原。单位响应预算按相应投影历史输出能量的 $10^{-5}$ 和 $10^{-4}$ 两档缩放，额外记录不含岭项的响应代价。这里的预算按因子转换为 BF16 前的数值计算，实测 CE 使用 BF16 前向。对每个状态核对共享与逐轮最优值的不等式。预测与实测不一致时同时列出，完整训练仍按既定方法执行。

### 将 forecast 与训练轨迹对齐

离线核对将每次 forecast 内记载的检查点与独立的静态 InfLoRA 训练档案逐一比较。CRG 使用已有的同机训练记录，TRACE 使用本轮去补齐训练的记录。归档新 TRACE 运行时，在导入 forecast 前先按下文保存静态训练记录。TRACE 的 forecast 用原生补齐前向在去补齐训练的模型上计算 CE。

在读到 CRG 合并二阶矩组完整成绩后，增加一项离线核对。只取第一次任务切换，因为三组在这时能从相同的 InfLoRA 8 权重开始。先验证起点权重、标定题、48 个投影的方向统计、批次序列和更新前的初始损失。对比两档响应预算和三档小步长的独立新题 CE 变化，按优化器更新数把第 2 项训练分成十段，在每段内用监督 token 数加权各批次 CE。另列开发集中第 1 项在这次切换前后的变化，以及第 2 项刚学完与终点的得分。训练损失包含实际的共享与额外分支更新，临时扰动只对额外分支作用。每一步的记录在参数更新前取得。该核对不引入新超参、训练或评测。

## 评价与判断

1. 训练结束后对每个阶段的每个任务做完整的原生 vLLM 贪心生成。分别产出 CRG 的 10×10 和 TRACE 的 8×8 矩阵。CRG 是严格 pass@1，TRACE 使用各任务既有评分器。首项没有前一阶段时不估计起点。对顺序训练报告刚学完 $A$、最终 $P$ 和全部任务等权的 $A-P$，并列旧任务均值和分项变化。混合训练只作同预算终点参照。
2. 优先验证每个基准的 ours 对同机 inflora 和现有强基线的差距，保留所有消融的正负结果。目标为最终均分超过同条件最强 CL 方法 2 个百分点、刚学完得分提高且旧项保留相近或改善。这是研发目标。不同来源的成绩不作同机配对推断。对齐评测题和提示簇计算配对区间，检查剔除最大单项贡献后的差距。
3. 首轮以两项 256k 完整实验为主。复核候选再使用 128k 和多个训练种子。单种子、单顺序的开发结果不能确立 SOTA。追加改动单独命名并列出成本，不改写首轮设定和分数。

## 复现条件

在主分支根目录运行。训练和生成需要[底座与数据](../long_training_retention/README.md#准备原版依赖)及[独立导出的冻结代码](../loop_correction/README.md#复现)。使用 [56da088](https://github.com/ivowang/LoopLoRA/tree/56da0881bb3b1119746452cff5ddea658d1acd22) 中的日程和对应后端。脚本 [run.sh](run.sh) 从 `LOOP_ADAM_SOURCE` 或 `$LOOP_CORRECTION_ROOT/source` 加载，原始模型、数据、权重与认证信息均不在 Git 中。[离线复算](#从检查点到论文表格)仅需仓库和 CPU 环境。

**三组实验的入口**　下表给出主版本。每行在仓库根目录用新的终端，先定义 `run=experiments/depth_reuse/run.sh`。所有目录变量同步用于该组的训练、观察、日志、归档和解码。训练开始并生成 `manifest.json` 后，按[历史响应](#实际训练后的旧输入响应)与[日志](#从检查点到论文表格)两节在独立终端启动两个只读进程。训练结束后再执行解码。其他常规训练对照可把 `ours` 替换成表首的运行名，参考模型转换与补充训练另有命令。

| 组别 | 训练前设置 | 逐轮复用训练 | 完整生成 |
| --- | --- | --- | --- |
| CRG 主表 | `unset DEPTH_REUSE_ROOT` | `bash "$run" 0 train ouro-crg ours` | `bash "$run" 0 evaluate ouro-crg ours` |
| TRACE 主表 | `export DEPTH_REUSE_ROOT="${LOOPLORA_DATA:-/data0/ziyi/looplora}/depth-reuse-ouro-packed-101"` | `bash "$run" 0 packed ouro-trace ours` | `bash "$run" 0 evaluate ouro-trace ours` |
| TRACE 原生复核 | `unset DEPTH_REUSE_ROOT` | `bash "$run" 0 train ouro-trace ours --pause 2291`，继而 `bash "$run" 0 retention ouro-trace ours` | `bash "$run" 0 evaluate ouro-trace ours` |

默认根目录位于 `$LOOPLORA_DATA/depth-reuse-ouro-101`，本机 `LOOPLORA_DATA` 默认为 `/data0/ziyi/looplora`。原生复核实际从第一项的提交点恢复。表中的 `--pause` 使这一切换可重复，无须中断进程。原生前七阶段在 GPU 3 解码，末阶段在 GPU 1 解码，评分时按阶段顺序合并。上表给出单卡串行解码方式。CRG 的 forecast 固定读取 `$LOOP_ADAM_ROOT/inflora-adam`。TRACE 的 forecast 必须使用去补齐目录的 `inflora`，两个基准均按[原始 forecast 归档说明](report/forecast/README.md)操作。

### CPU 绑定与计时

[同一批次流的训练吞吐、完整解码计时及分卡采样](report/throughput.md)随各组归档更新。GPU 数值来自本机 0–3 号卡，按主机时间每秒执行一次设备监测，保留显存、功率和核心时钟。评测前后不变更 vLLM 的评分题、解码上限、批次安排或数值精度。

TRACE 两条逐轮复用轨迹完整匹配 16,163 次更新的样本编号摘要、阶段、步号、题次和监督 token 数。按末阶段提交时间计，原生 80,764.76 秒，去补齐 24,787.38 秒，吞吐由每秒 3.17 题次增至 10.33 题次，约为原来的 3.26 倍。两个独立训练的注意力内核、浮点归约、微批和激活保留策略有差别。原生调度在 36 个拆批步骤额外核对了梯度。两条路径统一使用原生 vLLM 的四轮生成。

本机 GPU 0–3 各自运行一个进程。`run.sh` 的 CPU 编号为这台双路主机选择，异机可用 `DEPTH_REUSE_CPUS=0-5` 等本地可用编号覆盖。每个进程的 GPU 编号和锁保持独立。四项在跑的训练于 2026-12-29 00:03 UTC 调整 CPU 绑定，避开该时段其他作业占满的物理核心。调整时处于 CRG 的 `tied` 和 `projected`、TRACE 去补齐的 `tied`、原生复核的 `ours`。调整没有重启训练或更改微批划分、优化器和计算内核。

[GPU 0 同一训练阶段的计时](records/cpu-affinity.csv)取 `projected` 首任务两个 150 步窗口。步骤 25 至 175 的经过时间差为 73.13 秒，步骤 225 至 375 为 54.34 秒，每步从 0.488 秒变为 0.362 秒。前 400 步的非计时训练事件均与原逐轮复用匹配。两个窗口的训练题不同，运行时也与其他作业共享主机，不能据此推断其他任务的加速比。

## TRACE 去补齐实验及原生计算复核

2026-12-28，在 TRACE 的三个原生运行均处于首任务、尚无新分支或开发分数时，因计算资源调整执行方式。先用 24 个真实批次做速度测量，这些更新不进入正式模型。顺序和混合日程均为 256,000 题次、16,163 次更新、15,981,753 个监督 token。两者均有 129,868,592 个非填充 token，去掉每条序列无后继标签的末位置后共 129,612,592 个前向位置。组批次序不同导致填充量和微批数不同。

| TRACE 256k 日程 | 补齐位置 | 补齐微批 | 去补齐微批 |
| --- | ---: | ---: | ---: |
| 顺序学习 | 213,745,230 | 36,224 | 56,953 |
| Mixed LoRA | 313,393,422 | 53,153 | 58,754 |

按[冻结日程](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/inflora_scaling/protocol.py)逐批取[样本长度](../mixed-lora-seed11/logs/lengths/ouro-trace.json)，按下述规则拆分。补齐位置在每个补齐微批内取最长序列长度乘行数后求和。两种日程分别核对完整批次摘要，去补齐微批数与[原始训练记录](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/peft_replication/report/ouro-trace-packed/training.csv#L18-L19)一致。其中顺序 Fisher 另用 1,024 条标定记录，按样本计一次含 56,398 个监督 token，共执行 1,536 对标定前向和反向传播。混合训练无此标定。

- **完整八方法比较** 使用[冻结的 PackedOuro 路径](https://github.com/ivowang/LoopLoRA/blob/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/peft_replication/ouro.py)。LoRA、静态 InfLoRA、r10、tied、pooled、ours 均从同一底座重新执行全部训练步。Fisher 和 mixed 取此前在同一去补齐路径训练的[原始记录](https://github.com/ivowang/LoopLoRA/tree/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/peft_replication/report/ouro-trace-packed)，验证权重哈希并统一做本机 vLLM 评测。两者训练机器不同，单列来源。分轮方法在每次调用时读取当前任务输出因子和该轮固定输入因子，已完成任务先合并。保留原始批次顺序与更新边界，微批先按 16 行、8,192 个补齐位置拆分，再按 3,840 个实际输入位置拆分。末端没有监督目标的位置不进入前向，保留 EOS 损失。各样本使用独立位置和因果掩码。每次 AdamW 更新只归一化、裁剪一次。新跑的 InfLoRA 系列方向标定和历史统计统一使用原生完整输入。历史 Fisher 标定使用其归档的去补齐实现。推理保留原生 vLLM 路径。
- **原生复核** 另外保留 Ouro 原生补齐 SDPA 的 ours 与历史原生对照。原生与去补齐在注意力内核、浮点归约和累积微批上有区别。原生计算的部分训练记录不参与完成组排名。去补齐组的静态 InfLoRA 单独提供 TRACE forecast 的起点，禁止混用历史轨迹。

采用不同的运行目录，去补齐入口为 `DEPTH_REUSE_ROOT=/data0/ziyi/looplora/depth-reuse-ouro-packed-101 bash experiments/depth_reuse/run.sh 0 packed ouro-trace inflora`。训练、评测、日志和 forecast 使用相同目录变量。两条轨迹即使分数更高也不跨协议替换。

原生 TRACE 的 inflora 与 pooled 在第 400 步保存后暂停，r10 仅做四步冒烟检查。以上记录与去补齐重训目录分离。检查点恢复会验证模型、配置和已提交训练事件。

### 对照权重与环境

离线审计使用 Python 3.11 或更高版本。在同一冻结代码、原始权重和目录下执行以下命令。`reference` 只校验并转换分支，标签沿用该方法的实际训练来源。对于 Fisher，逐阶段截取已提交的分支，逐一比对摘要。对于 mixed，仅保留终点。新转换权重需再执行 `evaluate`。

```bash
run=experiments/depth_reuse/run.sh
export DEPTH_REUSE_ROOT="${LOOPLORA_DATA:-/data0/ziyi/looplora}/depth-reuse-ouro-packed-101"
for arm in fisher mixed
do
  bash "$run" cpu reference ouro-trace "$arm-packed"
  bash "$run" 0 evaluate ouro-trace "$arm"
done
unset DEPTH_REUSE_ROOT
for arm in historical fisher mixed
do
  bash "$run" cpu reference ouro-trace "$arm"
  bash "$run" 0 evaluate ouro-trace "$arm"
done
```

## 追加的机制测量

以下测量在完成 CRG 静态 InfLoRA 的原始 forecast 后、首次得到新增分支的阶段结束权重和任何新开发集得分前制定。原两档预算、训练方法及其评价保持不变。

### 局部范围

CRG 第一档的线性预测平均达到 131.64 nat/监督 token。为检验步长和跨样本迁移，另在每个检查点固定三个预测下降上限 $c\in\{0.1,0.5,2\}$。令 $g_m$ 为方法 $m$ 在能量比例 1 下的总预测下降量，取 $f=(c/\max_m g_m)^2$。在同一个检查点，同档三种方法共用一个 $f$。比例只取决于当前标定梯度和历史统计。保留原题、原始 BF16 前向和所有切换。旧题不参与定标。

分别记录标定题的线性预测、新题的线性预测、新旧题的实测 CE 变化，以及新题上同时施加正向和反向扰动得到的中心差分。实测新题与方向标定分离。新题梯度只做离线投影，方向固定后再计算。比较两个线性预测可以测量样本迁移，比较新题线性预测与实测值可以量化步长、非线性和数值精度合在一起的影响。新题反传标定的微批上限为 4 行和 2,048 个补齐位置，前向计分沿用基准设置的 17 或 16 行和 8,192 个位置，因此还包括 BF16 在不同批形状下的数值差异。结果只用于解释原方案。

在同一切换和扰动下，记标定预测为 $p$，独立新题预测为 $q$，独立新题的实测下降为 $a=L(0)-L(h)$，中心差为 $b=[L(-h)-L(h)]/2$。逐项计算

$$
p-a=(p-q)+(q-b)+(b-a).
$$

第一项比较两个互斥题集上的一阶预测。第二项比较独立新题的线性项与正负扰动的奇次响应。第三项为 $[L(h)+L(-h)]/2-L(0)$，测量偶次响应。三项均可带符号，有限差分包含数值误差。比较不同幅度时，将每次切换的各项除以共同的标定上限 $c$，再跨切换等权平均。

### 实际训练后的旧输入响应

每次切换保留上个任务结束时的历史二阶矩 $\bar C_d$，在当前任务提交后，用实际输入因子 $T_d=[A; R_dU^\top]$ 和输出因子 $S=[B,C]$ 计算

$$
E_d=\operatorname{tr}((S^\top S)(T_d\bar C_d T_d^\top)).
$$

按共享、额外分支切分两个小矩阵，分别求 $E_s,E_e$ 与交叉项 $E_d-E_s-E_e$。三项在同一组历史输入、同一个实际阶段更新上计算，未加岭项。交叉项为正时，两项响应之和的能量大于各自单独能量之和。用保存的 FP32 因子和历史矩阵，在 FP64 下计算该量。度量固定旧输入上的局部投影变化，忽略 BF16 合并舍入、上游输入变化及下游非线性。逐题遗忘需另由 vLLM 生成结果测量。

历史矩阵在训练中滚动保存。每个新增分支的训练进程写出配置后，在相同的运行目录另启 `bash experiments/depth_reuse/run.sh cpu response ouro-crg ours --follow`，按标签和方法替换参数。该进程只读取已提交的统计量和阶段权重，校验哈希，在独立目录中记录两组小矩阵。无需访问训练题或开发题。训练进程不读取这些输出。

### 原生复核的显存调度

原生补齐版 TRACE 在第 4,584 步开始出现多微批更新。`bash experiments/depth_reuse/run.sh 1 retention ouro-trace ours` 可以从同一运行目录恢复，用原有 78,000 层位置的上限按微批决定保留多少层激活。单微批沿用原函数。每个阶段或重启后的首次拆批更新及此后每 250 次拆批更新，额外运行一次原生梯度计算，验证两种调度的 token 数、微批数、CE、裁剪前总范数、裁剪后每个参数的梯度、随机状态。全部相同后 AdamW 只更新一次。训练日志逐步记录额外脚本摘要和核验标记。该复核与八方法去补齐比较分开。额外核验只覆盖被抽查的步骤。

### 补充的生成干预

截至 2026-12-28 15 时 11 分 UTC，CRG 前两项已提交，尚未执行新模型的开发集解码。第二次提交中额外分支的旧输入响应能量为共享分支的 52.34%，两者有正交叉项。为直接观察额外分支对生成的影响，预先固定以下无重训诊断。使用同一输入、同一原生 vLLM 评测和相同训练检查点，单独列出，与完整训练分表。

- **关闭当期额外分支**。第 $k$ 阶段只把第 $k$ 项的新增输出列置零，保留当期共享列和之前各项的完整增量。首项无额外分支。对照开启和关闭时的当期新题得分及已学旧题逐项得失。该干预以共同训练出的参数为条件，移除当期分支不会还原另一条训练轨迹。下一阶段会恢复此前移除的分支，故只计算同一阶段开启减去关闭的差值，不把对角线到末行的差称为遗忘。
- **按历史响应上限缩放**。对第 $i$ 次提交，将各层各轮的能量加总为 $E_s,E_e$ 和交叉项 $E_x$。定义 $\rho_i$ 为 $[0,1]$ 中满足 $E_e \rho^2+E_x \rho\le E_s/4$ 的最大值。1/4 来自新增与共享分支的名义秩比。第 $k$ 阶段对每个 $2\le i\le k$ 的额外输出统一乘以该次提交时的 $\rho_i$。校正不读取开发集得分或旧训练样本。该代价上限针对固定旧输入和 FP64 系数运算，随后以 FP32 存储缩放后的输出列，部署还包括 BF16 舍入。历史矩阵和下一任务初值均来自原训练轨迹，校正只发生在解码前，不把校正结果反馈到训练。

优先完成八方法主表，再在 CRG 和 TRACE 上做上述两项诊断。所有阶段和任务独立汇报，不从多个分数中按任务或阶段选择系数。


两种诊断用独立目录 `current-off`、`bounded`，在完成训练和小矩阵归档后执行 `bash experiments/depth_reuse/run.sh cpu intervention crg current-off` 或 `bash experiments/depth_reuse/run.sh cpu intervention crg bounded`。在每个目录执行原来的 `evaluate`。TRACE 使用去补齐运行目录并替换 `crg` 为 `trace`。归档前从父权重和每阶段系数重新计算并逐一匹配因子摘要。解码器的 `kind=primary` 只标识原始计分通道，组别由独立清单区分。SwanLab 的诊断组沿用 `depth-reuse-eval-<组>-<干预名>-256k`，配置含 `role=decoder_intervention` 和父评分摘要，按响应上限缩放的分差方向为校正后减原模型。

## 从检查点到论文表格

CPU 归档使用训练时的冻结源码，核验过程对照 `records/schedule.json` 中的批宽，以种子 101 从每个任务的原始池重建所有索引。重建出的 256k 序列必须与冻结协议的完整摘要相同。每步还核对任务、训练题数、监督 token 数、微批数和索引摘要，检查所有已提交分支保持原样。两组顺序训练中使用额外分支的方法与本组 InfLoRA 分别比对首任务的全部更新与权重。已有的 CRG 基线按内容摘要读取原始归档。

以下以原生 CRG 为例。`tracking` 与训练并行，在写出训练清单后启动。`response` 仅用于 `ours`、`tied` 和 `pooled`。权重转换、解码、归档和 SwanLab 验证均须使用对应实验的根目录。

```bash
run=experiments/depth_reuse/run.sh
bash "$run" cpu tracking ouro-crg ours
bash "$run" cpu tracking ouro-crg ours --verify
bash "$run" cpu audit crg ours --archive train
bash "$run" 0 evaluate ouro-crg ours
bash "$run" cpu audit crg ours --archive eval
bash "$run" cpu score_tracking crg ours
bash "$run" cpu score_tracking crg ours --verify
bash "$run" cpu audit crg ours
```

- 逐步训练指标在阶段首步、每 10 步和末步镜像到私有项目 `loora`，完整日志保存在 `records/<组>/<方法>-training.json.gz`。生成分数按任务和训练阶段镜像。归档前从远程逐一核对上传值。外部控制权重与冻结干预从 `evaluate` 开始，不产生训练日志。
- 报告组名分别为 `crg`、`trace`、`trace-native`，训练标签为 `ouro-crg` 和 `ouro-trace`。使用 `trace` 时导出 `DEPTH_REUSE_ROOT` 指向去补齐目录。两种 TRACE 设置对应不同计算路径和权重摘要。
- 各方法生成记录保留原始题目 ID 或 ID 顺序摘要、逐题得分、终止条件、生成长度、提示簇和模型摘要。题目、答案、SwanLab 账户凭证和完整模型不纳入 Git。以前的 CRG 存档仅有二值逐题结果和 ID 摘要，题目均为独立提示簇。

从仓库根目录可离线重算。采用 Python 3.11 与 NumPy。常规核验只包含已提交的完整组。`--complete` 额外要求全部主组、原生复核、补充参照、解码干预齐备，以及两个基准上原始与小步长 forecast 的四份 SwanLab 核验记录。另增的 `projected` 独立使用 `python -m experiments.depth_reuse.audit crg projected` 核验，不改变首轮完整性要求。

```bash
python -m experiments.depth_reuse.forecast_report --check
python -m experiments.depth_reuse.locality_report --check
python -m experiments.depth_reuse.report
python -m experiments.depth_reuse.report --check
```


图表使用同样的核验记录，输出 PNG 预览及矢量 PDF。固定绘图环境为 Python 3.11、NumPy 2.4.3、Matplotlib 3.10.8。先生成图再更新索引，原图可用 `--check` 比对。

```bash
python -m experiments.depth_reuse.figures
python -m experiments.depth_reuse.report
python -m experiments.depth_reuse.figures --check
python -m experiments.depth_reuse.paper --check
```

`paper --check` 从已核验的归档逐项校对论文 §4.21，从“一阶预测与实际交叉熵”小节起至第 5 节之前。只在需要更新这些表格时使用 `paper --write`，随后查看 `git diff -- paper.md`。`paper --complete --check` 还核对全部组别是否齐备。

小步长补测在原始 forecast 全部完成后执行。依次运行 `bash experiments/depth_reuse/run.sh 0 locality ouro-crg` 与 `bash experiments/depth_reuse/run.sh cpu locality_report --archive ouro-crg`。两档原始 forecast 与三档补测的 SwanLab 运行名分别以 `forecast`、`locality` 区分。日志中的 `eval/P` 在每次切换后取截至当前的已见任务均值，最后一次才是全任务终点。`eval/A` 同样只计已见任务的对角线。所有降幅均明确标出正负方向。

## 事后分析与复核

[一页汇总](report/comparison.pdf)列出两条主训练路径的完整顺序方法、补充训练和混合终点。两边统一以同机 InfLoRA 8 为参照。与混合训练仅计算终点差。去补齐 TRACE 的[长度分析](report/trace/lengths.md)除主方法外，另在看到仅末轮补测第 7 阶段后，按所有顺序训练方法统计 MeetingBank 的首 token 停止、达到生成上限和剩余情况。每次均按原始分数和同一批题计算。与混合训练的差距和长度统计均不用于选取权重。

**双方即时都达到的分数在终点还剩多少**　[CRG 逐题交集](report/crg/overlap.md)和 [TRACE 分数区间](report/trace/overlap.md)在两条主轨迹、逐轮开关结果已知后提出。先固定每道题在两个方法刚学完时共同达到的分数阈值，再将终点差分解成三项。第一项来自这些共同阈值，第二项来自原本只有一方达到的阈值，第三项来自各自超过自身即时分的部分。对主方法与同机 InfLoRA 8 的共同部分还计算每个阶段只切换本期额外分支的贡献。分组由观测得分决定。没有新增训练或使用开发题选择权重。[脚本](overlap.py)从同一逐题归档生成全体和排除最后一项的均值，并复核每一条轨迹的终点分解。

逐轮复用的 CRG 开发集全部解码后，按刚学完到终点的损失选取最高的两项，复算 [binary_matrix、binary_alternation 的错误类型](report/crg/errors.md)。所有完成的对照均使用相同两项。原始评分保持不变，单格错误、相差 1 和少数类答对数只用于定位变化。执行 `python -m experiments.depth_reuse.errors --archive` 可以从数据盘的原始答卷重算，执行 `python -m experiments.depth_reuse.errors --check` 可以只用仓库核对汇总表。公开归档包含各类计数和题序摘要，不包含单题文本。运行前对训练目录和评测目录使用默认的 CRG 路径，或设置 `LOOPLORA_DATA`、`REP_DATA` 和 `DEPTH_REUSE_ROOT`。

[响应能量表](report/crg/response.md)按轮加总 48 个 Q/V 投影，再用后两轮的额外能量除以四轮的额外能量。同步列出同次切换前后的旧项平均变化与最低单项变化。各轮同时作用于模型，能量占比不能解释为损失归因比例。

对预先固定的“关闭当期额外分支”实验再按旧任务分解。记 $S_{ij}$ 为主模型学完第 $i$ 项时对任务 $j$ 的得分，$Q_{ij}$ 为同一模型只关闭这次提交的额外分支后的得分。则

$$
S_{Tj}-S_{jj}=\sum_{i=j+1}^T(S_{ij}-Q_{ij})+\sum_{i=j+1}^T(Q_{ij}-S_{i-1,j}).
$$

第一项是依次开启各次额外分支的同阶段差值之和。第二项包含共同训练的共享更新等剩余变化。恒等式左侧只使用主模型的两个得分，没有将 $Q$ 当成单独的一条训练轨迹。两个和可以相互抵消。这个分解无法确定如果训练时就移除某一分支会发生什么。

### 限制各轮响应的补充训练

原始 CRG 和 TRACE 开发分数已知后，增加 [逐步约束版 projected](../../docs/studies/depth-reuse/projected.md)。只运行一次 CRG 256k，单独作为补充表，原八项主比较和两项解码干预均保留。步骤和适用范围见链接。

```bash
unset DEPTH_REUSE_ROOT
run=experiments/depth_reuse/run.sh
bash "$run" cpu projected ouro-crg projected --inspect
bash "$run" 0 projected ouro-crg projected
# 在 manifest.json 生成后，从另外两个终端同步启动这两项只读进程
bash "$run" cpu tracking ouro-crg projected
bash "$run" cpu projected ouro-crg projected --observe
# 全部完成后
bash "$run" cpu tracking ouro-crg projected --verify
bash "$run" cpu audit crg projected --archive train
bash "$run" 0 evaluate ouro-crg projected
bash "$run" cpu audit crg projected --archive eval
bash "$run" cpu score_tracking crg projected
bash "$run" cpu score_tracking crg projected --verify
```

训练摘要与推理评分记录在项目 `loora`。另将每步 48 个投影中实际缩放的个数、平均与最小缩放系数、约束最大相对超额写入训练事件。约束误差以共享能量为分母，允许 FP32 因子舍入带来至多 $10^{-5}$ 的误差。只读进程从已提交的模型和独立保存的输入矩重新估计全部 1,728 个逐轮响应，再次验证两个上限。

### 从真实任务入口复核方向

[事后方向测量](../../docs/studies/depth-reuse/alignment.md) 使用本组已经归档的实际轨迹。先核对训练、响应和生成，再对每个任务调用原标定梯度函数。只读，不开优化器。CRG 另对逐步约束版本运行同样的检验。按上面的路径为 TRACE 去补齐组设置 `DEPTH_REUSE_ROOT`，对 CRG 使用默认目录。示例为 CRG 主版本。

```bash
run=experiments/depth_reuse/run.sh
bash "$run" 0 alignment crg ours
bash "$run" cpu score_tracking crg alignment-ours
bash "$run" cpu score_tracking crg alignment-ours --verify
```

测量在各个任务入口进行，SwanLab 步号采用被测增量实际提交的训练步。保留每个物理投影的 2×2 数值摘要和内积。`python -m experiments.depth_reuse.report --check --complete --supplements` 同时要求首轮完整结果、逐步约束补测、两条补空间训练、两条仅末轮分支训练、全部三份方向测量和两组逐轮开关的独立核验记录。

### 同一次任务切换中四轮各自的影响

[阶段选择与计算](../../docs/studies/depth-reuse/depth-effects.md) 固定选择两次原轨迹中降幅最大的切换。每次启用或关闭某轮的本期额外分支，保留旧增量和当前共享分支，在四轮 vLLM 上跑所有已见任务。此项需先归档对应的 `ours` 和 `current-off`。下面为 CRG，去补齐组切换目录并将 `crg` 改为 `trace`。

```bash
run=experiments/depth_reuse/run.sh
bash "$run" 0 depth_effects crg
bash "$run" cpu score_tracking crg depth-effects
bash "$run" cpu score_tracking crg depth-effects --verify
```

SwanLab 的 1 至 16 步依次是开关集合编号加 1，第 1 轮对应最低位。字符串从左到右按调用次序书写。每个集合都按原评分器重算，关闭和开启两端要求逐题生成与原记录一致。本节只使用已经完成的主模型检查点，没有额外训练。

## 补空间逐轮增量

看到原逐轮复用两条开发轨迹后增加的[补充对照](../../docs/studies/depth-reuse/orthogonal.md)。限定新增两维也避开 DualGPM 保护空间，另排除本阶段的共享方向。两种训练计算路径分别沿用对应主比较的固定日程。开发成绩不影响运行时的空间选择。

在原生 CRG 目录直接执行下面的命令。换到 TRACE 时，先设置本页上文的去补齐 `DEPTH_REUSE_ROOT`，将 `tag` 改为 `ouro-trace`、`key` 改为 `trace`。观察进程需在训练创建 `manifest.json` 后用独立终端启动，在对应训练期间运行，以便在轮换二阶矩文件前保存逐层响应。

```bash
run=experiments/depth_reuse/run.sh
tag=ouro-crg
key=crg
bash "$run" 0 orthogonal "$tag" orthogonal
# 并行的两个只读进程
if [ "$tag" = ouro-crg ]; then
  bash "$run" cpu roundoff "$tag"
else
  bash "$run" cpu orthogonal "$tag" orthogonal --observe
fi
bash "$run" cpu tracking "$tag" orthogonal
# 等训练、观察、上传都完成
bash "$run" cpu tracking "$tag" orthogonal --verify
bash "$run" cpu audit "$key" orthogonal --archive train
bash "$run" 0 evaluate "$tag" orthogonal
bash "$run" cpu audit "$key" orthogonal --archive eval
bash "$run" cpu score_tracking "$key" orthogonal
bash "$run" cpu score_tracking "$key" orthogonal --verify
```

### 补空间对照的响应精度

CRG 补空间对照的只读进程在第 2 项结束时停止过一次。48 个 Q/V 投影中，`core.0.q_proj` 的第 1 轮输入小矩阵最小特征值为 $-8.3150\times10^{-9}$，四轮最大绝对元素为 $0.006072$，超出原检查的相对阈值 $10^{-6}$。训练在此期间照常进行。使用原记录的第 1 项 FP32 二阶矩、已提交的第 2 项权重及相同哈希恢复观察。没有修改训练、解码、原始矩阵或能量。

[只读精度复核](roundoff.py)仅用于补空间对照。对于 $G=T H T^\top$，$H$ 为历史输入矩阵，$T$ 为该轮满行秩的输入因子，取 $E=(-G)_+$ 为负谱的绝对值部分。若给 $H$ 加上 $T^+ E(T^+)^\top$，投影就会变为 $G+E$。这个假设修正的相对 Frobenius 范数至多为

$$
\frac{\lVert E\rVert_F}{\sigma_{\min}(T)^2\lVert H\rVert_F}.
$$

FP64 乘法引入极小的非对称项时，计算对称部分的负谱，并把反对称部分的 Frobenius 范数按平方相加后开方计入分子。原输入半正定检查失败时，只有该上界不超过 FP32 单位舍入误差 $2^{-24}$ 才能保留记录。仍然检查输出 Gram、能量和交叉项。归档保存原值、统计量尺度、因子最小奇异值、上界和复核代码哈希。在上述投影上，上界为 $1.013\times10^{-9}$。若做该假设修正，阶段联合能量将增加 $9.755\times10^{-9}$，未修正的阶段合计为 28.50554。该层当轮额外能量仅为 $1.587\times10^{-8}$，假设修正会改变约 61%，占本阶段额外能量合计 0.07524 的比例约为 $1.29\times10^{-7}$。近零的单层额外能量不宜作相对大小比较。这个上界只针对投影，无法单独定位误差来源或证明整个历史矩阵半正定。离线验证使用归档的两个尺度复算上界，原始矩阵随训练滚动。

## 仅末轮额外分支的完整训练

[候选选择时间、结构与计分](../../docs/studies/depth-reuse/last-call.md) 与前述补空间方案分组保存。两条训练都从初始模型开始。采用上文的 CRG 原生和 TRACE 去补齐根目录、`tag` 和 `key`，分别运行下面的命令。训练、观察与日志进程并行，观察和日志都在训练生成各自 `manifest.json` 后启动。

```bash
bash "$run" 0 last_call "$tag" last-call
# 两个只读进程与训练并行
bash "$run" cpu last_call "$tag" last-call --observe
bash "$run" cpu tracking "$tag" last-call
# 训练和两个只读进程均结束后
bash "$run" cpu tracking "$tag" last-call --verify
bash "$run" cpu audit "$key" last-call --archive train
bash "$run" 0 evaluate "$tag" last-call
bash "$run" cpu audit "$key" last-call --archive eval
bash "$run" cpu score_tracking "$key" last-call
bash "$run" cpu score_tracking "$key" last-call --verify
```

原先的三方向 forecast 均保留。补充训练根据已知开发结果提出。在本次实验中不再增加其他训练候选。

## TRACE 分卡解码复核

上述两个补充实验在 TRACE 使用相同的四轮 vLLM 设置。为使第 8 项训练与前七项推理并行，把各自的一条全程解码命令拆成两个互不相交的阶段集合。同一阶段的八项任务仍由同一张卡上的同一进程按原顺序解码。引擎、题目、最大输出长度、批次及评分器保持一致。主记录通过文件锁和阶段权重哈希合并。另在一张独立的卡上启动全新引擎，连续解码第 7、8 阶段，检验跨进程边界上的生成是否相符。复评结果仅用于核对，保持主矩阵和 SwanLab 正式评分不变。

对 `orthogonal` 使用 GPU 0 训练并评最后一项，对 `last-call` 使用 GPU 2。下面以第一组为例。两个目录都位于数据盘。主生成需要在所有任务评测完毕后依照上节进行归档和日志核验。

```bash
run=experiments/depth_reuse/run.sh
export DEPTH_REUSE_ROOT="${LOOPLORA_DATA:-/data0/ziyi/looplora}/depth-reuse-ouro-packed-101"
arm=orthogonal
train_gpu=0
# 第 7 项提交后
bash "$run" 1 evaluate ouro-trace "$arm" --stages 1 2 3 4 5 6 7
# 第 8 项和训练日志提交后
bash "$run" "$train_gpu" evaluate ouro-trace "$arm" --stages 8
# 复评使用空的独立输出目录，仅链接已提交的输入文件。可以和最后阶段主评测并行。
bash "$run" 3 restart_check "$arm" repeat
# 两份生成都完成后
bash "$run" cpu restart_check "$arm" archive
```

复核只对这两个阶段的八项任务比较。单元格内比较有序题目、提示、模型、投影、解码协议、文本摘要、逐题 token ID、长度、停止情况和得分向量。公开记录保存文件哈希、设备标识摘要、各单元格的观测值摘要和用时。复评入口拒绝已有目录，只在独立引擎连续完成两个阶段后写出摘要。离线检查用主记录的逐题数组和复评特有的元数据重建这份摘要。[复核代码](restart_check.py)在本机读取两份原始文件，在离线报告中用主评分记录逐格核对复评摘要。完整复算命令为 `python -m experiments.depth_reuse.report --complete --supplements --check`。

## TRACE 补充训练的当期分支开关

在[开发集长度统计](report/trace/lengths.md)中，仅末轮方案第 8 项结束时有 160/256 道 MeetingBank 题首步生成 EOS。以下开关在看到完整分数后设计。目标是检验同一检查点上首步停止和当期新增两维的关系，同时测量新任务表现。固定原评测全部设置，不重训、不禁止 EOS、不调整最大长度，也不依题选用权重。

- 补空间和仅末轮各用 8 个已提交检查点。第 1 项原样重评。第 2 到第 8 项只关闭该次提交在 48 个 Q/V 投影中的额外输出列。核对所有输入行、较早提交的所有输出列和当期共享输出列的逐元素一致性。原逐轮复用使用已有的同定义开关。三个方案都在每阶段测全部 8 个任务。
- 同一组同一阶段使用开启分减关闭分。并列当前任务、旧项等权均值、MeetingBank 的逐阶段得分与首步 EOS 题数。逐题统计两侧都首步停止、只在开启侧首步停止、只在关闭侧首步停止和都未首步停止。得分贡献的分母固定为 256。逐阶段的合计只分解原轨迹真实发生的变化，不把逐次恢复的关闭版本视作另一条训练轨迹。
- 每个补充方案单独评 13,464 个题次。使用原生 vLLM 驱动，第一阶段要求与原始输出逐题一致。在第 2 到第 8 阶段需要逐项核对同一阶段的原始权重、关闭后权重、有效 Q/V、开发题、打分与停止原因。关闭系数只由提交次序决定。解码结果和 SwanLab 指标单独保存，不进入主结果表或模型选择。

按上述去补齐根目录执行。下面的两条 GPU 命令可以并行，两个方案也可在不同的空卡上并行。所有分段评测完成后再归档。

```bash
run=experiments/depth_reuse/run.sh
export DEPTH_REUSE_ROOT="${LOOPLORA_DATA:-/data0/ziyi/looplora}/depth-reuse-ouro-packed-101"
probe=last-call-off   # 另一组使用 orthogonal-off
bash "$run" cpu stop_probe "$probe" prepare
bash "$run" 0 evaluate ouro-trace "$probe" --stages 1 2 3 4
bash "$run" 1 evaluate ouro-trace "$probe" --stages 5 6 7 8
bash "$run" cpu stop_probe "$probe" archive
bash "$run" cpu score_tracking trace "$probe"
bash "$run" cpu score_tracking trace "$probe" --verify
```

主评和三条开关的[同阶段配对报告](report/trace/switches.md)单独列出，两项新评测也分别核验 SwanLab 的 8 个阶段、19 个指标和 133 个标量。执行 `python -m experiments.depth_reuse.report --complete --supplements --check` 可以检查两套主结果和补充诊断是否齐全。该命令只使用仓库内的脱敏归档。图的复算命令沿用上文。

## 本机训练存档

所有用于评测的阶段权重仍在对应的 `DEPTH_REUSE_ROOT` 下。为了腾出数据盘空间，七条完成训练的轨迹把各自的上一份历史统计和倒数第二份优化器恢复文件转存至 `$HOME/.cache/looplora/depth-reuse-rollovers`。目录按训练根目录名、模型与基准、预算、方法分层，保留 `checksum.sha256`。共 14 个张量文件，14,067,217,078 字节，转存后再次逐文件核对 SHA-256。各组的最后恢复点与阶段权重均留在原处。

| 训练 | 组别 | 转存的文件 |
| --- | --- | --- |
| CRG 原生 | ours、pooled、tied、projected | `moments-8.pt` 和 `restart-015600.pt` |
| TRACE 去补齐 | ours、pooled、tied | `moments-6.pt` 和 `restart-016000.pt` |

重算论文表格和检查评测用的阶段权重不依赖这批恢复文件。

本机另执行以下命令，对比各组 256k 阶段权重、逐格元数据和原始生成文件的 SHA-256，并重算每条生成的 ID 对齐、token 数和长度停止标记。

```bash
python -m experiments.depth_reuse.verify --local-files "${LOOPLORA_DATA:-/data0/ziyi/looplora}"
```

| 本机 256k 目录 | 权重文件 | 评分格 | 生成题次 |
| --- | ---: | ---: | ---: |
| CRG 原生 | 90 | 900 | 230,400 |
| TRACE 去补齐 | 105 | 840 | 176,715 |
| TRACE 原生 | 25 | 200 | 42,075 |

共核对 220 个阶段文件、1,940 格、449,190 题次。该口径包含本地归档的关闭版本和响应上限缩放，不含使用其他目录归档的 CRG 历史参照、16 种轮次开关及独立跨卡复评。与两套主比较的 277,691 题次存在重叠。

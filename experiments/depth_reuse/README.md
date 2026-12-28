# Ouro 的逐轮历史子空间复用实验

[方法与局部最优性](../../docs/studies/depth-reuse/method.md) · [逐题动机](../../docs/studies/long-training-retention/headroom.md) · [实现计划](../../docs/superpowers/plans/2026-12-28-depth-reuse.md)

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

## Forecast

[实测报告、逐次切换与离线复算](report/forecast/README.md)

以静态 InfLoRA 学完第 $k-1$ 项时的真实模型为起点，覆盖每次切换。128 条当前训练记录用于计算方向。另取不在该项标定集中的固定训练题，当前最多 64，历史每项最多 16。历史题曾参与原轨迹训练，和本次方向标定题分离。旧任务 CE 在全部旧题的监督 token 上加权，另列每项 CE。旧题只做离线打分，不参与方向构造、训练或选模。各候选共用相同输入。先测量预测收益、受保护梯度能量、跨轮相干程度、历史分轮差异，再临时施加实际更新，测量新旧末轮 CE 的变化并还原。单位响应预算按相应投影历史输出能量的 $10^{-5}$ 和 $10^{-4}$ 两档缩放，额外记录不含岭项的响应代价。这里的预算按因子转换为 BF16 前的数值计算，实测 CE 使用 BF16 前向。对每个状态核对共享与逐轮最优值的不等式。预测与实测不一致时同时列出，完整训练仍按既定方法执行。

## 评价与判断

1. 训练结束后对每个阶段的每个任务做完整的原生 vLLM 贪心生成。分别产出 CRG 的 10×10 和 TRACE 的 8×8 矩阵。CRG 是严格 pass@1，TRACE 使用各任务既有评分器。首项没有前一阶段时不估计起点。对顺序训练报告刚学完 $A$、最终 $P$ 和全部任务等权的 $A-P$，并列旧任务均值和分项变化。混合训练只作同预算终点参照。
2. 优先验证每个基准的 ours 对同机 inflora 和现有强基线的差距，保留所有消融的正负结果。目标为最终均分超过同条件最强 CL 方法 2 个百分点、刚学完得分提高且旧项保留相近或改善。这是研发目标。不同来源的成绩不作同机配对推断。对齐评测题和提示簇计算配对区间，检查剔除最大单项贡献后的差距。
3. 首轮以两项 256k 完整实验为主。复核候选再使用 128k 和多个训练种子。单种子、单顺序的开发结果不能确立 SOTA。追加改动单独命名并列出成本，不改写首轮设定和分数。

## 复现条件

在主分支根目录运行。历史协议加载 [56da088](https://github.com/ivowang/LoopLoRA/tree/56da0881bb3b1119746452cff5ddea658d1acd22) 的冻结代码与数据日程，使用[同机训练环境](../loop_adam/run.sh)。默认大文件放数据盘 `depth-reuse-ouro-101/<tag>/<budget>/<arm>`。执行 `bash experiments/depth_reuse/run.sh 0 train ouro-trace ours`，训练结束后将 `train` 替换成 `evaluate`。已有完整 inflora 阶段后，执行 `bash experiments/depth_reuse/run.sh 0 forecast ouro-trace`。CRG 把标签替换成 `ouro-crg`。不同任务共享相同历史统计规则，不针对任务决定可用方向数、步长或推理路径。

## TRACE 去补齐实验及原生计算复核

2026-12-28，在 TRACE 的三个原生运行均处于首任务、尚无新分支或开发分数时，因计算资源调整执行方式。每条 TRACE 轨迹包含 213,745,230 个补齐位置，去补齐后原始 token 共 129,868,592 个，移除无后继标签的末位置后共 129,612,592 个前向位置，56,953 个微批，监督 token 始终为 15,981,753 个。先用 24 个真实批次做速度测量，这些更新不进入正式模型。以下两类记录分开报告。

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

分别记录标定题的线性预测、新题的线性预测、新旧题的实测 CE 变化，以及新题上同时施加正向和反向扰动得到的中心差分。实测新题与方向标定分离。新题梯度只做离线投影，方向固定后再计算。比较两个线性预测可以测量样本迁移，比较新题线性预测与实测值可以量化步长、非线性和数值精度合在一起的影响。结果只用于解释原方案。

### 实际训练后的旧输入响应

每次切换保留上个任务结束时的历史二阶矩 $\bar C_d$，在当前任务提交后，用实际输入因子 $T_d=[A; R_dU^\top]$ 和输出因子 $S=[B,C]$ 计算

$$
E_d=\operatorname{tr}((S^\top S)(T_d\bar C_d T_d^\top)).
$$

按共享、额外分支切分两个小矩阵，分别求 $E_s,E_e$ 与交叉项 $E_d-E_s-E_e$。三项在同一组历史输入、同一个实际阶段更新上计算，未加岭项。交叉项为正时，两项响应之和的能量大于各自单独能量之和。度量固定旧输入上的局部投影变化，忽略上游输入变化及下游非线性。逐题遗忘需另由 vLLM 生成结果测量。

历史矩阵在训练中滚动保存。每个新增分支的训练进程写出配置后，在相同的运行目录另启 `bash experiments/depth_reuse/run.sh cpu response ouro-crg ours --follow`，按标签和方法替换参数。该进程只读取已提交的统计量和阶段权重，校验哈希，在独立目录中记录两组小矩阵。无需访问训练题或开发题。训练进程不读取这些输出。

### 原生复核的显存调度

原生补齐版 TRACE 在第 4,584 步开始出现多微批更新。`bash experiments/depth_reuse/run.sh 1 retention ouro-trace ours` 可以从同一运行目录恢复，用原有 78,000 层位置的上限按微批决定保留多少层激活。单微批沿用原函数。每个阶段或重启后的首次拆批更新及此后每 250 次拆批更新，额外运行一次原生梯度计算，验证两种调度的 token 数、微批数、CE、裁剪前总范数、裁剪后每个参数的梯度、随机状态。全部相同后 AdamW 只更新一次。训练日志逐步记录额外脚本摘要和核验标记。该复核与八方法去补齐比较分开。额外核验只覆盖被抽查的步骤。

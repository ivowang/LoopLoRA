# 历史冲突下的分轮校正 · 独立版

[方法和局部推导](../../docs/studies/long-training-retention/research-plan.md#4候选机制与可证伪的预测) · [历史结果](../long_training_retention/report/overview.md) · [完整逐任务表和校正诊断](report/README.md) · [交互图](report/trajectories.html)

2026-12-25 开始验证独立版本，2026-12-26 停止后续实验。本轮未训练 SD-LoRA、InfLoRA 等组合版本。Ours 指这一候选，旧实验表头保留当时的方法标识。这里测种子 101 的长程顺序训练，使用动机实验的开发集。与种子 11、原始测试集的表 1 分开。

## 归档范围

完成训练、全阶段 vLLM 评测和原生解码复核的三组均为 64k。逐任务矩阵见 [Ouro TRACE](report/ouro-trace-64k.md)、[Ouro CRG](report/ouro-crg-64k.md) 和 [Inkling CRG](report/inkling-crg-64k.md)。以下四组在训练中途停止，SwanLab 状态均已核实为 `ABORTED`。步数包含首任务。最后记录步可能晚于可恢复断点，恢复时以断点为准。

| 已停止的任务流 | 预算 | 最后记录步 / 计划步数 | 已保存断点 | 完整阶段数 |
| --- | ---: | ---: | ---: | ---: |
| Inkling TRACE | 64k | 3,620 / 4,053 | 3,500 | 7 / 8 |
| Ouro TRACE | 128k | 3,359 / 8,092 | 3,250 | 2 / 8 |
| Ouro TRACE | 256k | 11,060 / 16,163 | 11,000 | 4 / 8 |
| Ouro CRG | 256k | 12,441 / 16,000 | 12,250 | 7 / 10 |

Ouro CRG 128k 只保存了共享首任务的第 800 步前缀，未启动后续训练。中途停止的轨迹、单独的对照权重和首任务前缀均不计入终点比较。本轮没有独立版跨预算的实测分差。

## 数据、训练和计算安排

数据和训练代码复用 [动机实验版本 56da088](https://github.com/ivowang/LoopLoRA/tree/56da0881bb3b1119746452cff5ddea658d1acd22/experiments/inflora_scaling)。固定随机种子 101，按训练池比例分配 TRACE Order 1，按十分之一分配 CRG。预算按每一次参与监督的样本暴露计，重复出现也计数。64k 相当于 TRACE 训练池约 9.08 遍、CRG 4 遍。训练和标定不读取开发题答案，生成时用同一套权重，未使用任务 ID 或提示路由。

| 首批任务流 | 原生轮数 | 训练池 | 开发题 | 64k 更新 | 64k 微批 | 64k 监督 token | 单次前向的行数 / 补齐 token 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro CRG | 4 | 16,000 | 2,560 | 4,000 | 4,000 | 1,154,196 | 17 / 8,192 |
| Ouro TRACE | 4 | 7,047 | 1,683 | 4,053 | 9,055 | 3,993,458 | 16 / 8,192 |
| Inkling CRG | 3 | 16,000 | 2,560 | 4,000 | 6,847 | 1,146,040 | 16 / 2,080 |
| Inkling TRACE | 3 | 7,047 | 1,683 | 4,053 | 23,653 | 3,721,640 | 8 / 2,080 |

下表保留 Ouro 扩展预算的原计划，沿用 64k 超参数和判分方式。完成情况见上方归档范围。

| 扩展任务流 | 总暴露 | 优化器更新 | 微批 | 监督 token | 约合训练池遍数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ouro CRG | 128,000 | 8,000 | 8,000 | 2,308,392 | 8 |
| Ouro CRG | 256,000 | 16,000 | 16,000 | 4,616,784 | 16 |
| Ouro TRACE | 128,000 | 8,092 | 18,112 | 7,987,981 | 18.16 |
| Ouro TRACE | 256,000 | 16,163 | 36,224 | 15,981,753 | 36.33 |

- 增大预算会重复使用同一训练池。每种预算均从冻结底座开始，训练数据按各阶段的原始 ID 及微批次序输入。第一阶段在各预算共享完全相同的开头，先逐批验证相等，再按不同截点保存各自的权重、AdamW 和 RNG 状态。后续任务从各自的第一阶段末端继续。64k 的任务流终点不会作为 128k 的训练起点。
- 使用分支中串行普通 LoRA 的优化器口径。单套 Q/V 因子，秩 8，单位缩放，FP32 更新，BF16 模型。末轮 CE 除以有效批的答案 token 总数（含 EOS）。AdamW 全程连续，学习率 0.0003，无权重衰减，只有共享因子的梯度参与范数裁剪 1。任务边界用于写入本段训练统计。InfLoRA 的任务内独立优化器和 0.0005 学习率保留在对照侧。
- 复用的依赖清单中有一份原始 InfLoRA 配方，仅用于检查数据和微批规格。实际优化器由共享 LoRA 的初始化入口构造，并逐阶段核对步数。跨运行环境和显卡不假设训练权重逐位相同。

## 校正机制

1. 首段直接执行原生 LoRA。对每个非末阶段，在该任务的实际训练顺序中取前 128 道不同训练题，连续分成四组，每组 32 题。只在末轮参考前缀下选唯一首选为目标 token 的位置，记录并排除最高分并列的位置。每题先平均选中位置的目标与次选 logit 差，再平均有覆盖的题。报告含 EOS、只命中 EOS 和未覆盖的情况。无覆盖的组不建行。
2. 每组保留共享参数和逐轮系数的有符号梯度。共享历史梯度存 FP32，另缓存 FP64 副本计算内积。逐轮梯度去除同一分量在各轮的均值。不开启旧数据回放，退出后不再前向旧训练题。按任务保留四行可以避免不同任务的正负梯度被直接平均掉，组内仍可相互抵消。
3. 使用单位步长度量。令 $p$ 为共享参数总数，$q$ 为显式存储的全部系数个数（含均值约束），$\eta=0.0003$。在首次有效标定时固定
   $\rho=\max\{\operatorname{median}_j(\|\Pi H_j\|^2/\|G_j\|^2),\eta^2p/(0.1^2 q)\}$。
   第二项令参考半径 $\eta\sqrt p$ 全部分给系数时，其 RMS 变动最多为 0.1。实际半径取原生 AdamW 该步在参数空间的位移范数。没有另行裁剪校正量。
4. 每步先取未经裁剪的 CE 梯度，再让 AdamW 对共享参数提出一步，更新一次优化器状态。任一旧行的累计正余量不能覆盖拟议下降时，用两次带球约束的线性优化分别求出共享解和分轮解。两次都约束全部旧行。第二次的校正方向限于冲突行的中心化深度梯度张成的空间。用 FP64 小矩阵求解，在数值平局时优先较小的校正量。实际落盘精度下的位移进入累计余量，按历史行创建时与现在的参数内积差逐阶段独立复核。
5. 记录冲突数、有效深度方向数、两个局部收益、实际步长、逐行预测误差、校正幅度和计时。校正计时包括提议后的同步、历史内积及求解。局部保证只针对冻结的线性摘要。旧题真实保留以逐题重新生成为准。

## 验收与比较

- 初始检查逐项验证协议、依赖和模型。每条轨迹启动校正前另取丢弃的同权重副本，对比关闭历史时原生 LoRA 和带零系数版本的一步结果，要求优化器、共享权重和随机状态一致。非零系数下每个 Q/V 应按顺序前向、逆序重算。Ouro 另关闭全部循环层的重算，Inkling 只关闭第 7 层（从 0 计）三个调用的重算，以免保留全部解压专家权重。比较两种执行的全部共享及分轮梯度，相对误差上限为 0.0001。带历史的下一步再做一次独立恢复和重放。预检结束从原始首段恢复。
- 每阶段保留独立推理权重。用 vLLM 做逐阶段全任务评测，另按动机实验原生解码器在相同开发集上核对即时和最终成绩。不同解码器、不同 GPU 的测量分列。主分析报告同任务刚学完的分数 $A_i$、最终分数 $P_i$ 和净损失 $A_i-P_i$，另报从进入前 $U_i$ 到刚学完的变化、逐题下降与上升。末任务没有后继训练。分别列出全部任务与旧任务口径。
- 同样的原始 LoRA 和只使用共享约束的版本是机制对照。先测独立 Ours，在有完整同预算实测时才列增量。未进行任务内选峰或多种子确认。分差还受到题型、训练顺序和跨设备计算的影响。

## 复现

使用同一个跟踪分支的独立导出目录，勿切换主工作树。运行时主仓库位于导出目录前，提供新训练器和完全相同的底座代码。参考[长程测量](../long_training_retention/README.md#准备原版依赖)准备 REP_DATA、E1_INPUT_ROOT、REP_CACHE、LOOPLORA_OURO_SNAPSHOT 和 INKLING_SNAPSHOT。使用 PyTorch 2.14.0+cu130，Ouro 的 Transformers 4.57.6、huggingface-hub 0.36.2、safetensors 0.7.0，Inkling 的 Transformers 5.25.1、huggingface-hub 2.6.0、safetensors 0.8.0。程序检查对应上游包版本和模型文件。

```bash
export LOOP_CORRECTION_ROOT=/path/to/new-study
export SOURCE="$LOOP_CORRECTION_ROOT/source"
mkdir -p "$SOURCE"
git archive 56da0881bb3b1119746452cff5ddea658d1acd22 experiments docs/studies looplora | tar -x -C "$SOURCE"
export PYTHONPATH="$PWD:$SOURCE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m experiments.loop_correction.prefix ouro-crg 64000 128000 256000
python -m experiments.loop_correction.train ouro-crg 64000
```

其他组名为 ouro-trace、inkling-crg、inkling-trace。常规训练每个进程分配 GPU 0–3 中的一张。长序列微批并行另指定一张同型号 GPU。训练器按已提交的最近断点恢复，发生中断时按校验过的优化器状态重建步日志。大文件写在数据盘。等量共享对照用 `--mode shared`，普通顺序 LoRA 用 `--mode plain`。二者保留同一标定和记录口径，普通版本只跟踪不限制。

### 生成、复核与日志

Inkling 生成时沿用[主评测环境](../inkling-mini-trace-crg-seed11/README.md#复现)的 CUDA 13、FlashInfer 与离线权重设置。Ouro 和 Inkling 的 vLLM 配置均为 128 条并发、每轮调度最多 8,192 个 token。显存比例分别为 0.65 和 0.85。

在 `$LOOP_CORRECTION_ROOT/controls` 中按原路径放置动机实验的终点权重。InfLoRA、多深度 Fisher 的文件名与 SHA 由 [Run.reference](../long_training_retention/catalog.py) 给出，分阶段取不可变的历史分支前缀。Mixed 只取终点，文件名与 SHA 由 [mixed_checkpoint](deploy.py) 查表。所有对照均有相同开发集、预算和训练任务内样本顺序。起始分由原始底座或上一阶段权重测得，末任务的即时分和终点分只生成一次。

vLLM 采用 TP1、eager、禁用前缀复用，Ouro 用 0.18.0，Inkling 用 0.35.0。各题先按生成长度上限预留上下文，再以原题序整项贪心生成。每次注意力调用前，按物理轮次切换预合并的权重。Q/V 用 FP32 计算增量并加回原权重，最后转一次 BF16。原生解码沿用分支 56da088 的分组、缓存和同样的 Q/V 合并。所有生成结果留存原始 token、停止原因、文本、逐项分数和权重摘要。代码还检查 vLLM 各层调用顺序、题目与提示 token、EOS 和长度规则。两个后端不同的计算内核、分组和缓存可能产生不同文本。

```bash
# 训练环境以外的独立 SwanLab 进程，仅上传已提交的标量。
python -m experiments.loop_correction.tracking ouro-crg 64000
python -m experiments.loop_correction.tracking ouro-crg 64000 --verify

# 使用各底座的 vLLM 环境，保留 PWD 和导出目录的 PYTHONPATH。
export LOOPLORA_INKLING_SNAPSHOT="$INKLING_SNAPSHOT"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_FLOAT32_MATMUL_PRECISION=highest
python -m experiments.loop_correction.evaluate ouro-crg vllm \
    base/64000 mixed/64000 ours/64000 inflora/64000 fisher/64000 --panels study

# 切回各底座的原生训练环境。
python -m experiments.loop_correction.evaluate ouro-crg native ours/64000 --panels readouts
```

`study` 为独立候选生成完整的阶段 × 任务矩阵，为顺序对照生成入场、即时和最终分，为 Mixed 生成终点分，另含底座对第一项的入场分。可用 `--ready` 提前测候选已提交的权重，或 `--stages 1 2` 指定阶段。全流结束后再执行，不指定这两项限制。已有输出会校验来源与内容，通过后复用。SwanLab 项目为私有的 `loora`，每 10 步、各任务首末步记录训练量和校正统计。云端完成后按每个标量的步号、数量及值核对。

### 显存设置

Ouro 的 `--retain` 值记作 $R$。若单个微批有 $L$ 个补齐后的 token，则在四轮均保留前 $\min(24,\lfloor R/L\rfloor)$ 个循环块的激活，剩余块使用原生重算。保留范围在每个微批后还原。每个启用该选项的新阶段的第一批在同一权重和随机状态下分别用原生重算及保留激活反传，要求 CE 和所有共享、逐轮梯度逐位相同，优化器只更新一次。标定与原始首段仍使用完整重算。Inkling 使用原生训练内存安排。Ouro CRG 64k 训练器为 [a36b547](https://github.com/ivowang/LoopLoRA/tree/a36b547/experiments/loop_correction)，未启用激活保留。Ouro TRACE 64k 取 $R=53248$。Ouro 128k 和 256k 的 CRG 取 $R=60000$，TRACE 取 $R=65536$。每次训练的代码、批次和配置摘要保存在该次轨迹中，断点续跑使用对应版本和相同参数。

### 长序列微批并行

正式配方可在已提交的 TRACE 断点之间使用 `ordered`。它与 `train` 共用断点和步日志，要求原训练进程已经释放锁。主卡保留优化器和历史。若原批拆成 $m$ 个微批，主卡计算前 $\lceil m/2\rceil$ 个，第二张卡读取本步相同的共享因子和分轮系数，逐个计算剩余微批。每个微批的损失都除以完整有效批的监督 token 数。主卡按原顺序逐次加回各个 FP32 梯度，随后只做一次梯度裁剪、AdamW 提议和校正。第二张卡不独立提交参数，不参与任务边界标定。

每次切换执行方式的首步、每个新任务的首步和每个 250 的整数倍步号先以原生单卡重算，核对整个有效批 CE 和全部共享、分轮梯度的位表示，核对通过才更新参数。若抽查步只有一个微批，再核对后续首个多微批更新。两个进程都检查前后随机状态。日志中的 `ordered_sha` 标记并行程序版本。离线复核检查区间、两张卡的编号、分配的微批数、抽查步和代码摘要。比较针对抽查步，不外推到未重算的步骤。以下为两卡从已提交断点恢复的示例。使用 Ouro 时沿用原断点的 `--retain` 值。

```bash
CUDA_VISIBLE_DEVICES=3 python -m experiments.loop_correction.ordered inkling-trace 64000 --peer-gpu 0
```

### 冻结历史摘要的离线检查

单独读取已写入的阶段权重和原标定训练片。旧任务结束后，正式训练器不再前向这组题。诊断进程独立于优化器，在相同参考前缀、相同位置、同样分组下还原原始标定间隔和覆盖数。再用下一阶段和整条任务流结束后的权重测量。对进入统计的每个位置，另记当前仍严格胜出的比例，分别计入或排除 EOS。所有结果只用于分析。

以任务 $i$ 的退出权重为参照，在后续阶段 $k$ 比较三种组均值变化。

1. 训练中累计的一阶预测 $b_j$。
2. 固定退出时选中的竞争 token，代入后续权重重新计算间隔变化 $\Delta m_j^{\rm fixed}$。
3. 在当前权重重新搜索最高分的非目标 token，计算 $\Delta m_j^{\rm max}$。

第一项减第二项是固定竞争者的线性化误差。第二项减第三项非负，是更强竞争者出现造成的差值。两项合计为一阶预测相对实测的偏差。采用每题内所选位置等权、有覆盖的题等权、各有效组等权。开发集由模型自由生成，逐题比较失分和得分，不按标定位置筛选。

[逐约束复核](report/constraint-signs.csv)直接按训练时约束的粒度统计。对每个非空组，比较尚未四舍五入的量。先取 $b_j\ge 0$ 的行，再看其中有多少 $\Delta m_j^{\rm max}<0$。这部分按 $\Delta m_j^{\rm fixed}<0$ 与 $\Delta m_j^{\rm fixed}\ge 0$ 分开。前者允许同时有更强的竞争者出现，后者需要重选竞争者才会发生符号变化。两种情形均指组平均间隔，和单个 token 是否失去领先、评测整题是否失分是不同的观测。各时间点按行计数，不将两个时点相加。该统计是首组结果后的离线检查。

```bash
python -m experiments.loop_correction.margins ouro-crg 64000
# 指定一个已经完成的切换
python -m experiments.loop_correction.margins ouro-crg 64000 --origins 1 --at 2
```

### 普通顺序 LoRA 对照

动机分支在本实验启动后提交了 [Ouro × CRG 的普通顺序 LoRA 训练记录](https://github.com/ivowang/LoopLoRA/tree/fc158a51d1364273f0a0faccd333750cfe97514c/experiments/inflora_scaling/plain)。这项补充比较使用另一台训练机上对应的十个阶段权重。Git 仓库存放记录和摘要，重跑生成需要另外取得参数文件。按原文件名将权重置于 `$LOOP_CORRECTION_ROOT/controls/inflora-20261222/sequential_lora/ouro-crg/<预算>/models/<六位步号>.pt`。每个文件都按相应记录中的 SHA-256 校验。仓库需有该提交，可单独抓取原分支，无需切换工作树。

主评测和训练数值归档完成后，在原生环境核验训练批次、种子、学习率、初始化和任务切换，再在 Ouro 的 vLLM 环境重测 10 × 10 个单元。复用 `plain` 的单组 Q/V 因子格式，四轮系数全部为零。文件夹 `eval/vllm-published` 与本机的权重和推理结果分开。每个阶段都用相同的 vLLM 版本、贪心调度、提示与长度上限，导出时重新按题判分。训练设备和运行环境可能不同，报告首批 CE 和首段因子是否逐位相同，不将跨环境分差仅归因于校正步骤。

```bash
python -m experiments.loop_correction.serial_reference ouro-crg verify 64000
# 切换到 Ouro vLLM 环境
python -m experiments.loop_correction.serial_reference ouro-crg vllm 64000
# 切回原生环境
CUDA_VISIBLE_DEVICES="" python -m experiments.loop_correction.serial_reference ouro-crg export 64000
```

64k 和 128k 使用默认提交。256k 的记录发表于[后续提交](https://github.com/ivowang/LoopLoRA/tree/fdb5608c06c7df1f9aae802112f68bac8fab227a/experiments/inflora_scaling/plain)，将预算改为 256000 并在三条命令后使用 `--revision fdb5608c06c7df1f9aae802112f68bac8fab227a`。导出的 `serial.json.gz` 包含逐题数值和来源信息。离线报告按相同题序合并两套数据，额外给出逐项的即时分、终点分、净遗忘及配对分差。

### 从逐题数值重建结果

使用与原生训练一致的环境，令两个 Inkling 路径变量指向同一快照。下面第一步复算已完成的训练轨迹和主生成结果。第二步要求原生 A、P 及相邻阶段和终点的标定间隔均已完成。若仅有其中一项，只给相应的 `--sections`。仓库保留数值分数、重复提示的组序号、输出 token 序列摘要、模型和推理实现摘要、标定组统计及逐步日志。原始提示、回答文本、参数和优化器留在本地。

```bash
export CUDA_VISIBLE_DEVICES=""
export LOOPLORA_INKLING_SNAPSHOT="$INKLING_SNAPSHOT"
python -m experiments.loop_correction.archive ouro-crg 64000 --sections train vllm
python -m experiments.loop_correction.archive ouro-crg 64000 --sections native margins
# 在 tracking --verify 完成后保存已核验的公用指标字段与私有项目的运行链接。
python -m experiments.loop_correction.archive ouro-crg 64000 --sections cloud
# 仅依赖主仓库和随附数值归档，无需模型、训练文件或 GPU。
OPENBLAS_NUM_THREADS=1 python -m experiments.loop_correction.report
# 同步更新论文第 4.16 节的标记区域
OPENBLAS_NUM_THREADS=1 python -m experiments.loop_correction.report --paper paper.md
```

训练核对从首批和最新断点读取逐步记录及样本顺序，并用末端的 $G,H$ 和各阶段实际因子在 CPU 复算 $b$。每行分解为 $G_j(\theta-\theta_j)$ 与 $H_j(c-c_j)$。间隔组通过标定 ID、退出权重、后续权重、覆盖统计和余量行号与同一轨迹对应。评测核对要求整组提示及任务顺序一致，按各项原始判分器逐题复算。原生与 vLLM 同阶段的实际 Q/V、提示 token 摘要、题号和长度上限必须一致。训练中的离线检查可用 `--partial --sections train`，此模式不写结果归档。

`metrics.py` 汇总时先取同一任务所有题的均值，再对任务平均。净遗忘使用刚学完减终点。旧任务口径排除末项。二值任务另计两种方法刚学完时共同答对题的失答数。区间在任务内给相同规范化提示的题统一分组，重复抽组 4,000 次，每个重采样中的所有列使用同一行索引。只反映给定权重和任务序的题目变化。

每条顺序训练轨迹还按有效批统计校正触发的时机。训练行号在当前任务内第一次出现时计为新样本。只要一个批含有新样本，就计入有新样本的更新，整批训练行号此前均出现过的更新单列。分组在优化器更新层面完成，与用于显存拆分的微批无关。首段没有历史约束，不计入总触发比例。逐任务结果页给出两类更新的触发步数、总步数和本段最后一次触发位置。离线交互图 `report/trajectories.html` 中可切换组别和对照，逐任务核对成绩曲线与标定间隔。

对分轮校正，`transitions.csv` 记录每训练完一项时所有旧任务逐题下降与上升的幅度。每项的相邻净下降之和须等于刚学完减终点。`endpoint-loss.csv` 对三个顺序训练方法都记录这一终点差。CRG 的对转错按判分器的格式标志分为无法解析和可解析但答错两类。不同题型有各自的有效规则，例如矩阵必须有正确的行列数。格式无效也可能伴随计算错误。另统计被生成上限截断的数量，与前两类可以重叠。TRACE 的连续指标保留逐题实数分差。

### 大预算的分差与步长统计

在首批 64k 结果归档后增加两项离线分析。两项都只读取现有的标量和评测记录，不改变训练或选模。

- 同底座同基准，以各方法的 64k 为参照。核对题目 ID、提示 token、长度上限、解码器及设备型号。记任务数为 $T$、大预算减参照的分差为 $\Delta$，则 $\Delta P=\Delta A-(T-1)\Delta F_{\rm old}/T$。逐任务的即时项为 $\Delta A_i/T$，保留项为 $-\Delta F_i/T$，总和等于终点均分变化。另列 $\Delta(P-M)$，其中 $M$ 为 Mixed 在相应预算下的终点。具有配对预算时，输出文件为 `scale-deltas.csv` 和 `scale-tasks.csv`。
- 上述按步数统计的触发率给每次更新相同权重。另用每步实际写入的长度 $l_t=(\|\Delta\theta_t\|^2+\rho\|\Delta c_t\|^2)^{1/2}$ 加权，计算触发、全为重复和重复且未触发的更新各占多少。日志中 $l_t$ 为提议半径乘以实际半径利用率。取 $\rho\sum_t\|\Delta c_t\|^2/\sum_t l_t^2$ 计算轮次系数在总步长平方和中的占比。步长统计均排除没有历史的首段，按所有更新的分子分母分别求和。见[分组汇总](report/step-usage.csv)和[分阶段记录](report/step-lengths.csv)。步长累加允许往返，不能当作终点权重位移，也不能据此推断某类更新造成了遗忘。

### TRACE 的标签选择与停止

在 Ouro 64k 上观察到两项整串准确率降为零后，增加以下事后诊断。对所有已测 TRACE 预算和底座，核对 C-STANCE、FOMC 的完整原始输出和逐个生成 token。两个任务的标准答案均为单个大写字母 A、B 或 C，分别按底座 tokenizer 编码，要求每个字母恰好一个 token 且彼此不同。

1. 保留原始整串准确率。另计首个生成 token 等于答案的题数，分母为整项所有开发题。无需二次推理，不去除前导空白，不寻找后文中的答案。
2. 对任一合法标签，后一个 token 为 EOS 时记为立即停止。将刚学完时整串答对、终点整串答错的题分为三组，即首个 token 正确但继续输出、首个 token 为其他标签、首个 token 不属于这三个标签。首位正确无法说明后续解释正确。
3. 在即时和最终两个时点，分别将这两项替换成首个 token 准确率，另外六项沿用原始判分。第二次敏感性检查另对 NumGLUE-cm 和 NumGLUE-ds 去除回答首尾空白后整串匹配。该步骤源于对同一轨迹数值题的事后复核。两次均重算八任务等权均分和七个旧任务的净遗忘。正式主表始终使用原始输出。

原生环境下的 `archive --sections vllm` 从相同批次生成记录计算这些标记。离线报告生成 [逐格计数](report/label-cells.csv) 和 [均分敏感性](report/label-sensitivity.csv)。主比较、敏感性检查均按原定阶段取值。

在下方的推理干预导出后，运行 `python -m experiments.loop_correction.archive ouro-trace 64000 --sections formats`，或替换为对应的 TRACE 组别和预算。该命令重新核验原样复测和置零的权重、提示、回答和原分数，再在同一批回答上实施四项检查。[逐项计数](report/format-intervention.csv) 和 [总分差](report/format-means.csv) 均按复测减置零的方向比较。两项敏感性检查均使用已有回答，无法说明模型在不同提示或约束解码下的成绩。

### 保持共享因子不变的推理干预

直接测量当前的轮次系数对部署结果的贡献。先在独立进程中以相同 vLLM 版本、请求顺序、队列、生成长度和权重重放完整阶段。随后只将系数置零，以同一批输入重新生成。报告初次与重放的改分数，以及重放与置零的逐题差。这个对照保留了训练中已写入共享因子的所有变化，不能用于估计从第一步就禁用校正的训练结果。相对幅度用 FP64 低秩 Gram 矩阵计算，为合入底座前的下列比值。

$$
\left(\frac{\sum_{\ell,d}\|B_\ell\operatorname{diag}(c_{\ell,d})A_\ell\|_F^2}
{D\sum_{\ell}\|B_\ell A_\ell\|_F^2}\right)^{1/2}.
$$

在 vLLM 环境运行第一条，原生环境可用第二条离线重算。默认使用训练终点。两条命令同时加 `--stage 2` 可检查第二阶段全部任务，包括尚未训练的任务。

```bash
python -m experiments.loop_correction.intervention ouro-crg 64000
CUDA_VISIBLE_DEVICES="" python -m experiments.loop_correction.intervention ouro-crg 64000 --export
```

### CRG 64k 的中间阶段复测

观察到该组 `binary_matrix` 的相邻阶段变化后，增加两项 CRG 矩阵题的事后分组。对所有预算和模型，先把输入矩阵本身交给原判分器，按原样输出是否正确划分题集。在需要改变矩阵的固定题集上，记录刚学完与最终答对数、最终回答仍为原矩阵的题数、无效输出数。原样输出只比较解析后的矩阵元素。另在刚学完答对的子集上，把失答题分解为原样输出、无效、有效的其他错误。两种分母分列于 `matrix-operations.csv`。分组和复测均不参与优化、模型选择和原始成绩计算。

Ouro 的第 2 阶段做过一次分轮系数置零检查。看到第 3 项 `binary_matrix` 在第 4 阶段的分差后，再对 Ouro 的第 3、4 阶段各做一次独立推理干预。两个底座都用原生解码器补测第 4 阶段的第 3 项。该额外单元格写入 `probes.csv`，不进入原生 A、P 均值。各命令使用上面对应的推理环境。

```bash
for stage in 2 3 4; do
    python -m experiments.loop_correction.intervention ouro-crg 64000 --stage "$stage"
done
# 切回 Ouro 原生环境
for stage in 2 3 4; do
    CUDA_VISIBLE_DEVICES="" python -m experiments.loop_correction.intervention ouro-crg 64000 --stage "$stage" --export
done
# 对每个底座使用对应的原生环境，将 tag 分别设置为 ouro-crg 和 inkling-crg
tag=ouro-crg
python -m experiments.loop_correction.evaluate "$tag" native ours/64000 --panels matrix --stages 4 --tasks 3
CUDA_VISIBLE_DEVICES="" python -m experiments.loop_correction.archive "$tag" 64000 --sections native --native-pair 4 3
```

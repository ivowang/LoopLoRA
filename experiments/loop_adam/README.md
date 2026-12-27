# 跨轮调整 Adam 方向 · Ouro × CRG 256k

[方法推导](../../docs/superpowers/specs/2026-12-27-loop-optimizer-design.md) · [原始几何观察](../lgr/report/geometry.md) · [历史成绩与预算](../lgr/report/README.md) · [实施与检查](../../docs/superpowers/plans/2026-12-27-loop-adam.md)

## 预先固定的比较

首要问题是同一宿主下跨轮优化器相对原生 Adam 的即时学习和旧题保留。第二个问题是加入历史响应后，按轮重组自身有多少贡献。2026-12-27 在运行前固定以下方案。所有组各自沿完整顺序流训练。历史机器上的分数单独列出，不充当本机的配对参照。

| 优化方式 | 顺序 LoRA | InfLoRA | 方向和历史信息 |
|---|---|---|---|
| 原生 AdamW | lora-adam | inflora-adam | 原始更新，权重衰减为零 |
| 跨轮重组 | lora-loop | inflora-loop | 四次调用的一阶矩，保持整步长度和当前梯度内积，最小化累计响应偏差 |
| 历史响应正则 | lora-penalty | inflora-penalty | 相同历史摘要，直接把归一化响应误差加入训练目标 |
| 全空间转向 | lora-global | inflora-global | 同样的范数、内积和摘要，使用投影后的历史梯度在可动平面选方向 |
| 按样本分组 | lora-sample | inflora-sample | 同一批按行连续切成四组，使用全批监督 token 分母。其余规则与跨轮相同 |

两组主要对比优先。三个机制对照用于检查历史信息和候选空间的作用。训练时允许使用任务边界，推理时所有组使用原生网络和已合并的 Q/V，无任务编号、路由或额外缓存。当前范围限于上述两种宿主。

### 配对要求

- Ouro-1.4B，原生 4 次调用，48 个 Q/V 投影，监督只有末轮答案 token 交叉熵，包含 EOS。训练种子 101，开发集贪心 pass@1。与种子 11 的测试集分开。
- 顺序 LoRA 在十项之间保持原来的一对秩 8 因子和连续 AdamW 状态，学习率 $3\times10^{-4}$。InfLoRA 每项开始及结束使用原协议同一组 128 道训练题标定，原生 DualGPM，输入方向固定，输出因子可训练，秩至多 8，每项重置 AdamW，学习率 $5\times10^{-4}$。各组使用原有裁剪阈值 1、$\beta=(0.9,0.999)$ 和 $\epsilon=10^{-8}$。
- 沿用[锁定的底座、语料与 Motivation 训练代码](../loop_correction/README.md#复现)，固定源版本 `56da0881bb3b1119746452cff5ddea658d1acd22`。课程指纹 `959aa7c8a5c7da7ffb8fc3b8c7d5f519c4778748d0f60ad6f92f44a57c7cc7ee`。核对逐题顺序、每步批次与分词计数。每项 1,600 道题，每道重复 16 遍，1,600 次更新。每项有 1,584 批 16 题、8 批 15 题和 8 批 17 题。总计 256,000 题次、16,000 步、4,616,784 个监督 token。
- 原顺序为 `base_conversion`、`binary_alternation`、`binary_matrix`、`caesar_cipher`、`cryptarithm`、`isomorphic_strings`、`jugs`、`rotate_matrix`、`string_manipulation`、`ab`。每个阶段结束时固定末步权重，使用同一 vLLM 版本与生成上限对全部十项各 256 道开发题评分。每条完整矩阵 25,600 次生成。开发题不进入优化、选步、选峰或超参选择。
- 第一个任务无历史约束。核对同一宿主首项权重，检查原生更新、分轮梯度求和、冻结参数、激活统计、恢复及所有候选实际写入值。条件不满足时先诊断再训练。

### 选向与成本

退出前九项时各用当期 1,600 道训练题做一次无梯度统计。额外合计 14,400 题次，InfLoRA 自己的标定另计。各层按样本、轮次和有效位置取平均，统计输入二阶矩 $C$ 以及退出映射与输入的交叉矩 $H$。同一层 Q/V 输入相同才可共享 $C$。每种方法只使用自身模型产生的历史。保存 FP32 完整统计，不使用旧题回放。

跨轮和按样本的四份动量均共享原生总梯度的二阶矩。小矩阵计算与球面求解遵循[方法第 4 节](../../docs/superpowers/specs/2026-12-27-loop-optimizer-design.md#4-每步怎样求解)。全空间对照的圆由 Adam 的梯度正交分量和历史响应梯度的切向分量张成。三种方法都对实际因子复核，代理无严格改善、原生步非下降或无自由度时沿用原生步。正则对照采用 $\mathrm{CE}_4+\mathcal R/\max(\sum_\ell b_\ell,10^{-12})$，$b_\ell$ 是旧任务刚学完时的平均输出增量能量。固定无量纲系数 1，不在开发题上搜索。

### 结果应怎样读

报告每条 10 × 10 矩阵、逐项学习前 $U_i$、即时 $A_i$、终点 $P_i$、净遗忘、从对到错的题数和从错到对的题数。$A,P$ 对十项等权，$F$ 对前九项的 $A_i-P_i$ 等权，$P=A-0.9F$。同一批评测题配对重采样，按任务分层，报告 95% 区间。区间只表示给定模型与顺序下的题目不确定性。

记录每步实际更新、候选维数、可动半径、约束误差、接受和回退原因、训练与标定开销。计算代理改善时区分全部更新与接受子集。主比较分别报告 $\Delta A$、$\Delta F$、$\Delta P$。代理下降、单个任务的改善或某一检查点的优势都不能代替终点成绩。训练日志上传至 SwanLab 项目 `loora`，仓库归档用于复算的记录。大权重保留在数据盘。

## 补充诊断

在两种跨轮训练各自的第 2 至 10 项，预先指定每项完成 400、800、1,200 步后的状态。每个宿主共 27 个。保留当时的历史摘要、分轮一阶矩和原生训练状态。诊断在冻结的副本上进行，未把比较结果写回任何正式训练。重放时逐字段核对真实下一步的日志。正式训练未保存每一步的参数摘要。另存的张量摘要和候选与写入值的逐位核对均只针对重放副本。

每个训练阶段将每项已见任务的 256 道开发题作固定乱序，分为 86、85、85 题，依次配给三个状态。因此每项在一个阶段只计一次，相同状态下的不同提议共用同一份题。各阶段重复使用开发题。诊断只评价这些单步改变，不对其累积效果作外推。

1. 从相同参数和动量提出下一步 Adam、跨轮转向和不依赖分轮梯度的全空间历史梯度转向。另按[推导 第 6 节](../../docs/superpowers/specs/2026-12-27-loop-optimizer-design.md#允许任意方向的强对照)构造离 Adam 同样远的全空间候选。这项对照只在离线副本使用跨轮弦长。
2. 核对当前训练批的实测 CE。每项开发题用独立于权重的固定排列，取不同片段评估新旧任务真实 CE 和历史方向上的导数。报告有符号变化、双方改善的比例和按任务拆分。当前任务的开发题不进入摘要，旧项按任务等权。若弦长为零、梯度或可动半径退化，单列结果与分母。
3. 单独查看 InfLoRA 每阶段 $A C A^\top$ 的谱，核实可用历史信号。按当前调用分轮的候选范围受当前数据梯度和输入基共同限制。FP32 历史累计可能使理论上等于零的响应出现舍入残差，不能把一个微小正特征值直接解读为历史冲突。

[状态采集](snapshots.py) · [一步重放](transfer.py)。冻结状态用原生训练路径在给定答案上测量交叉熵。开发题先在每道题内对答案 token 平均，再对题目平均。当前训练批仍按原始监督 token 加权。损失读数使用无梯度前向，方向导数用反向传播估计。分开保存实际写入的跨轮步、回退前提议、同弦长对照和独立选择幅度的全空间对照。两个原始提议均须通过相同的下降、代理与等式检查才进入共同通过子集。开发题的生成表现另由各阶段的 vLLM 计分，不把单步损失当作 pass@1。

**补充的单步生成核对。** 在四组训练进入第三项、读取任何本轮生成结果前，另将上述单步提议按与主实验相同的 Q/V 合并顺序和 vLLM 配置部署。每条轨迹每种实际步评测 2,304 个新题次与 11,520 个旧题次，复用同一状态完全相同的参数。逐步保存提议摘要和输出指纹，检查 InfLoRA 旧分支、现有输入基和实际更新距离。这里直接测量同状态的生成变化，另外报告各方法独立训练到终点的生成结果。局部设定不包含按样本分组的一阶动量，该对照只在独立训练流比较。

### InfLoRA 旧输入上的响应

[保存状态的特征值统计](records/spectra.csv) · [计算与直接复核](spectra.py)。第 2 项的 48 个输入基各有 8 个有效方向。把各投影 $A C A^\top$ 的 384 个特征值放在一起，最小值 0.002659，中位数 0.020825，最大值 0.045476。这里先使用训练时存下的 FP32 输入矩，再转为 FP64 计算投影。中位数取中间两数的平均。该统计描述给定输入基下的旧输入能量，不能直接反映遗忘程度。

复算全部阶段执行 `bash experiments/loop_adam/run.sh cpu spectra`，可加 `--through 2` 限定到第二项。独立核验执行 `bash experiments/loop_adam/run.sh 3 spectra --verify`。对每个已提交的旧模型重读该项全部训练题，一路重建原始 FP32 输入矩并要求逐位相符，另一路先用 FP64 计算 $Ax$，直接累积其二阶矩。对每个有效基比较两条路径，报告矩阵差的最大谱范数。此项复核只读训练完成后的权重。

## 实现与预检

[原生训练入口](train.py) · [记录实际反传和标定输入](optimizer.py) · [更新规则](../../looplora/loop_adam.py) · [历史统计](../../looplora/loop_adam_history.py) · [GPU 预检](preflight.py) · [日志](tracking.py)

- 使用原生 fused AdamW 得到实际 FP32 提议，分轮反传在每次调用的参数视图上记录梯度。分轮和原生步分别计算，保留两者的舍入差，避免人为增加候选空间的维数。分轮与分样本的一阶矩只接收数据梯度。原生反向负责原始总梯度及 Adam 二阶矩。按样本分组另用四次同图向量雅可比乘法。
- 在当前参数的 Adam 提议处，候选二次项用 FP32 低秩乘积计算。可动空间、球面求解和实际有限增量复核用 FP64。只接受历史响应偏差下降且实际整步范数相对误差和梯度内积归一化误差均不超过 $10^{-5}$ 的提议。内积误差除以 $\|g\|\|s_A\|$，日志 `gain` 使用裁剪后的梯度。小于阈值的正或负误差均保留原数值。
- 预检使用独立的短轨迹，核对无历史时原生步相同、退出后 1,600 题全池统计、第二项更新、从保存状态重放、以及全课程最大填充批次。此处的接收数和误差不代表完整训练中的统计或任务成绩。

| 预检 | 无历史时原生状态逐位一致 | 断点重放逐位一致 | 首项有效位置 × 调用 | 最大相对步长误差 | 最大归一化内积误差 |
|---|---|---|---:|---:|---:|
| [LoRA 跨轮](records/preflight/lora-loop.json) | 是 | 是 | 526,380 | 1.64 × 10⁻⁹ | 9.91 × 10⁻¹⁰ |
| [InfLoRA 跨轮](records/preflight/inflora-loop.json) | 是 | 是 | 526,380 | 1.11 × 10⁻⁹ | 3.43 × 10⁻¹⁰ |

### 正式训练的共同起点

两种宿主在第一项各完成 1,600 步、25,600 题次和 122,704 个监督 token。每个宿主的 Adam 与跨轮组逐步交叉熵、梯度范数、实际位移、退出因子和保存的权重文件完全一致。[首项四份回执](records/first-task.csv)中的 native_fields_sha256 按步依次拼接每行的 `g, stage, batch, rows, micro, ce, norm, tokens, motion`，使用紧凑 JSON 的二维数组求摘要。不同宿主之间不要求权重相同。

| 配对组 | 逐步摘要前 16 位 | 第一阶段因子摘要前 16 位 | 第一阶段权重文件前 16 位 |
|---|---|---|---|
| 顺序 LoRA | c118a54f8234b9c4 | a52dd163ad34e16e | 685876f6859cfba9 |
| InfLoRA | ba6610f239bca8fc | 08f695095becf540 | 3ef2abe00cffde11 |

### 第一次任务切换

[第 2 项完整的 1,600 步统计](records/first-transition.csv)。顺序 LoRA 有 1,542 步采用跨轮提议，InfLoRA 有 1,549 步。两者分别有 58、51 步因原生一阶下降量非正而沿用原生更新，其他回退次数为零。已接受步离原生提议的距离除以原生步长，中位数分别为 0.284 和 0.404。实际写入的最大相对步长误差分别为 $5.66\times10^{-8}$ 以下和 $4.76\times10^{-8}$ 以下。上述是一步更新的数值核对，不包含生成准确率。逐步记录前 3,200 行的摘要保存在 journal 列。

### 本机原生复跑与历史记录

[原生对照核验](records/native-reference.csv) · [逐步对照程序](reference.py)。前 3,200 步，两种宿主各自的样本顺序、批大小、微批数和监督 token 数均与 Motivation 归档逐步相同。训练依赖摘要、学习率、秩、种子和 PyTorch 版本对应一致，归档中额外记录的推理合并程序摘要单列。顺序 LoRA 的初始因子摘要相同。InfLoRA 第一项 48 个输入基与历史文件逐位相同的数量为 0，哈希差异不度量子空间距离。

两种宿主在第一次更新前的初始批 CE 均为本机 4.678844、历史记录 4.689050。此时还未执行跨轮转向。该对照未分离计算环境中各因素的作用。所有优化器分差均采用本机同一宿主的重新训练结果。归档复算需要本地 Git 可读取 CSV 中的两个源提交。完整归档后运行 `python -m experiments.loop_adam.reference`。

## 复现入口

从仓库根目录运行，依赖路径见 [run.sh](run.sh)。`LOOP_ADAM_ROOT` 控制权重、重启与原始评测输出的根路径。每个训练命令占用一张物理 GPU。下列示例使用顺序 LoRA，替换 `lora` 为 `inflora` 即为另一个宿主。第一个参数设为 `cpu` 的命令不使用显卡。跟踪器从已经保存的步骤补传，可以与训练同时运行。

~~~bash
bash experiments/loop_adam/run.sh 0 train lora adam
bash experiments/loop_adam/run.sh 2 preflight lora loop
bash experiments/loop_adam/run.sh 2 train lora loop
bash experiments/loop_adam/run.sh cpu tracking lora-loop
bash experiments/loop_adam/run.sh cpu tracking lora-loop --verify
~~~

在跨轮训练开始后、第 2 项第 400 步前，同步运行 `bash experiments/loop_adam/run.sh cpu snapshots lora-loop` 保存局部诊断状态。训练目录只滚动保留两个用于重启的最近保存点。主结果的评测只需要各阶段已提交权重。三个额外训练模式为 `global`、`sample` 和 `penalty`。

采集全部状态后执行 `bash experiments/loop_adam/run.sh 2 transfer lora-loop`。InfLoRA 同理。只核对首个状态时在末尾添加 `--only 2000`。该状态对应第 2 项的第 401 步。每个状态的下一个训练批、已见开发题分片与候选读数均单独存盘。

每组训练完成后从 GPU 0–3 中任选空闲卡评测。下例展示一个宿主的一对主比较和公共冻结底座。其他宿主与对照的调用方式一致。每条训练流完成日志传输及云端读回后再作完整归档。审计程序会复查全部批次、权重指纹、提示与逐题生成。完整解码指纹固定为旧 LGR 所用的 `7a5f47be70cbdf05b3039e434603d0516e449c808efbb1bae51ddbc22fdec914`。

~~~bash
bash experiments/loop_adam/run.sh 0 evaluate base lora-adam lora-loop
bash experiments/loop_adam/run.sh cpu audit base lora-adam lora-loop
~~~

全部记录就绪后，在仓库根目录执行 `python -m experiments.loop_adam.report` 从已归档的无文本记录重建总表、矩阵与配对区间。只复算两个宿主的主比较可加 `--primary --out /tmp/loop-adam-primary`。报告脚本只需 Python 与 NumPy。

两个跨轮组都完成训练归档和一步重放后，执行 `bash experiments/loop_adam/run.sh cpu transfer_report --ingest` 逐份核对冻结状态、下一步日志和开发题分片。只使用仓库内的记录复算时执行 `python -m experiments.loop_adam.transfer_report`。每个状态先对旧任务等权平均，再计算新旧损失变化的符号组合。每阶段每项的 256 题各使用一次。同一道题会随阶段再次出现，各状态不作为独立重复训练处理。

一步生成使用 `bash experiments/loop_adam/run.sh 2 transfer_eval lora-loop` 和 `bash experiments/loop_adam/run.sh 3 transfer_eval inflora-loop`。生成结束后在 CPU 上分别运行 `bash experiments/loop_adam/run.sh cpu transfer_eval lora-loop --ingest` 与另一个宿主的同名命令。最后执行 `python -m experiments.loop_adam.transfer_eval` 从两份记录重建表格。

运行 `python -m experiments.loop_adam.figures` 从逐题计分绘制分差区间、逐任务学习与保留、逐阶段旧题变化。只看主比较可加 `--primary`。若已生成一步诊断报告，另绘制相同状态下的损失差。绘图使用 NumPy、Matplotlib 和 Droid Sans Fallback 中文字体，导出 PNG 与矢量 PDF。

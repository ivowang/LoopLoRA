# LGR · Ouro 在 CRG 上的跨轮梯度重组

[研究入口](../../docs/README.md) · [实施计划](../../docs/superpowers/plans/2026-12-26-lgr.md) · [动机数据](https://github.com/ivowang/LoopLoRA/tree/ac6301d3fd2ab7fd9c791521e334d7d3b88a3b08/experiments/inflora_scaling/report/ouro-crg)

[已核验的结果](report/README.md) · [逐阶段矩阵](report/matrices.md) · [第八至九项](report/switch.md) · [逐项习得与遗忘](report/tasks.md) · [按训练阶段分解](report/tasks.md#学习各项任务时的旧题变化)

[配对差与区间](report/paired.md) · [失答、恢复与格式](report/retention.md) · [训练诊断与成本](report/training.md) · [缓存内外对照](report/coverage.md) · [实验图](report/figures/README.md)

本次限定为 Ouro-1.4B、四次原生调用、CRG 原顺序。训练和配对重抽样的种子为 101。[数据生成种子为 20261212](../crg-algorithmic-seed11/data-manifest.json)。训练池每项 1,600 题，开发集每项 256 题。主监督为末轮答案 token 的交叉熵，含 EOS。报告开发集贪心 pass@1，和种子 11 测试集结果分开。开始实验前固定以下比较，所有训练均以末步计分。

## 研究问题和对照

在同一旧模型上，按调用拆开末轮梯度能否让新任务学得更多，同时保持旧题？旧题多轮响应之间的抵消是否有贡献？比较 256k 配方的第 8 → 9 项，以及候选方法自己的十任务训练流。

| 运行 | 起点 | 监督训练量 | 评测 |
|---|---|---:|---|
| fork | 验证 InfLoRA 已学完前八项的全部因子指纹，截取到第 12,800 步 | 仅第九项 25,600 次暴露，1,600 次更新 | 第八项结束时及学完 string_manipulation 后各测十项。旧任务均值只含前八项 |
| stream | 共享同一普通 LoRA 第一项，然后逐任务增加分支 | 256k 为 16,000 步、4,616,784 个监督 token，含首任务。64k 与 128k 各自有独立首任务截点 | 每个训练阶段测 10 项。即时分为对角均值，最终分为末行均值，旧任务净遗忘仅取前九项 |

fork 的参照模型曾用 InfLoRA 训练第 1 至 8 项。该起点不用于估算 LGR 从头学习的最终成绩。两个范围都采用相同的第九项训练 ID、批内顺序和 token 限制。按项目分层的缓存增加训练成本，另外报告缓存读数和 token。预算表示监督**暴露次数**，256k 为固定训练池重复 16 遍。

| 标识 | 新任务的候选方向 | 历史二次项 |
|---|---|---|
| tied-sep | 合并 | 逐轮平方和 |
| tied | 合并 | 完整响应平方 |
| loop-sep | 四个物理调用 | 逐轮平方和 |
| loop · LGR | 四个物理调用 | 完整响应平方 |
| sample | 同一批按行序分成四组，组间至多相差一行，各组内合并调用 | 完整响应平方 |
| plain | 逐任务增加普通秩 8 分支 | 无缓存 |
| replay | 同样分支、末轮 CE 加当前历史题平均预测距离，系数 1 | 锚定输出回放 |

前五组共用旧题、梯度裁剪、更新半径和一个历史修复方向。最后两组是相同前缀与增量容量的额外对照。原生 InfLoRA 另列，其训练学习率为 0.0005，冻结输入因子。普通串行 LoRA 仅维护一对秩 8 因子，和这里的 plain 分开。混合训练可访问所有任务。后两类完整历史基准不可用作同一起点干预。

本轮采用 256k。第八至九项用表中七组。完整任务流的首批四组为 loop、tied、sample、replay。对照组优先检验拆开循环调用的作用、按样本提供同样数量的方向，以及仅借助旧题回放时的表现。对照的原始权重为 InfLoRA、普通串行 LoRA、Multi-depth Fisher 与 Mixed LoRA。重用原训练，在本机同一环境重新生成。串行 LoRA 的 [256k 归档](https://github.com/ivowang/LoopLoRA/tree/ac6301d3fd2ab7fd9c791521e334d7d3b88a3b08/experiments/inflora_scaling/plain) 逐步核验了 16,000 次更新的有序训练 ID、题数及目标 token 数。其首任务训练后的因子与本机首任务权重不同。

第九项各组使用 153,536 个监督 token。历史 InfLoRA 每层只训练输出因子，合计 786,432 个可训练参数。训练前后各用一次相同的 128 题标定，合计另读 73,726 个输入 token。LGR 在这一项训练两个因子，合计 1,572,864 个参数，教师、历史题与核验另读 1,945,470 个输入 token。以上为不计填充的输入长度，未乘循环次数。实验对齐入口和监督数据，额外计算、可训练参数和历史训练环境有差异。输出回放复用历史梯度例程，额外计算的随机探针未进入其更新，耗时对应这次实现。

## 方法

每个任务在 48 个 Q/V 投影各追加一对秩 8、比例 1 的 LoRA 因子，历史权重冻结。累积增量秩至多为 $8k$。模型四次调用使用同一组权重，推理无需任务编号或路由。历史因子乘积按阶段在 FP32 累加，加入原始底座后一次转 BF16。训练当前分支时对已提交的底座另加常规低秩支路。当前任务训练参数共 1,572,864。增加的是训练时保存的梯度、动量及历史信息。

**候选步。** 记 $g_d$ 为 $\mathrm{CE}_4$ 对第 $d$ 次调用的贡献，保留通过其后全部调用的梯度，$g=\sum_d g_d$。将所有贡献乘同一个总梯度裁剪系数，阈值 1。分别积累一阶矩，用裁剪后的梯度和计算共享二阶矩。两矩的衰减为 0.9、0.999，学习率 0.0003，分母加 $10^{-8}$，无权重衰减，各任务重置。按标准偏差校正后得 $u_d$。精确算术下 $\sum_d u_d$ 等于相同梯度历史的一个普通 AdamW 提议。优化器只接收原始任务梯度，实际更新不写回动量。另将负的历史预测距离梯度按普通提议的长度归一化，得到修复列。所有候选列组成 $U$。系数只决定这一步更新，不进入前向。

**缓存和风险。** 总量上限 256 题，只从已见训练题中按固定置换采样，均分至各旧任务，余额从首任务分配。各旧任务的候选序列只截短，离开任务时按提交后的模型保存末轮分布的前 32 类和剩余质量。每步每项旧任务轮换一题，每轮遍历各自缓存不放回。缓存覆盖所有参考答案位置，含 EOS。CRG 本次每条编码最长 362，最多占用 92,672 个输入 token。题内各位置等权。对当前旧题 $i$，将每个位置的 $2(\sqrt{p_\theta}-\sqrt{q_i})$ 除以答案长度的平方根并拼接成 $r_i$。$q_i$ 锚定在该任务刚学完时。已存在的 InfLoRA 前缀按对应阶段重建教师。令 $R_i=\|r_i\|^2$。

记 $T_{ij}$ 为旧题残差对第 $j$ 次调用的雅可比。以一次精确反传算 $h_i=U^\top\nabla R_i$，再对每题独立抽一组随机正负号 $\xi_i$，在全部调用共享同一组符号，算 $z_{ij}=\xi_i^\top T_{ij} U$。两种二次项分别为

$$
Q_i^{\rm joint}=(\sum_j z_{ij})^\top(\sum_j z_{ij}),\qquad
Q_i^{\rm sep}=\sum_j z_{ij}^\top z_{ij}.
$$

随机投影仅对固定、与符号独立的候选方向给出无偏二次估计。选出的最优方向可能利用了估计噪声。两种设置保持相同的线性项，不重复计算已有漂移。保留交叉项既可能产生抵消，也可能放大变化。

**求解。** 在 CPU 上以 FP64 解带符号的低维约束问题。

$$
\max_a -g^\top Ua,\quad \|Ua\| \le \|\sum_d u_d\|,\quad
h_i^\top a+a^\top Q_i a \le \max(0,0.01-R_i).
$$

0.01 是预设的每题平方残差额度，局部约等于 0.005 nat 的 KL。已超额题要求局部预测不再恶化。零步可行。修复方向与各轮方向共同求解。每阶段第一步、每 16 步和阶段末步以同一批旧训练题重新前向，按 1、1/2、1/4、1/8、0 依次尝试，取第一个满足实际风险不超过 $\max(R_i,0.01)+10^{-6}$ 的步长。每步重新计算旧题响应。采样约束与间隔核验不保证所有历史题始终满足额度。开发题不用于选步、教师或求解。

## 归因和核验

记录逐轮梯度余弦、相关矩阵参与率 $(\mathrm{tr}K)^2/\mathrm{tr}(K^2)$、优化前后局部下降、合并梯度的同点最优下降、接受步长及二次响应。将同一起点的实际生成收益与局部预测分开。逐轮搜索包含合并搜索，增加的局部可行下降量只针对同一时刻、同一组约束，未给出泛化保证。先比较 loop 与 tied，再比较两个 sep 对照及 sample。若样本拆分也取得类似收益，不能归因为循环本身。逐题追踪旧题从正确转错误及反方向的变化。

重算环境沿用[锁定的 Motivation 代码及数据准备](../loop_correction/README.md#复现)。训练额外使用 SciPy 1.17.1 和 Clarabel 0.11.1。运行前核验分词长度、底座摘要、原任务顺序、阶段监督量及旧模型的所有阶段增量，丢弃预检产生的模型。正式评测共用相同的 vLLM 环境、解码设置和计分器。

## 实施与复现

每批 15 至 17 题。按样本拆分用独立的批矩阵乘法梯度，因 BF16 规约次序不同，最长第九项批次的总梯度相对差约 0.00159。按调用拆分与直接反传的相对差小于 1e-8。所有组保留直接对梯度和更新的一阶矩，用 FP64 将分组更新的舍入差均摊回各列。求解时直接把合并步作为一列，保留其余独立列和修复方向。归一化后去掉低于最大特征值 1e-9 的方向。额外求解合并子问题，若它的局部收益更高，采用该可行解。数值求解报错时退到有效子问题或零步，逐步报告 solver_fallback。图表里将训练用历史探针、形成初始教师的前向及间隔核验的实际重试次数分开统计。

启动脚本中的 LGR_TRAIN_PY、LGR_DECODE_PY 和 LGR_SWAN_PY 可分别指定训练、vLLM 和仅安装 SwanLab 的 Python。训练环境需要 Python 3.11、Clarabel 0.11.1、SciPy 1.17.1。命令中的 cpu 将 CUDA 设备列表设为空，不占用训练卡。固定目录在数据盘。复用 LOOP_CORRECTION_ROOT 下的 prefix 和 controls，前者的首任务可按上一节独立生成。SwanLab 仅记录签名匹配且已经提交断点的标量，项目为 loora。

第九项切换需要 controls 中的原版 InfLoRA 终点文件及其对应存档，逐阶段按已验证的因子数量截取。完整对照复测还需 [Fisher 和 Mixed 的终点](../loop_correction/README.md#生成复核与日志)及 [顺序 LoRA 的十个检查点](../loop_correction/serial_reference.py)，顺序 LoRA 放在 `$LOOP_CORRECTION_ROOT/controls/inflora-20261222/sequential_lora/ouro-crg/256000/models/`。两个历史提交 `56da0881bb3b1119746452cff5ddea658d1acd22` 和 `ac6301d3fd2ab7fd9c791521e334d7d3b88a3b08` 分别提供冻结的训练代码和顺序 LoRA 训练证据。可在主分支直接用 `git archive` 与 `git show` 读取，浅克隆需要先取得原始提交。权重和数据在 Git 外管理。

~~~bash
export LGR_ROOT=/data0/ziyi/looplora/lgr-ouro-crg-101
export LOOP_CORRECTION_ROOT=/data0/ziyi/looplora/loop-correction-seed101
bash experiments/lgr/run.sh 0 preflight loop 9
bash experiments/lgr/run.sh 0 train fork loop 256000
bash experiments/lgr/run.sh 0 evaluate fork 256000 loop
bash experiments/lgr/run.sh 0 train stream loop 256000
bash experiments/lgr/run.sh 0 evaluate stream 256000 loop
bash experiments/lgr/run.sh cpu tracking fork loop 256000
bash experiments/lgr/run.sh cpu tracking fork loop 256000 --verify
bash experiments/lgr/run.sh cpu tracking stream loop 256000
bash experiments/lgr/run.sh cpu tracking stream loop 256000 --verify
~~~

将 loop 换成表中的其他标识即可切换优化规则。不同组分卡独立执行。训练日志里 g 保留原顺序流的全局步，fork 从 12801 开始，stream 首个任务复用已经核验的公共前缀。权重文件和含训练样本索引的断点只在数据盘保存。每个新增训练都需要先记录训练标量、再以 `--verify` 回读，之后才能执行下面的审计。训练清单建立后即可在另一个终端启动记录。已有完成记录时只需回读。

生成可按已经写完的阶段分卡。以完整流 sample 为例，一张卡先跑 `bash experiments/lgr/run.sh 3 evaluate stream 256000 sample --stages 1 2 3 4 5 6 7 8 9`，第十阶段完成后另一张卡跑 `bash experiments/lgr/run.sh 0 evaluate stream 256000 sample --stages 10`。两部分写入独立的阶段目录，审计按完整的 100 格检查模型、解码器、输入题序和逐题判分。

**复测与统计。** 复测控制组使用同一脚本。审计使用与训练相同的 Python、依赖和冻结源码，CPU 即可。归档中保留逐题通过标记、终止标记、格式标记、评测输入及输出的摘要。训练归档每百步合计旧题读数及诊断量，逐步原始记录在数据盘以断点摘要核验。仅凭主分支与 NumPy 可重建表格。输出到论文时在最后一行命令后追加 `--paper paper.md`。

~~~bash
bash experiments/lgr/run.sh 0 evaluate control 256000 inflora mixed serial fisher
bash experiments/lgr/run.sh cpu audit control 256000 inflora mixed serial fisher
bash experiments/lgr/run.sh cpu audit fork 256000 loop tied loop-sep tied-sep sample plain replay
bash experiments/lgr/run.sh cpu audit stream 256000 loop tied sample replay
python -m experiments.lgr.report
~~~

**独立生成复核。** 最早生成的 InfLoRA 与 Mixed LoRA 记录保留了部署、模型与解码器的摘要，缺少外层 `evaluate.py` 的文件摘要。另在空目录中用当前脚本重跑 InfLoRA 十阶段及 Mixed LoRA 终点，按原题号比较。生成脚本在每个任务写完后检查文本、token、终止原因并重新计分。审计要求新记录逐格包含当前脚本的摘要，除显存峰值与耗时外，重新生成的归档字段必须全部一致。原归档保持不变。下列命令使用训练环境原有的依赖目录。复核时 InfLoRA 实际分成第 1 至 5 及第 6 至 10 阶段两组。

~~~bash
repeat_root=$(mktemp -d "$LGR_ROOT/repeat.XXXXXXXX")
ln -s "$LGR_ROOT/deps" "$repeat_root/deps"
LGR_ROOT="$repeat_root" bash experiments/lgr/run.sh 1 evaluate control 256000 inflora
LGR_ROOT="$repeat_root" bash experiments/lgr/run.sh 2 evaluate control 256000 mixed
LGR_ROOT="$repeat_root" bash experiments/lgr/run.sh cpu audit control 256000 inflora mixed --confirm-repeat
~~~

[InfLoRA 25,600 条](records/256000/repeat-inflora.json)及 [Mixed LoRA 2,560 条](records/256000/repeat-mixed.json)全部一致。复核文件中 `source` 标识原始压缩归档，`driver` 标识本次生成脚本，`matched` 标识去掉计时及显存字段的双方共同内容。

**失答形式。** 在完整流归档后，按 LGR 净失答题数事后选出 binary_matrix、binary_alternation 和 rotate_matrix。从原开发集输出读取刚学完该项时的正确结果和第十阶段的错误结果，校验文件与逐题顺序。用评分器的解析规则处理整数和矩阵，先区分长度停止和无效格式，再比较有效答案数值。矩阵等于输入由原归档中的独立标记计算。执行 `python -m experiments.lgr.error_patterns "$LGR_ROOT"` 只保存匿名错误类别，再执行 `python -m experiments.lgr.report` 重建[各对照的失答计数](report/retention.md#三项旧任务的失答形式)。


## 同一权重上的单步复算

第九项的 LGR 初始 300 步中，19 次实测有 12 次退至零步。以下为观察到该现象后增加的诊断。使用第九项第 200、600、1,000、1,400 步保存的断点，每处重放接下来的 16 步。共 64 个训练状态。仅重建已发生的更新，不训练新的轨迹，不对参数或检查点进行筛选。

各状态复用动量、当前批、八道历史题和随机投影。除原更新外，另计算同一点的合并方向、两种逐轮平方和对照及没有历史约束的普通 Adam 提议。所有候选均按未缩步的提议测量。原轨迹的下一状态只按训练日志中的缩步系数重建，与其他候选的测量结果独立。对照以下三个读数。

1. 当前训练批的线性目标与真实交叉熵下降。四个阶段窗在开发集上共覆盖第九项的全部 256 道题，每个状态四道。每个旧任务抽取 64 道不同开发题，每个状态一道。离线以参考前缀读取答案位置的平均交叉熵。开发题不参与训练、方向求解和步长选择。
2. 在本步用于求解的八道旧训练题上，令 $\Delta r_i$ 为实际残差变化。比较 $h_i^\top a$ 与 $2r_i^\top\Delta r_i$，以及 $a^\top Q_i a$ 与 $\|\Delta r_i\|^2$。两项实测之和给出真实风险增量。记录超出 $\max(R_i,0.01)+10^{-6}$ 的题次和步数。这里每个状态的采样题不同，训练缓存可能重复读取。
3. 对完整响应约束下的按轮方向和合并方向，保持其他调用权重不变，仅在第 $d$ 个调用使用提议后的权重。记各次单独干预产生的变化为 $\delta_{id}$。比较 $\sum_d\|\delta_{id}\|^2$、$\|\sum_d\delta_{id}\|^2$ 和完整更新的 $\|\Delta r_i\|^2$。前两项之差只涉及调用间的相互作用，最后一项还包含非线性与有限精度效应。

单步复算在训练时的未合并分支上完成。各窗口从同一条 LGR 轨迹取点。结果用于比较当前位置的局部更新，最终生成得分使用各自独立训练至末步的模型。


四个窗口的 512 道旧训练题次共用到 237 道不同缓存题。重放时核对原始权重签名、批次、随机投影、裁剪前范数、候选步及实际更新。浮点值使用绝对误差 $10^{-8}$ 和相对误差 $10^{-6}$ 的联合容差。提议两端的当前批交叉熵均使用无梯度前向，起点与原训练损失逐步复验。

重建这些窗口时，可在 fork loop 训练命令后依次加 `--pause 200`、`--pause 600`、`--pause 1000`、`--pause 1400`。暂停值是累计步数。每次到达该断点以相同环境在同一个数据盘上运行 `bash experiments/lgr/run.sh cpu finite --retain`，保留已核实的最近一次恢复文件。然后去掉暂停参数完成训练。复算命令如下。

~~~bash
bash experiments/lgr/run.sh 0 finite
bash experiments/lgr/run.sh cpu finite_report --archive
bash experiments/lgr/run.sh cpu pressure --solve
~~~

复算程序单独运行，不打断训练。未暂停时也可在对应断点仍为最新文件时执行保留命令。开发题读出使用训练后端的教师强制前向。pass@1 仍由 vLLM 给出。

在前 900 步发现不同旧任务的抽样风险差异后，追加旧题约束的分解。对上述 64 个冻结状态，固定新任务梯度、候选空间、含全部历史信息的修复方向和随机符号，只改变参与求解的旧题约束子集。每个状态枚举全部 256 个子集。将无约束与全部约束下的一阶下降量之差按 Shapley 值分到八项，另报从全约束中单独移除一项释放的下降量。用两个入口和出口的合并模型复算相同 256 道缓存题上的风险，区分进入第九项时已经存在的漂移和新产生的变化。

## 核验步之间的旧题变化

独立训练进入第三项后，第二项的 1,600 步中有 1,386 步抽到更新前风险大于 0.01 的第一项旧题。为检查间隔核验后的变化，在通过审计的逐步日志中按**当前训练阶段、历史任务和历史题号**匹配同题的下一次出现。起点为最终接受步长后的实测值，终点为下次更新前的实测值。两端的风险都相对于同一教师。另分开记录起点为零步的情形。[旧题再抽样](report/revisit.md)列出配对数量和跨阈值的方向。

在训练审计后运行 `bash experiments/lgr/run.sh cpu revisit --archive`。程序逐组核对正式日志摘要，只归档按阶段、任务和起点是否零步汇总的计数。相同题可在不同区间重复出现。

## 旧题保护与生成决策

第九项的第一批结果中，LGR 在原八项有 117 道题从答对变为答错，其中 116 道仍有有效格式且正常停止。为区分抽样、分布误差和解码决策，追加以下离线检查。使用同一入口和全部八个出口。所有第九项更新完成后才读取开发题，保持原训练权重和评测结果不变。

**各项退出时的分布。** 按每个旧任务退出时的教师和各题参考答案前缀，在固定的 32 道训练缓存题及全部 256 道开发题上分别读取 $R_8$ 和 $R_9$。概率读出复用训练后端，缓存教师来自原始断点，开发题教师来自同一阶段的合并模型。逐阶段 Q/V 权重核对 vLLM 的权重摘要。比较 $R_9$ 与 $\max(R_8,0.01)+10^{-6}$，同时给出绝对风险。这个首尾比较跨越 1,600 步。训练中每道题只在轮到它时参与约束，间隔核验也仅覆盖当步旧题。

**原本答对的生成路径。** 第八阶段在八项上有 1,050 道开发题答对。对每道题使用其真实 vLLM 输出，包括生成的 EOS，在相同前缀上分别读第八和第九阶段的分布。教师和前 32 类都改用第八阶段，计算两端平均风险与首次输出分歧处的单位置风险。部分题允许多种正确答案，这两次计算的参考前缀可以不同。以 vLLM 生成判分，另计训练后端在首次分歧处及其所有前缀逐位复现两个模型贪心选择的题数。

**给定前缀下保持贪心选择的充分条件。** 在第 $t$ 个位置，用 $q_t$ 表示入口的前 32 类与尾部总质量，用 $p_t$ 表示出口在同一分桶下的分布。设入口生成的 token 为 $u$，$b_t$ 是除 $u$ 外最大的分桶质量，包含尾部。定义

$$
G_t=(\sqrt{q_t(u)}-\sqrt{b_t})_+,\qquad D_t=4\|\sqrt{p_t}-\sqrt{q_t}\|_2^2.
$$

如果另一 token 的概率达到或超过 $p_t(u)$，它所在的桶的概率也不小于 $p_t(u)$。因此上述平方根向量在这两个坐标上的变化量之差至少为 $G_t$。由柯西不等式，$D_t\ge 2G_t^2$。对长为 $L$ 的整段输出，有

$$
\frac{1}{L}\sum_t D_t < \frac{2}{L}\min_t G_t^2
\quad\Longrightarrow\quad
\text{每个原前缀下的贪心选择均不变。}
$$

仅在训练后端能逐位复现原输出时计算此界，否则记为零。该界只适用于相同数值后端与前缀，实际风险高于界时无法据此判断是否失答。出口处的保守检查在实测平均风险上加 $10^{-7}$。比较 0.01 与该界用于解释题均风险的单位，训练所用教师、题目和前缀与生成路径检查分开。

在单步重放和第九项全部归档之后，执行 `bash experiments/lgr/run.sh 0 protection`。该步骤不训练，仅读取权重、历史缓存、固定题目与已核验的生成记录，不会改写生成结果。归档保留匿名逐题统计，不包含生成文本、token ID 或分布。

## 整段重放与累计风险

首批 64 个冻结状态中，4 步占历史约束总代价的 72.20%。为衡量抽样窗口的影响，追加第九项完整重放。固定原 LGR 训练的全部批次、动量更新、随机探针和核验规则。从共同的第八阶段模型开始，逐步复算 1,600 个实际更新。重放过程单独读出每步的完整提议和实际写入后的旧题风险。附加读数不进入训练。逐一核验原日志、四份已留存断点和终点因子。所有子集求解均固定当步的候选空间和修复方向。以 400 步连续块和去除代价最大 100 步的汇总检查集中程度。

每道旧题在训练中被抽到 50 次。用 $a_k,b_k$ 表示第 $k$ 次抽中这道题时的更新前、后实测风险，$R_8,R_9$ 为合并权重后的入口与终点风险。逐题计算

$$
R_9-R_8=(a_1-R_8)+\sum_{k=1}^{50}(b_k-a_k)
+\sum_{k=1}^{49}(a_{k+1}-b_k)+(R_9-b_{50}).
$$

这样可以分别观察抽中旧题时与两次抽中之间的累计变化。起止边界还包括第一次抽中之前、最后一次抽中之后的操作，以及低秩前向和合并权重的舍入差异。每个间隔的端点也可能有不同的同批样本。所有风险均针对固定 256 题的历史训练缓存。

先运行 `bash experiments/lgr/run.sh 0 trajectory`，然后在 CPU 运行 `bash experiments/lgr/run.sh cpu trajectory_report --archive`。两者均在第九项训练和四个窗口的复算归档完成后使用。正式训练和解码权重不变。仅保存每题在各自 32 题缓存中的位置、小矩阵、风险和复核摘要。

**子集求解的数值核验。** 单次重放需分别求解完整候选空间和合并方向子空间，共 $1{,}600\times 256\times 2$ 个小问题。若离线求解器出现 `NumericalError`，仅对正定、条件数不超过 $10^7$ 的更新椭球使用以下复核。用 Cholesky 分解把椭球变换到单位球，记约束为 $h^Tx+x^TQx\le b$。若 $\|h\|_2+\max(0,\lambda_{\max}(Q))$ 加上数值余量仍小于 $b$，这条约束在整个球内始终满足。复算时可以移除它。复算后仍检查原有的每一条约束和半径。

再用紧约束的切平面和球面切平面构造包含可行集的半空间 $Nx\le t$，对曲率的负舍入误差加上保守余量。目标向量为 $g$ 时，任取 $\lambda\ge 0$ 均有 $g^Tx\le t^T\lambda+\|g-N^T\lambda\|_2$。用非负最小二乘给出一组乘子，上界与当前可行目标值的差不得超过 $10^{-8}$。程序保留子集编号、复算时移除的行、可行性误差和上界。这个检查只用于训练后的贡献统计。

## 缓存之外的旧训练题

在第九项的 LGR 结果中，isomorphic_strings 和 rotate_matrix 的 64 道缓存题均未超过首尾风险上限，但同两项的 487 道入口答对的开发题中有 85 道超额。为区分仅对缓存的保护和对同一训练池其他题的保护，追加一次只读检查。

第八阶段结束时，每项原先训练过的 1,600 题分为固定缓存中的 32 题和其余 1,568 题，两组均参加过原任务的 16 遍训练。每项另有 256 道开发题。逐题保留各自任务退出时的教师。在入口和八个出口上使用相同参考答案前缀读取风险。缓存和开发题复用 `protection` 的出口记录，并复核入口数值。缓存教师沿用训练期每批 12 题的记录，其余教师每批 8 题。入口和出口均每批 8 题。不同批形状可能引入舍入差异。其余训练题全部测量，不对 1,568 题再次采样。测量发生在第九项实验结束后。额外读出的训练题没有加入训练时的缓存或用于选步。

**输出分布对 logits 的局部敏感度。** 固定原教师的 32 个单独类别和尾桶。设当前位置的输入为 logits $z$，$p=\operatorname{softmax}(z)$，分桶概率为 $s_b=\sum_{u\in b}p_u$。在第八阶段的模型上报告

$$
S=\left\|\frac{\partial (2\sqrt{s})}{\partial z}\right\|_F^2
=\sum_{u}p_u^2\left(\frac{1}{s_{b(u)}}-1\right).
$$

等式来自 $\partial(2\sqrt{s_b})/\partial z_u=p_u(\mathbf 1_{u\in b}-s_b)/\sqrt{s_b}$。零质量桶按极限计零。每道题先按目标位置平均，再按题平均。这个量只衡量输出分布对 logits 的一阶响应，不包含循环核对参数的雅可比。参考答案逐位命中与整题命中也在同一次教师强制前向中测量。生成 pass@1 仍用 vLLM。

在 `single-step` 和 `protection` 归档完成后执行 `bash experiments/lgr/run.sh 0 coverage`。这一步可以与整段重放独立运行。数据盘保存训练材料，主分支只保存逐题数字、源文件摘要与分组汇总。

在完整轨迹的自距离复核后，另执行 `bash experiments/lgr/run.sh 0 cache_layout`。对共同前缀切换实验中每项的 32 道缓存题，以原顺序分为 12、12、8 三批，复核教师张量，再用完全相同的三个批次读入口和出口。其他旧训练题和开发题在这项切换实验中始终以相同题序、每批 8 题计算。复核结果和原始读数并列。

## 完整训练中旧任务的分布变化

LGR 的完整流在第 8、9 项分别净少答对 97、88 道旧题。为检查共同前缀切换实验中的缓存现象在独立训练中是否也存在，新增只读测量。对 LGR、合并方向、按样本分组、输出回放和 InfLoRA，分别以自身刚学完每个旧任务的权重为教师，读取第十阶段的预测。每个投影与当阶段 vLLM 生成用权重逐一复核。开发题沿参考答案路径读取，是否失答使用原评测中的生成结果。

第 $i$ 项刚学完时，固定容量 256 的缓存分给该项 $\lfloor 256/i\rfloor$ 个位置。每次扩展到新任务时，旧任务只从原来入选的列表末尾移除若干题。前九项共 14,400 题，其中 256 题一直保留至学习第十项，466 题曾被缓存后移出，13,678 题从未入缓存。第九项没有后续移出。再取每项 256 道开发题。四个使用缓存的组按训练时原批次重建教师，逐一对照最后一份断点内的 256 道教师记录。InfLoRA 只复用相同的分组索引。测量不向训练提供额外样本。

首次沿用教师每批 12 题、读数每批 8 题的做法，在 LGR 个别开发题上观察到同模型自距离 0.787。为控制这个因素，各方法的主读数在历史任务出口和第十阶段均严格复用教师的原始批次。每批最多 12 题，先对刚学完时选入缓存的列表分批，再单独对其余训练题和开发题的拼接列表分批。每个列表的尾批独立，题序、提示、答案长度及填充都不变。所有同模型自距离必须小于等于 $10^{-12}$。另外以每批 8 题读出相同模型，保留每题的自距离和终点距离，统计高低分组变化。附加的局部敏感度和参考答案命中仍使用每批 8 题。

**共同答对的开发题。** 为区分两种方法起初学会的题目与后续的保留情况，对前九项逐题比较。以两种方法各自刚学完该项时的对错将开发题划分为四组。各组终点答对数差和最后一项的答对数差相加，等于十项总差。以双方起初都答对的题为固定集合，再按双方终点的对错分组。在该集合内，每道题权重相同。每个模型以自己的历史分布为教师。分组在训练结束后完成，组别和距离只用于描述已观测的结果。

每个完整轨迹归档后，在空闲卡上分别执行 `bash experiments/lgr/run.sh 0 stream_memory stream-loop`。其余标识为 `stream-tied`、`stream-sample`、`stream-replay`、`inflora`。上述五组和共同前缀的 `coverage`、`cache_layout` 完成后，运行 `bash experiments/lgr/run.sh cpu coverage_report`，可在同一报告中对照两种轨迹。

## 固定 Adam 步长的几何复算

[推导和离线结果](report/geometry.md) · [八个旧任务的图](report/figures/geometry.pdf) · [逐步数据](report/geometry-steps.csv) · [历史探针的留一项分析](report/geometry-response.csv)

直接读取 `records/256000/trajectory.json.gz`，只取四轮梯度方向，排除独立历史修复方向。先固定参数更新范数求一阶下降量的上界，再同时固定范数和 Adam 的一阶下降量求最大转角。三种选向规则均在原轨迹上逐步计算，未改变训练。单独复算用 `python -m experiments.lgr.geometry`。

### 待验证的优化器方案

前述离线分析用当步或历史探针衡量局部平方扰动。下面记录的是后续实验候选，尚无这一方案的训练结果。

取宿主方法原本的 Adam 更新 $s_0$，在各轮数据梯度的预条件方向张成的空间中，找出与当前任务梯度正交的子空间 $\mathcal N$。若宿主有显式历史正则，再要求与正则梯度正交。记 $p=\Pi_{\mathcal N}s_0$，用 $s=s_0-p+z$ 更新，其中 $z\in\mathcal N$ 且 $\|z\|_2=\|p\|_2$。这样保持参数步长与两个一阶变化量。没有历史信息或可行调整时沿用 Adam。

选向可使用旧任务结束时压缩的输入二阶矩因子 $X_{i,\ell}$ 和当时 Q/V 有效权重的响应 $Y_{i,\ell}=W_{i,\ell}X_{i,\ell}$。按历史任务等权比较候选更新的累计响应偏差

$$
\mathcal C(s)=\frac{1}{k-1}\sum_{i<k}\sum_\ell
\left\|W_\ell(\theta+s)X_{i,\ell}-Y_{i,\ell}\right\|_F^2.
$$

先用局部线性化在小矩阵上选方向，再用实际低秩因子乘积复核，未改善则沿用 Adam。这一统计量描述固定旧输入上的投影变化。需要另计摘要存储和标定成本，并在摘要外的旧题、新任务独立批次及完整训练流上验证。

对照包括原生 Adam、使用同一历史摘要的普通正则，以及候选维数相同的按样本或时间分组。仅置换四列的顺序不改变候选空间。顺序 LoRA 保持全程一对因子，InfLoRA 仍只训练输出因子，SD-LoRA 保留历史幅度和分组学习率。

## 仅从 Git 记录重建

结果页使用 Python 和 NumPy。绘图另需 Matplotlib 及中文字体。以下命令在主分支的仓库根目录运行，不需要模型、训练机或云端账号。单步复算、约束分解和生成路径检查各自需要已有归档。整段重放与缓存分组结果分别需要 `records/256000/trajectory.json.gz` 与 `records/256000/coverage.json.gz`，脚本只重建已有材料。

~~~bash
python -m experiments.lgr.report
python -m experiments.lgr.revisit
python -m experiments.lgr.finite_report
python -m experiments.lgr.pressure
if test -f experiments/lgr/records/256000/trajectory.json.gz; then
    python -m experiments.lgr.trajectory_report
    python -m experiments.lgr.geometry
fi
python -m experiments.lgr.protection_report
if test -f experiments/lgr/records/256000/coverage.json.gz; then python -m experiments.lgr.coverage_report; fi
python -m experiments.lgr.figures
python -m experiments.lgr.report --paper paper.md
~~~

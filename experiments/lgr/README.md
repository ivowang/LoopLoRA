# LGR · Ouro 在 CRG 上的跨轮梯度重组

[研究入口](../../docs/README.md) · [实施计划](../../docs/superpowers/plans/2026-12-26-lgr.md) · [动机数据](https://github.com/ivowang/LoopLoRA/tree/ac6301d3fd2ab7fd9c791521e334d7d3b88a3b08/experiments/inflora_scaling/report/ouro-crg)

[已核验的结果](report/README.md) · [逐阶段矩阵](report/matrices.md) · [第八至九项](report/switch.md) · [逐项习得与遗忘](report/tasks.md)

本次限定为 Ouro-1.4B、四次原生调用、CRG 原顺序、种子 101。训练池每项 1,600 题，开发集每项 256 题。主监督为末轮答案 token 的交叉熵，含 EOS。报告开发集贪心 pass@1，和种子 11 测试集结果分开。开始实验前固定以下比较，所有训练均以末步计分。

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

启动脚本中的 LGR_TRAIN_PY、LGR_DECODE_PY 和 LGR_SWAN_PY 可分别指定训练、vLLM 和仅安装 SwanLab 的 Python。训练环境需要 Python 3.11、Clarabel 0.11.1、SciPy 1.17.1。命令中的 cpu 将 CUDA 设备列表设为空，不占用训练卡。固定目录在数据盘。复用 LOOP_CORRECTION_ROOT 下的 prefix 和 controls，前者的首任务可按上一节独立生成。后者仅需原版 InfLoRA 终点文件及其对应存档，逐阶段按已验证的因子数量截取。SwanLab 仅记录签名匹配且已经提交断点的标量，项目为 loora。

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
~~~

将 loop 换成表中的其他标识即可切换优化规则。不同组分卡独立执行。训练日志里 g 保留原顺序流的全局步，fork 从 12801 开始，stream 首个任务复用已经核验的公共前缀。权重文件和含训练样本索引的断点只在数据盘保存。

**复测与统计。** 复测控制组使用同一脚本。审计使用与训练相同的 Python、依赖和冻结源码，CPU 即可。归档中保留逐题通过标记、终止标记、格式标记、评测输入及输出的摘要。训练归档每百步合计旧题读数及诊断量，逐步原始记录在数据盘以断点摘要核验。仅凭主分支与 NumPy 可重建表格。输出到论文时在最后一行命令后追加 `--paper paper.md`。

~~~bash
bash experiments/lgr/run.sh 0 evaluate control 256000 inflora mixed serial fisher
bash experiments/lgr/run.sh cpu audit control 256000 inflora mixed serial fisher
bash experiments/lgr/run.sh cpu audit fork 256000 loop tied loop-sep tied-sep sample plain replay
bash experiments/lgr/run.sh cpu audit stream 256000 loop tied sample replay
python -m experiments.lgr.report
~~~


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

**仅从 Git 记录重建。** 结果页使用 Python 和 NumPy。绘图另需 Matplotlib 及中文字体。以下命令在主分支的仓库根目录运行，不需要模型、训练机或云端账号。已归档四个窗口后，第二条命令可重算单步表格。

~~~bash
python -m experiments.lgr.report
python -m experiments.lgr.finite_report
python -m experiments.lgr.pressure
python -m experiments.lgr.figures
python -m experiments.lgr.report --paper paper.md
~~~

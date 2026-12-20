# 循环梯度与预测、细化保留的消融

[结果与 12 张阶段矩阵](report/overview.md) · [四个设置的配对区间图](report/paths.svg) · [逐任务分析](report/tasks.svg) · [固定权重复测](report/terminal.md) · [论文 §4.10](../../paper.md#410-循环梯度与预测保留的消融)

训练、生成与漂移均已完成。四个设置各有三条新轨迹，另与三条已发布的秩 8 轨迹配对。原始分数和漂移见 [summary.json](report/summary.json)，其中 `score_intervals` 包含生成分差的配对区间，`anchor` 包含首任务摘要的尺度与方向。详细数据包括[旧任务与后续阶段的各次配对](report/cells.csv)、[逐任务差值和逐项剔除](report/task-differences.csv)、[漂移差区间](report/intervals.csv)和[更新方向](report/directions.csv)。

[方法与命题 2](../../docs/studies/shared-fisher-lora/method.md) · [两套底座的标定读出消融](../../paper.md#表-2-两个底座上秩-8-的-fisher-标定读出) · [生成任务与漂移统计](../refinement-drift-seed11/README.md)

| 位置 | 任务分数和分差 | 漂移 |
| --- | --- | --- |
| 各配置的 JSON 中的 `run.matrix`、`run.metrics` 以及复测 JSON 的 `official`、`repeat` | 0 至 1 的分数及其差值 | — |
| `summary.json` 的 `arms.*.scores`、`effects`、`score_intervals` 及各 CSV 的分数列 | 百分制、百分点 | nat |
| 论文、结果页和图 | 百分制、百分点 | $10^{-3}$ nat |

`summary.json` 中首阶段核验字段 `first` 沿用逐任务的原始分数。CSV 的 `forgetting` 取即时减后续分数，符号与对同一任务计算的 BWT 相反。图中漂移差的横坐标用 $\operatorname{asinh}(x/0.5)$ 展开零点附近的差异，刻度和数字标签均保留原单位。

## 实验问题与对照

固定秩 8 的逐任务分支，区分读出深度、求导路径和约束目标。每个基准、每套底座复用已发布的无 Fisher、Final Fisher 和 Multi-depth Fisher，另从冻结底座独立训练三条轨迹。$D$ 为原生轮数，$S=\{2,\dots,D\}$。

| 配置 | 标定读出 | 梯度涉及的参数调用 | 观测分布 | 来源 |
| --- | --- | --- | --- | --- |
| 无 Fisher | 无 | 无 | 无 | 归档 |
| Final Local | $D$ | 第 $D$ 轮 | $p_D$ | `final-local` |
| Final Fisher | $D$ | 第 1 至 $D$ 轮 | $p_D$ | 归档 |
| Multi-depth Local | $d\in S$ | 每个读出只取第 $d$ 轮 | $p_d$ | `multi-local` |
| Prediction-only | $S$ | 每个读出取第 1 至 $d$ 轮 | 平均词表分布 $m$ | `prediction-only` |
| Multi-depth Fisher | $d\in S$ | 每个读出取第 1 至 $d$ 轮 | $p_d$ | 归档 |

Ouro 对应的无 Fisher、Fisher(4) 和 Fisher(2,3,4) 分别见 [TRACE](../trace-native-ce-seed11/report/ouro-trace/) 和 [CRG](../trace-crg-shared-fisher-seed11/report/summary.json)。Inkling 对应的无 Fisher 和 Fisher(3) 见[两组对照](../inkling-fisher-ablation-seed11/report/overview.md)，Fisher(2,3) 见 [TRACE](../trace-native-ce-seed11/report/inkling-trace/ours-rank8.json) 和 [CRG](../trace-native-ce-seed11/report/inkling-crg/ours-rank8.json)。

1. 比较 Final Fisher 与 Final Local、Multi-depth Fisher 与 Multi-depth Local，分别考察末轮和多读出标定中的循环梯度传播。
2. 比较 Multi-depth Local 与 Final Local、Multi-depth Fisher 与 Final Fisher，分别在局部与完整梯度下改变读出集合。固定每批观测总数使单个读出的抽样次数也发生变化。
3. 比较 Multi-depth Fisher 与 Prediction-only，考察在平均预测的局部曲率上加入细化项的效果。两者保持完整循环求导。等式 $F_{\rm joint}=F_{\rm pred}+F_{\rm ref}$ 适用于总体 Fisher 及其输入侧部分迹，分别估计、压缩后的数值摘要不满足精确加法。

## 标定实现

[估计器](estimators.py)只在已训练完当前任务且所有分支均冻结时生效。令 $G_{d,t}=\partial_{W_t}\log p_d(y)$，各次调用的权重数值相同。完整标定对 $\sum_{t\le d}G_{d,t}$ 求二阶矩。局部对照仅在调用 $t=d$ 注入零值探针，取 $G_{d,d}$。所有轮次的正常 LoRA 和底座计算保留。Inkling 从前一轮传入的消息及块状态数值不变。局部对照移除更早调用的自身二阶项及其参与的交叉项。局部敏感度把先前计算固定在锚点，不等于把 $F_{\rm ref}$ 设为零。

Prediction-only 在每个教师强制前缀上计算 $m(y)=|S|^{-1}\sum_{d\in S}p_d(y)$，每次观测逐位置独立从 $m$ 抽一个 token，所有读出对同一位置共用该 token 和同一组探针符号。分数梯度按下式计算。

$$
\nabla_W\log m(y)=\sum_{d\in S}\frac{p_d(y)}{\sum_{e\in S}p_e(y)}\nabla_W\log p_d(y).
$$

先流式累加 FP32 全词表概率用于抽样，再依次建立各深度的求导图，用上式中的系数做向量雅可比积。系数在此步固定。对一次观测，先将跨深度的投影梯度加起来，再以该和的行估计二阶矩。每个读出复用一次求导图做六次反传，六组符号按列拼接，每次取出对应的八行。归一化分母为单次有效位置数乘 6 再乘 8。按每批位置计数，`score_tokens` 只计六组观测，`readout_passes` 记录各读出的反传次数。

| 底座 | 配置 | 第 2 / 3 / 4 轮的反传次数 | 每批独立观测数 | 每批前向图调用次数 |
| --- | --- | --- | ---: | ---: |
| Ouro | Final Local | 0 / 0 / 6 | 6 | 6 |
| Ouro | Multi-depth Local | 2 / 2 / 2 | 6 | 6 |
| Ouro | Prediction-only | 6 / 6 / 6 | 6 | 3 次无梯度 + 3 次带梯度 |
| Inkling | Final Local | 0 / 6 / — | 6 | 6 |
| Inkling | Multi-depth Local | 3 / 3 / — | 6 | 6 |
| Inkling | Prediction-only | 6 / 6 / — | 6 | 2 次无梯度 + 2 次带梯度 |

表中前向次数按一次从第一轮到读出的调用计，不含激活检查点在反传中触发的重算。标定计算量随配置变化。所有历史正则沿用 $\lambda=0.1$，不按迹重缩放。逐阶段统计压缩前的迹、保留的迹、加权历史罚项和标定耗时。固定强度下改变估计器会同时影响摘要尺度和方向。

## 训练与评测协议

使用[主结果](../../paper.md)的训练种子 11、评测子集选择种子 3417、样本顺序、标定样本和任务内微批。解码采用贪心策略。每阶段在循环核的每个 Q/V 投影上新增一对秩 8 的因子，旧分支冻结。监督只有末轮交叉熵，完整反向传播。有效批量 16，长度上限 2,048，学习率 $3\times10^{-4}$。TRACE 标定样本从训练源单独留出，CRG 标定样本来自当前任务训练集。每项任务标定至多 128 条记录，探针宽度为 8，压缩秩为 24。标定随机流沿用 Multi-depth Fisher 的阶段和观测编号。每个模型的三个新配置均覆盖 TRACE 官方顺序 1 和 CRG Algorithmic 发布顺序。

| 底座 | 终轮 | Q/V 投影 | 训练微批上限 TRACE / CRG | 标定批量 | vLLM |
| --- | ---: | ---: | --- | ---: | --- |
| Ouro-1.4B | 4 | 48 | 16 / 16 | 4 | 0.18.0 |
| Inkling 2 Mini Base | 3 | 24 | 8 / 16 | 1 | 0.35.0 |

| 任务流 | 任务数 | 训练样本上限每任务 | epoch | 单轨迹更新 | 每阶段测试 | 单轨迹生成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TRACE | 8 | 1,000 | 5 | 2,220 | 7,794 | 62,352 |
| CRG | 10 | 1,600 | 3 | 3,000 | 4,000 | 40,000 |

12 条正式训练轨迹共完成 108 个阶段、31,320 次主监督更新、984 个阶段与任务组合及 614,112 条生成。完整漂移覆盖 438 个旧任务和后续阶段的配对，末阶段统计取其中 96 个配对。所有阶段在全部评测任务上做原生末轮生成，保留逐题结果。沿用主表的严格计分，报告最终 OP 或 pass@1、即时分数和 BWT。固定参考答案前缀上的旧任务漂移使用原有测量面板，在所有配置上一律测量 $S$ 内全部读出。比较各轨迹自身从习得旧任务到全部任务完成时的 $M,R,\mathrm{KL}_D$。题内逐位置平均，任务内逐题平均，最后对 7 或 9 个旧任务等权。测量使用原生 PyTorch 前向，按各任务生成上限截取参考答案。全词表 KL 方向从旧检查点到新检查点，逐位置核对 $J=M+R$。主统计不计另加的 EOS。固定任务顺序与训练种子，每项旧任务内逐题配对重采样 2,000 次，等权平均后报告 95% 分位区间，单位为 $10^{-3}$ nat。区间只反映评测题目抽样变化。

## 开发集与冻结参照核验

[正式配置摘要](preflight/preparation.json) · [开发配置摘要](preflight/development-preparation.json) · [首阶段因子和长样本检查](preflight/receipt.json) · [逐题复算](preflight/rescore.json) · [Ouro CRG 冻结参照](preflight/frozen-proof.json)

开发集上 12 条轨迹都完成两次任务学习和两轮历史标定。每条轨迹的两个检查点各测两个任务，共 48 个计分单元、240 条生成。每个底座和任务流内，三个估计器的首阶段 LoRA 因子逐张量相同。Prediction-only 另在 MeetingBank 的 2,048 token 样本和 ScienceQA 长答案批次上核验后验权重与内存。Ouro CRG 正式冻结参照的 10 个任务分数及生成文件摘要与原参照一致。开发集成绩不进入正式统计。

## 运行入口

[训练入口](runner.py)从各自的 Multi-depth Fisher 归档生成配置。每个目录的 `config.json` 记录训练器和推理后端的公共配置，`estimator.json` 指定本实验的标定方式和源码摘要。训练使用本目录的入口，直接运行通用训练器会使用原有的完整梯度估计器。Ouro CRG 原有冻结参照的代码摘要较早，使用相同引擎重新生成冻结预测并核对分数、样本和文件差异。

使用[已核验的 Inkling 单卡环境](../trace-native-ce-seed11/inkling-storage.md)启动队列。Ouro 子进程切换回[原生环境](../../docs/guides/ouro-vllm.md)。GPU 池仅含物理卡 0–3。正式输出位于 `/data0/ziyi/looplora/fisher-paths-seed11/<model>/<benchmark>/<arm>`。两阶段开发集预检单独存放。各组核验首阶段参数、历史不变性、逐阶段任务样本及 token 数和标定预算。

在有同版本底座、数据清单和三组历史对照的机器上，复现时用独立的数据目录挂载上述路径，避免读到已有的训练进度。另设 `export LOOPLORA_FISHER_PATHS_BUNDLE=/path/to/new/bundle` 将新核验记录、分数、表格和图片保存到空目录。以下复核命令也在同一环境变量下运行，省略 `--manuscript`，从而保留主分支的已发布结果。在线记录 ID 取决于运行目录，新机器复现时可改用本地日志。

~~~bash
ink=/data0/ziyi/looplora/envs/inkling-mini-vllm035
export PATH="$ink/bin:$PATH" PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
export CUDA_HOME="$ink/lib/python3.11/site-packages/nvidia/cu13"
export FLASHINFER_WORKSPACE_BASE=/data0/ziyi/looplora/envs/inkling-flashinfer-cache
export LOOPLORA_INKLING_SNAPSHOT=/data0/ziyi/looplora/models/inkling-2-mini-base
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MAX_JOBS=8 TOKENIZERS_PARALLELISM=false
study=experiments.fisher-paths-seed11
"$ink/bin/python" -m "$study.runner" prepare
"$ink/bin/python" -m "$study.runner" preflight --gpus 0 1 2 3
"$ink/bin/python" -m "$study.pipeline" --include-training --gpus 0 1 2 3
~~~

[联合队列](pipeline.py)先按训练耗时安排单卡作业，优先投放 Inkling，再安排 Ouro。在尚有训练任务运行时，可用同一 GPU 池的空闲卡生成完整矩阵和测量漂移。去掉 `--include-training` 可单独执行已训练完成的评测。单独训练可运行 `"$ink/bin/python" -m "$study.runner" run --gpus 0 1 2 3`。

- [生成](evaluation.py)沿用已核验的 vLLM 引擎复用配置。Ouro TRACE 与 Inkling TRACE 分为第 1–4 和 5–8 阶段，Inkling CRG 分为第 1–4、5–7 和 8–10 阶段。Ouro CRG 逐阶段启动独立引擎。每次载入完整检查点，按主实验样本顺序计算整行。
- [计分核验](audit.py)核对原始生成文本、样本 ID、终止原因、评测协议、各阶段检查点哈希与生成文件哈希，再调用对应任务的计分函数。Ouro TRACE 另复算 256 题子集，正文使用全量分数。
- [漂移](drift.py)逐项核对主实验的输入、参考前缀、最大长度、分批及词表，复用全词表漂移实现。每个新配置检查原生读出、同一检查点自比较，以及首项旧任务的三个样本在首末检查点的独立 CPU 双精度复算。
- 在漂移工作进程中核对实际加载的权重、模型代码、PyTorch 和生成评测环境。恢复已有结果时重新校验训练凭据、检查点、每行生成记录、逐题文件及计分代码的 SHA-256。

### SwanLab

[16 条在线记录](../../docs/guides/swanlab.md#循环梯度与预测保留消融) · [数值日志](logs/) · [远端核验结果](logs/swanlab-verified.json)

在 `loora` 中按底座、任务流和估计器记录训练、标定与逐阶段评测。准备配置后在两个终端分别运行下列命令。

~~~bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking /data0/ziyi/looplora/fisher-paths-seed11/inkling --mode online --poll-seconds 30
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking /data0/ziyi/looplora/fisher-paths-seed11/ouro --mode online --poll-seconds 30
~~~

## 统计口径和复核入口

[计分与训练预算](results.py) · [逐任务漂移、配对重采样及方向](summary.py) · [图表](figures.py) · [在线训练记录](swanlab-runs.json) · [归档与回读](tracking.py)

- 每个模型与任务流内有四个读出和梯度路径的组合。先取完整梯度减局部梯度，再取多读出差值减末轮差值，得到读出集合与梯度路径的交互差。另对比 Multi-depth Fisher 减 Prediction-only，以及 Multi-depth Fisher 减无 Fisher。
- 最终分差按 $\Delta A=\Delta I+\frac{K-1}{K}\Delta\mathrm{BWT}$ 分解。旧任务的逐项结果同时记录习得时分数、最终分数、遗忘和漂移。对每项旧任务都另外计算去掉该任务后的平均漂移差，保留全部结果。
- 同一总分差还拆成前 $K-1$ 个旧任务和末任务各自的贡献。对于每组对照，程序从即时分数与 BWT 重建两项贡献，并与完整末阶段评分行逐项核对。末任务计入即时和最终分数。BWT 只统计有后续阶段的旧任务。
- 每组的标定统计分别给出全部阶段的平均迹、前 $K-1$ 项的平均保留迹和末任务的保留迹。末任务摘要写入最后一个检查点后不再参与训练。例如 [Inkling TRACE](report/inkling-trace/overview.md#标定与训练统计) 上 Multi-depth Fisher 前七项的平均保留迹为 6,782.22，末任务 20Minuten 的保留迹为 1,803,917.88，占总保留迹的 97.44%。实际正则值按第二阶段起的优化步数加权汇总。
- [生成分差的区间](uncertainty.py)使用每个任务在习得时和全部训练结束时的逐题得分，先校验两行的单题均值均能重建原任务分数。每项任务内，各配置和两个检查点共享重采样下标。最终分差与即时分差对全部任务等权。末任务的习得与最终检查点相同，每次重采样都用前 $K-1$ 项的最终减即时计算 BWT，保持上面的分解。交互差在同一组重采样中计算。
- 最终、即时和 BWT 的配置间分差以及主要漂移差在逐题配对重采样之外，另以同一任务内完全相同的提示 token 序列为簇重采样。每个簇内保留全部问题及其原始出现次数。两种方法均使用种子 11，各重采样 2,000 次。区间为各对比的 2.5% 和 97.5% 分位数，固定任务顺序、训练轨迹与生成结果，未对多重比较作校正。
- 用同一个首阶段参数锚点交叉测量之后的累计位移。每个配置的更新分别投影到五种标定生成的首任务摘要上。沿用[方向诊断的定义](../refinement-drift-seed11/README.md#位移大小与方向的补充检查)。另核验各配置的首阶段生成文本、终止原因和得分与同基准 Multi-depth Fisher 之间的差异。

在训练、生成和漂移测量结束后运行以下命令。先完成独立的末阶段复测，再输出包含复测表格的文稿。汇总需要训练用的 Python 环境，制图使用装有 NumPy 和 Matplotlib 的环境。SwanLab 回读对照每个训练、标定和评测指标的步号与数值。漂移仅上传聚合量。

~~~bash
study=experiments.fisher-paths-seed11
"$ink/bin/python" -m "$study.results"
"$ink/bin/python" -m "$study.terminal" run --gpus 0 1 2 3
"$ink/bin/python" -m "$study.terminal" audit
"$ink/bin/python" -m "$study.summary"
PYTHONPATH="$PWD" /root/miniconda3/bin/python -m "$study.figures"
"$ink/bin/python" -m "$study.report" --manuscript
"$ink/bin/python" -m "$study.report" --manuscript --check
swan=/root/.cache/looplora/swanlab-venv/bin/python
"$swan" -m "$study.tracking" receipts
"$swan" -m "$study.tracking" send-drift
"$swan" -m "$study.tracking" verify
~~~

[文档生成程序](report.py)从 `report/` 下的 JSON 和 CSV 重建每条新增轨迹的完整表格、四个设置的详细对比和总表。`--manuscript` 同步更新 `paper.md` 与 `docs/README.md` 的指定表格区域。`--check` 只读校验生成内容。

### 首任务摘要的尺度与方向

首任务训练时尚未使用历史正则，各组在完全相同的 LoRA 因子上标定。对每个 Q/V 投影 $j$，记配置 $a$ 保存的首任务秩 24 摘要为 $C_{a,j}$。比较时固定首任务权重、标定样本和微批，读取实际用于后续正则的输入侧度量 $H_a=\mathrm{blockdiag}_j(C_{a,j}C_{a,j}^\top)$。

$$
T_a=\mathrm{tr}(H_a)=\sum_j\|C_{a,j}\|_F^2,\qquad
K_{ab}=\langle H_a,H_b\rangle_F=\sum_j\|C_{a,j}^\top C_{b,j}\|_F^2,\qquad
c_{ab}=\frac{K_{ab}}{\sqrt{K_{aa} K_{bb}}}.
$$

报告保留迹之比 $T_a/T_b$、整体余弦 $c_{ab}$ 和逐投影余弦的等权平均。若所有块只相差同一个正标量，整体余弦为 1。逐投影余弦还消除了各自在不同块上的尺度变化。所有乘积用双精度计算，在每条轨迹的全部检查点上核对首任务分支和历史摘要保持冻结，并核对保留迹与标定日志一致。这个比较会反映有限次抽样、探针和压缩的共同影响。它只描述首任务锚点，后续任务的标定在不同权重上进行。训练中各配置始终沿用原始的迹和相同的正则系数。

### 末阶段检查点复测

[固定权重复测](terminal.py)在每个模型和基准内另起两个独立 vLLM 进程。第一个按 Multi-depth Fisher、Prediction-only、Multi-depth Local、Final Local、Final Fisher、无 Fisher 的顺序载入六个末阶段检查点，第二个按相反顺序载入。训练任务顺序、评测任务顺序、样本顺序、原生轮数、贪心解码参数、批量和生成上限保持一致。共 8 个引擎，48 次末阶段全量评测，额外生成 283,056 条。

每次生成前后，在 GPU 上核对所有 Q/V 权重切片与底座加上累积 LoRA 的独立构造逐元素一致，并比对两个进程中同一检查点的权重哈希。每个任务复算三个版本的得分，核对三种两两配对的文本和终止原因变化。CRG 另核对单题正误切换与总分的关系。复测使用相同训练权重，不计为独立训练重复。原始阶段矩阵取首次全量生成分数。各对照的分差在同一次评测中计算，主评和两次复测分别列出。每组复测的 SwanLab 指标 `terminal_score_*` 按百分制记录。

### 首末阶段生成差异对指标的影响

在原矩阵的副本上分别检查首阶段和末阶段的生成差异。两项检查都使用[正式计分函数](../../looplora/metrics.py)，各自只改动一行。

- 首阶段的 LoRA 因子一致。用 Multi-depth Fisher 的首阶段生成行复算其余配置，保持其后的评测行不变。记替换后第 1、2 项任务的分数相对原行变化为 $x,y$。即时分数变化为 $x/K$，净习得变化为 $(x-y)/K$，BWT 变化为 $-x/(K-1)$，FWT 变化为 $y/(K-1)$。最终分数保持不变。
- 末阶段的两次复测分别使用各自配置的原检查点。将复测行代入，保留之前所有阶段的原始行。记末阶段第 $i$ 项任务的分数变化为 $z_i$。即时分数变化为 $z_K/K$，BWT 变化为前 $K-1$ 项 $z_i$ 的均值。按同一次复测计算配置间的分差。

# 长程训练的即时表现与净遗忘

[完整表格与 11 张图](report/overview.md) · [问题、指标与比较区间](../../docs/studies/long-training-retention/README.md) · [冻结权重与各阶段摘要](report/weights.jsonl) · [原始实验分支的固定版本](https://github.com/ivowang/LoopLoRA/tree/bcfc63a029d1437ba89c3d098034365983acb817)

## 从主分支离线复算

在仓库根目录运行以下命令。需要 Python 3.11 和 NumPy，验证环境为 Python 3.11.15、NumPy 2.4.6。仅复算数值和表格时，无需网络、模型、原机训练目录或 GPU。

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.long_training_retention.verify
```

[verify.py](verify.py) 在临时目录读取[主分析逐题数值](report/observations.csv.gz)、[中间阶段逐题数值](report/intermediate-items.csv.gz)和对应回执，复算 56 条轨迹的各项均分、配对区间、留出选峰、共同答对题和阶段分差。它将 16 份派生 CSV 逐字段比对、9 页 Markdown 逐字节比对，并从[原机静态 InfLoRA](report/inflora-ouro-crg/observations.csv.gz)重算另两条轨迹的分解与配对区间。运行不会改写仓库文件。这一检查的起点是已评分记录。核验原始文本、生成和模型权重的步骤见下文。

如需直接刷新仓库内的报告，可依次运行以下命令。最后一步重画图，使用 Matplotlib 3.10.8 和 Droid Sans Fallback 字体。

```bash
study=experiments.long_training_retention
python -m "$study.analysis"
python -m "$study.diagnostics"
python -m "$study.trajectory" build
python -m "$study.tables"
python -m "$study.figures"
```

## 输入与成本

从原始串行训练终点恢复每个任务完成后的模型。没有监督更新、标定、超参搜索或更换任务顺序。主实验种子 11 的测试集分数不参与分析。此处的动机实验使用种子 101、开发集、原生贪心生成。原机为 RTX 5090，补评在 A800 40 GiB 上进行。

- [catalog.py](catalog.py) 读取训练日志。首批 56 条已完成串行轨迹含 512 个任务边界。先核对最终权重文件，再逐阶段对照每个投影保存的 LoRA 因子。Fisher 的每项有独立的已冻结分支。InfLoRA 遇到零秩投影时不会追加更新，因此按每个投影在该阶段实际保存的因子数截取。
- [native.py](native.py) 每次从冻结底座加载对应前缀。Fisher 横向拼接各项输出因子、纵向拼接输入因子，一次 FP32 矩阵乘法得到增量。InfLoRA 按任务顺序逐个 FP32 累加。两者都一次性加回原始权重再转回底座精度，逐张量对比独立构造的 Q/V 权重。推理只读冻结模型。每次撤销适配器后检查底座权重的版本计数。
- [measure.py](measure.py) 用原生评分器逐题复算，核对开发题顺序、检查点、终止信息和已发布分数。两种训练预算按同一开发题配对。原机的串行和混合终点来自归档，补评的即时与终点来自同一设备类型下的原生生成。原始文本保留所有空白。
- 每条训练轨迹补齐 $2T-1$ 个单元。末任务的即时和最终分数复用同一批输出。TRACE 每条轨迹补 1,483 条旧任务即时回答，CRG 补 2,304 条。另在本机复测每条轨迹的 1,683 或 2,560 条终点回答。首批合计 109,320 条旧任务即时回答和 122,312 条本机终点回答。逐题核验与独立合并检查不计作第二次生成。

| 本机评测部分 | 轨迹数 | 阶段与任务组合数 | 纳入的回答数 |
| --- | ---: | ---: | ---: |
| 除末任务之外的即时读出 | 56 | 456 | 109,320 |
| 终点读出，含末任务即时读出 | 56 | 512 | 122,312 |
| 中间阶段的旧任务读出 | 其中 9 条 | 249 | 62,669 |
| 合计 | 56 条不同轨迹 | 1,217 | 294,301 |

首批 39 条为 Multi-depth Fisher，17 条为静态 InfLoRA。中间阶段补评均为前者。[即时与终点回执](report/receipts.csv)和[中间阶段回执](report/intermediate.csv)分别保存各单元的预算、累计暴露量、权重摘要、推理环境和得分。部分作业从已核验的批次恢复，表中仅统计纳入分析的输出。另有[静态 InfLoRA 高预算归档](report/inflora-budgets/README.md)，未计入本机生成量。

[SwanLab 的 9 条测量记录](../../docs/guides/swanlab.md#长程训练的旧任务保留)均已结束。按预算和数值核对了 663 条指标序列、3,106 个标量点。[回读结果](report/swanlab.json)

## 准备原版依赖

主分支保留这项研究的分析代码。把以下固定提交导出到单独目录，无需切换分支，也无需写入训练目录。下面示例中 `WORK` 是独立工作目录，`WEIGHTS` 是按清单保存的权重根目录。所有路径使用绝对路径。

```bash
repo="$PWD"
git fetch origin looplora/ouro-crg-e1-order
version=bcfc63a029d1437ba89c3d098034365983acb817
export SOURCE="$WORK/source"
mkdir -p "$SOURCE"
git archive "$version" experiments docs/studies looplora | tar -x -C "$SOURCE"
export PYTHONPATH="$SOURCE:$repo${PYTHONPATH:+:$PYTHONPATH}"
export REP_DATA="$WORK/inputs" E1_INPUT_ROOT="$WORK/inputs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
study=experiments.long_training_retention
python -m "$study.catalog" --source "$SOURCE" > "$WORK/paths.txt"
python -m "$study.catalog" --source "$SOURCE" --verify "$WEIGHTS" > "$WORK/verified.jsonl"
cmp "$WORK/verified.jsonl" "$repo/experiments/long_training_retention/report/weights.jsonl"
```

权重由原训练数据盘提供，Git 仅保存每个预算的分支摘要。运行 `catalog` 无需加载底座。将 `$REP_DATA/extension/trace`、`$REP_DATA/crg` 分别指向原始已准备的数据根，文件摘要与开发题 ID 按原协议校验。构造开发集时使用原版去重叠规则，测试提示只做排除匹配。补评不生成测试集回答。

使用 Python 3.11、PyTorch 2.14.0+cu130。Ouro 使用 Transformers 4.57.6、原生 SDPA 和 `dynamic_full` 缓存，设置 `LOOPLORA_OURO_SNAPSHOT`。Inkling 使用 Transformers 5.25.1、Accelerate 1.13.0、原生 eager 注意力与 grouped_mm，设置 `INKLING_SNAPSHOT` 和 `REP_CACHE`。后者按[原版存储协议](../trace-native-ce-seed11/inkling-storage.md)准备，TRACE 沿用词表暂存。安装原生评分依赖 rouge、sacrebleu。原生生成命令在仓库以外的目录启动，让 Python 首先加载固定提交的底座和评测代码。

```bash
cd "$WORK"
python -m "$study.measure" --source "$SOURCE" --output "$WORK/items" --archive-only
CUDA_VISIBLE_DEVICES=0 python -m "$study.native" --source "$SOURCE" \
  --storage "$WEIGHTS" --output "$WORK/native" --tag ouro-trace \
  --jobs fisher/64000 fisher/256000
python -m "$study.measure" --source "$SOURCE" --native "$WORK/native" \
  --output "$WORK/items" --only fisher/ouro-trace/64000 fisher/ouro-trace/256000
```

每个进程选择一个底座和基准，按清单的 `method/budget` 列出该组待跑的全部预算。四个组名为 `ouro-trace`、`inkling-trace`、`ouro-crg` 和 `inkling-crg`。可按 `--part acquisition` 和 `--part final` 拆分非末项即时与完整终点评测。Inkling 额外按原生分批保存生成 token。重启时只复用完整且通过摘要校验的结果。评完全部单元后，在对应模型的 Transformers 环境内逐套复算。复算还会在 CPU 上按原始分词器和批次检查 token、解码文本和停止条件。

## 汇总与复算

在与模型匹配的环境内分别设置 `TAG`，运行以下命令。四组复核完毕后才执行合并。

```bash
CUDA_VISIBLE_DEVICES='' python -m "$study.measure" --source "$SOURCE" \
  --native "$WORK/native" --output "$WORK/items" --tag "$TAG"
cd "$repo"
python -m "$study.combine" --items "$WORK/items" --archive-only
python -m "$study.combine" --items "$WORK/items"
python -m "$study.analysis"
python -m "$study.diagnostics"
python -m "$study.figures"
```

[combine.py](combine.py) 按已核验的 56 条轨迹和[开发题清单](report/splits.csv)逐项对齐。同一条训练轨迹内，所有末阶段评测共用同一份合并权重。不同方法复用的混合对照必须逐题一致。单元回执保留当前任务、累计和后续监督样本暴露量。`seen` 是截至当前阶段的累计量，`later_examples` 只计之后的更新。最后一项回答同时作为即时和终点观测。

[analysis.py](analysis.py) 可单独在主分支上从数值记录复算，使用 NumPy 和 Python 标准库。`observations.csv.gz` 以轨迹、任务和题号为键。$A,P$ 分别为本机即时与终点分，$S,M$ 分别为原机串行与混合终点分。`length_*` 标记触及生成上限，`valid_*` 只对 CRG 定义，`token_change` 在原始记录未提供 token 时为 $-1$。`drift` 是复测差 $P-S$。这里的分数和分差均采用百分制。

- `tasks.csv` 和 `budgets.csv` 列出每项得分及等权宏平均。即时到终点的逐题丢分和得分先分开求均值，两者之差等于净遗忘。
- `contrasts.csv` 和 `by-task.csv` 均按高预算减低预算计算。`delta_advantage` 为原机上串行减混合的分差变化，四项分数在相同提示上配对。`dominance` 为 $\Delta F+\Delta A$，仅当即时分下降且净遗忘增加时用于比较两项负贡献的大小。`loo_*` 给出逐任务剔除后的重新平均值。
- `common-correct.csv` 仅统计二值评分旧任务。对每对预算，固定两个即时模型都能答对的题目，再比较两次终点失答数。共同答对数为零时比例留空。
- 配对区间采用 20,000 次任务内提示分组重采样，基础种子为 101。对照项共用分组抽样序列。`trim_*` 沿用正式指标，仅对精确匹配任务去除两端空白，对 ScienceQA 去除开头空白。`unique_*` 在每个规范化提示内仅保留首条。原始均分计入每道题。

[原机串行和混合曲线](report/archived.csv)在补评完成前即固定。正式表要求全部预算和每个原始终点分数匹配。`analysis` 与 `diagnostics` 的 `--preview --report 独立目录` 仅供检查阶段性结果，不能写入正式报告目录，不会重选参照点或运行留出选峰。相邻档严格要求预算翻倍。

[diagnostics.py](diagnostics.py) 输出以下检查。

- `common-summary.csv` 同时报告二值旧任务失答率变化的任务等权均分与按题合并值。合并值的区间重采样分子和分母，仅在至少 99% 的重采样有定义时给出。`common-loo.csv` 逐项剔除后重算。
- `fixed-cohort.csv` 在每个模型和基准各自的 32k 至末档中，固定每档即时均答对的二值旧题。逐任务列给出该题集的本机失答数与原机串行、混合终点错题数。`fixed_F` 将每项失答分数除以该任务完整题数和总任务数。`fixed-contribution.csv` 按原提示簇重采样，核对固定题和其余题的贡献复原整体净遗忘差及其区间。
- `uncapped.csv` 仅保留跨两个预算和两个评测时点均自然停止的题目，按任务列出数量和分数变化。部分任务的固定生成上限很短，子集可能为空。
- `held-out.csv` 和 `selection.csv` 分别记录提示分组留出后的均值与选择次数。2,000 次划分，每次双向交换。在目标之前用原机串行分数选档，保留同分时的最早一档。`count_lower_and_larger_F` 统计 $\Delta P<0$ 且 $\Delta F>-\Delta A$ 的方向数。两项判定的零值容差均为 $10^{-9}$。
- [figures.py](figures.py) 使用 Matplotlib 和 Droid Sans Fallback 将表格渲染为 PDF 和 PNG。图中的保留贡献为净遗忘变化的相反数，区间端点也同时取负并交换。
- [tracking.py](tracking.py) 在 SwanLab 的 `loora` 项目按底座、基准、方法记录数值。横轴使用实际监督暴露次数。完成后运行 `python -m "$study.tracking" send` 和 `python -m "$study.tracking" verify` 可提交并逐点回读。原始答案与用户凭证不提交。

## 补充的阶段轨迹

[trajectory.py](trajectory.py) 在首批 8 条 Multi-depth Fisher 轨迹外，加上 Ouro TRACE 的 512k 末档，共补齐 9 条下三角。两次对比共用 64k 结果。TRACE 每条补 21 个单元、5,161 个回答。CRG 每条补 36 个单元、9,216 个回答。首批补 228 个单元、57,508 个回答。计入 512k 后共补 249 个单元、62,669 个回答。原有单元全部复用。每个阶段的底座、训练前缀、合并 Q/V 摘要与对应的即时评测相同。补充结果使用独立目录和原有 GPU 锁。

```bash
cd "$WORK"
CUDA_VISIBLE_DEVICES=0 python -m "$study.trajectory" generate --tag "$TAG" --home "$WORK" --source "$SOURCE" --storage "$WEIGHTS"
CUDA_VISIBLE_DEVICES='' python -m "$study.trajectory" audit --tag "$TAG" --home "$WORK" --source "$SOURCE"
cd "$repo"
python -m "$study.trajectory" combine --home "$WORK"
python -m "$study.trajectory" build
python -m "$study.figures"
python -m "$study.tables"
```

使用与主分析一致的四个组名和环境。每组完成生成和核验后再合并。`intermediate.csv` 和 `intermediate-items.csv.gz` 只记录新增单元，`path.csv` 记录所有已学任务得分，`transitions.csv` 按阶段和旧任务列出相邻分差，`stages.csv` 按总任务数归一化。`trajectory build` 逐次验证阶段分差求和与主分析的配对抽样一致。最后一条命令刷新逐方法的预算与阶段表，并输出 `last-stage.csv`。该表仅平均前 $T-1$ 项，在加入最后一项的前后分别评测。末阶段净损失的配对变化和区间均按 $T/(T-1)$ 调整。

`family_F_lo` 和 `family_F_hi` 为所有五个预算对比中 39 个非首阶段旧项损失变化的同时区间。第一项还没有旧任务，故留空。最大统计量法复用主分析的 20,000 组配对抽样。`family_q` 为最大标准化偏差的第 95 百分位。末阶段表将这个区间也按同一分母转换。增加此分析后，原有 249 个阶段单元重新做了 CPU 核验，62,669 条逐题数值与加入该分析前逐字节相同。

## 原机静态 InfLoRA 补充对照

[原机归档分解](report/inflora-ouro-crg/README.md)使用后续提交的 Ouro CRG 128k 和 256k 两档。每档有 10 个阶段，每个阶段评测全部 10 个任务。主评与独立重放各 51,200 条。它们已经在原机生成。此处对照两份固定提交的 Git 文件核验训练归档和阶段证据，只用 CPU 重建原生分词与批次，逐题对照两份输出和训练记录链，校验全部 200 个单元，再取对角线与末行做配对分解。首批本机补评仍保留原来的 56 条轨迹。

复算时保留前文的 `SOURCE` 和 Ouro 环境。以下目录只提供新增加的记录。复核仍使用首批固定提交的训练协议、分词器及评分器。

```bash
cd "$repo"
revision=cd0ec307011a1999d6a2ba616d51f9dfc33c68d4
extra="$WORK/archive-$revision"
mkdir -p "$extra"
git archive "$revision" docs/studies/peft-scaling-replication/splits.csv \
  experiments/inflora_scaling/evidence/ouro-crg \
  experiments/inflora_scaling/records/ouro-crg/inflora-128000.zip \
  experiments/inflora_scaling/records/ouro-crg/inflora-256000.zip | tar -x -C "$extra"
cd "$WORK"
CUDA_VISIBLE_DEVICES='' python -m "$study.inflora_archive" \
  --snapshot "$extra" --revision "$revision" \
  --output "$repo/experiments/long_training_retention/report/inflora-ouro-crg"
```

[原机数据源](report/inflora-ouro-crg/source.json)记录两个串行归档和一份混合对照归档的 SHA-256。此处 `path.csv` 的 `is_seen` 表示该任务是否已学，`seen` 为累计暴露量。`stages.csv` 的损失沿用总任务数 10 作分母。`observations.csv.gz` 有 5,120 行，每行对应一个训练预算和一道开发题。A、P、M 分别为串行即时、串行最终和混合最终的逐题得分。

## 静态 InfLoRA 的高预算阶段分解

[高预算表与逐任务数据](report/inflora-budgets/README.md)仅检查种子 101、原生末轮、固定任务数下的 64k、128k 和 256k。原始输入固定到 `52575ccb4d9ad397fe16dc1914c8abca2402f30a`。在主分支根目录运行以下命令，使用已安装本仓库依赖及原生打分器的环境。需要原始 TRACE、CRG 的开发和测试划分（测试提示用于排除与开发集重叠的题目），无需模型权重或训练日志目录。

```bash
git fetch origin looplora/ouro-crg-e1-order
git cat-file -e 52575ccb4d9ad397fe16dc1914c8abca2402f30a^{commit}
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m experiments.long_training_retention.paired_history
```

[paired_history.py](paired_history.py) 从 Git 对象读取原机压缩档、主评与重放回执及各阶段的公开分数，不切换工作分支。使用原任务顺序、规范化去重和开发集 ID，逐项核对投影摘要、训练记录标识、生成文本和评分。7 条完整轨迹共 628 个单元，另有三条只有终点，共 26 个单元。四套任务流的混合对照逐项核查原先 [observations.csv.gz](report/observations.csv.gz) 中的 M 与该提交的控制表是否一致。程序不重建训练更新、不重新解码。首批发布的 Ouro CRG 两档在此复用，不重复计作训练。

- `levels.csv` 含 12 个组合，空值表示该档未发布对应阶段。完整轨迹内 `items.csv.gz` 共 16,166 行，包含开发行号、规范化提示组、混合终点 M、即时 A、最终 P、训练前分数和末任务之前的分数。末项没有旧题读出。第一项没有训练前分数。
- `stages.csv` 保留全部 654 个阶段与评测任务组合，包括尚未学习的任务。每条完整轨迹从两个相邻的累计暴露次数重建当前任务的训练量，并与原先相同预算的训练分配表核对。
- `tasks.csv` 按位置列举 66 项，`loss` 和 `gain` 是 A 到 P 逐题正、负变化分别取绝对值后的均分，其中 loss 对应下降。二值题给出 `lost` 和 `gained` 数量。各阶段的 `limit` 表示触及生成上限的题数，`tokens` 表示每题生成长度均值，CRG 的 `invalid` 表示格式错误数。
- `task-changes.csv` 的 48 行是高预算减低预算，`share` 按全部任务数作分母，`without` 将当前项从评测宏均分剔除。训练过程不变。对应五组均分及区间见 `contrasts.csv`。重抽种子与原机首批统计保持一致。
- `last-transition.csv` 比较最后一项学习前后对各旧任务的影响，包含所有题及两个预算、两个时点均自然结束的同一批题。在每个候选子集内以规范化提示为单位有放回抽样 20,000 次，固定随机种子 101。

## 同预算的即时差、后续变化与复测差

[总表与四组分项页](report/learning-gaps/README.md) · [10 页分差图](report/learning-gaps/task-gaps.pdf) · [对照设计讨论稿](../../docs/studies/long-training-retention/research-plan.md)

在主分支根目录运行下面的命令。逐题分数已经入库。用 NumPy 复算区间和表格，画图另需 Matplotlib 和 Droid Sans Fallback 字体。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiments.long_training_retention.task_gaps
python -m experiments.long_training_retention.gap_figures
python -m experiments.long_training_retention.answer_paths
python -m experiments.long_training_retention.prefix_reference
python -m experiments.long_training_retention.path_figures
```

- [fixed_pairs.py](fixed_pairs.py) 使用 32 条种子 11 的顺序轨迹和 4 份训练量相同的混合终点。固定预算均沿用原主表的严格计分与解码。原始文件由各运行记录中的 `run_dir` 给出。在具备模型分词器、基准和原始预测的运行环境，先用 `python -m experiments.long_training_retention.fixed_pairs` 复算 [fixed.csv.gz](report/learning-gaps/fixed.csv.gz)。逐项核对配置、数据暴露次数、监督 token、优化步数、输出摘要、题号和原始分数。每行按同一题给出该任务开训前、刚学完、最终和同预算混合分。各组首项是二值题，冻结底座在首项上的得分均为零，因此核验零总分和题号后首项的每道题都为零。后续各项的开训前分数均从上一阶段的逐题预测复算。四项整串匹配去首尾空白仅作敏感性分析。每种顺序方法使用同一混合终点，不重复计作新训练。
- [task_gaps.py](task_gaps.py) 汇总固定预算的 188,704 条数值，以及 64k 及以上有同环境即时与终点读出的 15 条 Multi-depth Fisher 和 7 条静态 InfLoRA 轨迹。后两组分别复用 [observations.csv.gz](report/observations.csv.gz) 的 32,261 行和 [items.csv.gz](report/inflora-budgets/items.csv.gz) 的 16,166 行。合计 237,131 条配对行，生成 [54 组汇总](report/learning-gaps/summary.csv)与 [490 行逐任务比较](report/learning-gaps/tasks.csv)。数字中含同一题在不同预算或方法下的重复观测。原机缺少 InfLoRA 阶段时只在覆盖表中展示终点，不填入分解表。
- 在每一组中，M 为混合终点，A 为顺序即时分，P 为同一环境顺序终点，S 为原机顺序终点。M − S 等于 M − A、F = A − P 和 drift = P − S 之和。高预算 Fisher 的 M 和 A 来自不同设备。固定预算和原机 InfLoRA 的 S 与 P 共用预测。所有分差先逐题配对再按任务平均。二值任务单列失答与新增答对题数。高预算 TRACE 的空白检查还去除 ScienceQA 预测开头的空白，其他任务处理同原归档。
- [Fisher 与无 Fisher](report/learning-gaps/fisher.csv) 及 [72 行逐任务结果](report/learning-gaps/fisher-tasks.csv)对照相同的每阶段新增秩 8 分支。所有列均为启用保护减关闭保护。`pre` 为开训前，`learn` 为同一题的 A 减开训前分。每一次提示簇重抽中，配对两种方法和所有时点。保留初始时点和即时分的相关性。按任务取均值后，各组满足 ΔA = Δpre + Δlearn、ΔP = ΔA − ΔF、ΔF = Δloss − Δgain。图中的净损失减少为 −ΔF。
- [gap_figures.py](gap_figures.py) 从上述表读取区间及点估计。前八页为 256k 的汇总与逐项，最后两页为固定预算下的普通 LoRA 和控制分支数的 Fisher 对照。
- [answer_paths.py](answer_paths.py) 对同一道题的 M、A、P 枚举八种得分组合。逐题核对原分、终点两侧的正差，逐任务核对净差、失分和得分。按任务等权先求各项均值，再求占比，分母为混合侧的正差。固定预算另列二值任务上两种顺序方法共同答对的题目和后续失答数，按题数相加。[组合定义和结果](report/learning-gaps/paths.md) · [分项数值](report/learning-gaps/paths-by-task.csv) · [二值题对照](report/learning-gaps/binary-by-task.csv)
- [path_figures.py](path_figures.py) 绘制[逐题正负分差](report/learning-gaps/paths.pdf)。前两页为固定预算和 256k 汇总，后七页为 256k 各方法、底座及基准下的全部任务。
- [逐题选择已有回答](report/learning-gaps/paths.md)中，`best_AP` 逐题取即时和末阶段分数的最大值。静态 InfLoRA 的七条完整高预算轨迹还有 `best_after_A`，从刚学完到最终的每个阶段取逐题最大值。后者由 `paired_history.py` 从相同提示的全矩阵生成，存入 [items.csv.gz](report/inflora-budgets/items.csv.gz)。两者都用未舍入分数。M 减逐题最高分后的区间按相同提示簇重抽。没有完整的中间读出时，相关列为空。

## 只混合已见任务的参照

[五档、每档十项的 M、C、A、P](report/learning-gaps/prefix.md) · [12,800 条逐题记录](report/learning-gaps/prefix-items.csv.gz) · [配对区间和剔除项](report/learning-gaps/prefix-by-task.csv)

[prefix_reference.py](prefix_reference.py) 只处理 Ouro CRG，有五档完整前缀混合训练。默认从入库的数值重算。若需复核原始归档，沿用上节的 `52575cc` 和本地原始数据，运行以下命令。

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m experiments.long_training_retention.prefix_reference --from-archive
```

每个预算重新核验静态 InfLoRA 的 100 个阶段与任务组合。混合参照对阶段 1 至 9 只重评当期新任务，每档九个单元，含主评与重放。各阶段核对任务、题号、权重摘要、训练回执、步数、样本暴露和监督 token 数。第十阶段复用已归档的全任务混合分，末项 C 直接等于 M。64k 及以上的各项 M、A、P 逐题与已发布阶段表交叉核验。每档使用 2,560 条开发题，五档重复使用相同题目。

前缀训练的样本安排来自[动机实验的方法文档](https://github.com/ivowang/LoopLoRA/tree/52575ccb4d9ad397fe16dc1914c8abca2402f30a/docs/studies/inflora-scaling)。此处复算分数，不重跑训练，不在不同前缀之间沿用模型。各项的 20,000 次提示簇重抽对 M、C、A、P 配对，种子按任务固定，与原高预算表一致。逐项剔除仅改变计分列。

## CRG 的逐题历史与倒水题动作

[分组定义与结果](report/learning-gaps/crg-histories.md) · [逐任务数字](report/learning-gaps/crg-histories.csv) · [共同答对题](report/learning-gaps/crg-overlap.csv) · [首次不可达位置](report/learning-gaps/jugs-actions.csv)

从主分支的数值表直接复算，只需 CPU。最后一行会重绘逐题对照和前缀参照的图，包含 [CRG 单页图](report/learning-gaps/crg-histories.pdf)。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
study=experiments.long_training_retention
python -m "$study.crg_histories"
python -m "$study.jug_actions"
python -m "$study.path_figures"
```

- [crg_histories.py](crg_histories.py) 合并九条轨迹的 126,720 条逐题读出。各任务从第一个已完成的边界开始，至最后一个边界。每条轨迹共 55 个任务与阶段组合。固定预算档内，按顺序核对同题的 M、A、P、提示簇和中间阶段分数。从 [InfLoRA 的 46,080 条中间读出](report/learning-gaps/crg-inflora-intermediate.csv.gz)与 [Fisher 的中间读出](report/intermediate-items.csv.gz)取当期任务和末阶段之间的部分。静态 InfLoRA 的逐题最高分与原有归档逐项核对。每个任务的 `stages` 包含刚学完和最后时点，末任务只有一个时点。
- [jug_actions.py](jug_actions.py) 使用两个底座各五份输出，混合终点和第 7 至 10 项完成后的 InfLoRA。每份均为相同的 256 道开发题。原始动作和提示保留在既有归档。[逐题编码](report/learning-gaps/jugs-items.csv)中 −1 表示终态正确，0 表示列表长度不足，正数表示给定实际动作总数后首个使剩余步数不足的动作位置。`_length` 表示动作数，`_matches` 为解析后的动作列表是否等于参考答案。动作表的 `left_first` 是左对、右错且右侧从第 1 步后已无法在剩余动作内答对的题数，`right_first` 反向。无前缀的列是两者的差。原生评分按最终水量判定成功。
- 从固定的 `52575cc` 和本地原始开发集核验原始答案时，先给 `crg_histories` 加 `--from-archive`，再给 `jug_actions` 加同一选项。前者重算五条静态 InfLoRA 轨迹、核对主评与重放并提取中间读出。后者复算倒水题的最短步数和所有动作前缀的可达性，检查原判分、同题配对、回答格式和终止条件。两者均不加载模型。

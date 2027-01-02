# 顺序、更新频率和训练量

[实验登记](../../docs/empirical_study/order-scale/protocol.md) · [训练和评测命令](../../docs/empirical_study/order-scale/runbook.md) · [训练反馈](../../docs/empirical_study/order-scale/training-signals.md) · [外部任务](../../docs/empirical_study/order-scale/transfer.md) · [逐题复现](../../docs/empirical_study/order-scale/reproducibility.md) · [第一阶段](../posttraining/README.md)

这个目录沿用热身、训练池和判分程序，在独立输出目录内比较第二阶段的 60 条训练轨迹。`design.py` 给出学哪些题和共享哪些前缀。`train.py` 写入每步记录，`audit.py` 在 CPU 上检查并重判采样，`tracking.py` 只处理训练标量。`evaluate.py` 生成和独立评分，主分析只使用原生四轮的贪心预测。

## 两种核查

1. 有原始本地结果时，使用训练环境从头核验来源并重新提取匿名计数。每个出现的训练组都必须完成训练审查，生成与评分须有原始文件、版本、引擎、权重和重判回执。首个热身状态与第一阶段的固定设置解码逐 token 对照。
2. 在只有 Git 仓库的机器上，用 Python 3.11 以上和 NumPy，根据配对计数重新构建比较表。这个核查无需模型、GPU、SwanLab 或用户目录。它只核对已发布数据间的关系。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES=''
"$vp" -m experiments.order_scale.extract --check
"$py" -m experiments.order_scale.rebuild --check
"$py" -m experiments.order_scale.order_variance --check
"$py" -m experiments.order_scale.branches --check
"$vp" -m experiments.order_scale.transfer_source --check
"$py" -m experiments.order_scale.transfer --check
"$py" -m experiments.order_scale.reproducibility --check
"$py" -m experiments.order_scale.retrain --check
"$py" -m experiments.order_scale.figures --check
```

发布后可在普通机器上直接运行 `python -m experiments.order_scale.rebuild --check`。另报[技术重复](../../docs/empirical_study/order-scale/retrain.md)。`figures` 需要 Matplotlib 和中文字体，版本与字体不同时去掉 `--check` 重新绘图。在封存前查看完整子集，可在提取时指定 `--seeds 211 --targets sft --output "$OS_ROOT/audits/211-sft"`，重算时使用相同种子和目标并将 `--output` 改为 `--folder`。单一目标和单一种子的结果不覆盖主发布目录。

## 表和计数口径

- `states.csv` 每行对应一个独立读出状态，`index` 从零开始。`scores.csv` 含各面板的正确数、辅助计数、输出成本和归档摘要。`anonymous-items.csv` 以题干及选项多重集为单位，合并相同的判分轨迹。`n` 是这种轨迹对应的组数。每个组通常只有一道题，双题组中每个字段内的两项用竖线分隔。`score` 和 `aux` 是十六进制字符串，按字节解码，每字节的最低位在前。每位对应 `states.csv` 的同一行。选择题的辅助位是是否选择 A，`first_gold` 标记正确答案是否为 A。开放生成的辅助位是是否达到长度上限，`first_gold` 设为 −1。没有原始提示、回答文本或问题标识。MMLU-Pro 有 11,716 个单题组和 158 个双题组。
- `paths`、`endpoints`、`means` 分别为每个完整调度按 0、64、128、192 步的读出，每个种子和预算的结果，以及各配对种子的等权结果。`mean` 列是数学、代码、指令等权的百分数。`blocked` 为六序等权，`last_X` 为最后学习 X 的两序等权。每个实际终点等权参与自己所属的逻辑对比。
- `effects` 记录百分点差和区间。`budget` 表示正式更新次数，乘 12 得独立问题数。`192-48` 是两个配对差相减。`order-range` 的极值针对本次六种顺序，末项跨度比较三个末项各自的均值。`within_last_mean` 为各末项两序的绝对差再取平均。`shared-first` 比较共享首段的两种次序，记录第二段结束时的差及最后一段中差值的变化。
- `own-stage`、`adjusted-stage` 保留分块各域及三域合计的正确数。`relative_pre` 是本域开始前相对同一步混合的差，`relative_gain` 是训练本域期间相对混合的净变化，`relative_later` 是之后相对混合的净变化。三者相加得到最终差。相同步数下两组见过的每域题数可能不同。`positions` 和 `position-effects` 在某域排第 1、2、3 时分别汇总。`trajectories` 计逻辑轨迹。每个种子的两个同首域排列在首域结束时只有一份实际权重。`final_order_diff` 始终是两个顺序的最终分差。
- `tradeoffs` 将本域刚学完和完整混合终点相减，随后加上串行在该域刚学完到最终状态的变化。即时分由三个不同时间的检查点组成。只在第三个领域，刚学完即最终。
- `warm-change` 是从同一热身状态到某状态的得失。`warm-outcomes` 以热身对错和选择题的误选类型划分，在各组内统计串行或轮换与混合各自独对的数量。`wins`、`losses` 和 `difference` 用完整面板作分母，故可相加。`first-choice` 用相应金标条件作分母，记录选 A 的比例。`subgroups` 分列指令约束数量及 14 个 MMLU-Pro 学科。指令四约束组只有 4 题。

## 外部任务和种子间差异

[留一训练种子预测](../../docs/empirical_study/order-scale/ordervariance.md)只依赖主评测匿名表。`order-prediction` 给出未知顺序、只知首域、只知末域和已知完整顺序的均方根误差。`order-covariance` 给出六个排列的方差和跨训练种子协方差。两种分组各自分解为组间和组内。只有训练随机性被留出。

`transfer_source` 仅在持有完整本地结果时需要。`transfer` 仅用已发布的 `tables` 和 `external` 中的两套原始计数重建。先核对两个目录共有的 19 个模型摘要。在 `external` 中，十项任务的 `anonymous-items` 每行给出同类跨训练结果的计数，位序遵循该目录自己的 `states`，`aux` 表示 ARC 测试集是否选 A 或其他任务是否达到长度上限。第十一项 MMLU-Pro 引用主比较。`accuracy` 记录热身、各训练和相对热身的对错变化，`effects` 按题统计两组的单侧正确数，`seed=all` 行的 `n` 计种子和题的组合，`questions` 为不同题数。`reordered` 单独看 MMLU-Pro 的 158 个双题组。

`reproducibility` 也只依赖公开计数。`tables/seed-rates.csv` 逐个种子列出各侧独对数、净差与对错不同率。`tables/seed-replication.csv` 每个对比 4 行，先列 3 个种子对，再列平均。`u` 有两种相等的算法，分别为同向改判比例 `same` 减反向 `opposite`，以及不同种子跨调度对错不同率 `between` 减同调度不同率 `within`。后一张表的 `matched` 对一对种子内的两个同种子调度差异率取平均。`mean_shift` 和 `heterogeneity` 之和为 `u`。`readout=A` 仅在选择题中把对错换成选 A 与否。

## 不确定性

`inference.py` 先在同一题上计算相应调度、种子和顺序的配对差，再在题目维度重采样 10,000 次。三领域均分按域分别采样再等权，MMLU-Pro 主结果按独立 ID 计数，`mmlu_grouped` 先在重复组内平均。使用 NumPy 默认随机数生成器，种子 20270102，按离散差值的直方图做多项抽样，取 2.5% 和 97.5% 线性分位数。三个训练种子的数值另列。训练顺序和种子不在此次抽样中变化，区间按每项比较分别计算。全部分解先用未舍入数据进行，再写入表格。

[调度差的同时区间](../../docs/empirical_study/order-scale/closeness.md)可从完整公开面板复核。运行 `OPENBLAS_NUM_THREADS=1 python -m experiments.order_scale.closeness --check`。每种目标、每个读出以题为单位共同抽样，生成 `closeness.csv`。`deficit` 是所有指定条件中最大的落后分数，若全部领先则为零。`absolute` 为最大绝对差。`worst_seed_mean` 是先逐个训练种子求最大落后再平均的描述值。`boundary_order` 和 `boundary_task` 保留最小差对应的第一个调度或任务，即使所有差为正也记录。

[同首域后续顺序对照](../../docs/empirical_study/order-scale/branches.md)从 `states.csv` 和 `anonymous-items.csv` 重建。绘图前先运行 `python -m experiments.order_scale.branches`。`branch-cells` 记录每种组合，`branch-history` 分层合计并核验路径计数，`branch-directions` 对所有题重建同一分支领先和交替领先的方向。`pooled` 合计三种子计数。`same` 与 `cross` 分别等权平均三对同种子、六对异种子。

## 输出预算、同题得失与判题类型

[预先定义的计算](../../docs/empirical_study/order-scale/answer-budget.md)只需要已有的 18 个正式终点及其重判回执，分别抽取三项开发和九项开放外部任务。与 `extract`、`transfer_source` 一样，提取时使用 `env.sh` 及 vLLM 训练环境 Python。重算仅需要 NumPy。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
"$vp" -m experiments.order_scale.answer_budget_source
python -m experiments.order_scale.answer_budget
python -m experiments.order_scale.answer_budget --check --cross-check
python -m experiments.order_scale.answer_budget_figures
python -m experiments.order_scale.answer_budget_figures --check
```

已有结果时，第一条 Python 命令加 `--check` 进行私有记录核验。公开表图复算使用两条带 `--check` 的命令。`--cross-check` 在主结果与外部成绩全部发布后核对双向结果、触顶的联合频数、题面摘要与重判回执。

`answer-budget/tables/patterns.csv` 的 18 个字符按种子（211、307、401）、目标（sft、rl）、调度（MCI、RR、MIX）依次排列，调度变化最快。`pqrst` 表示首次进入 128、256、512、768、1,024 生成量档位的最终通过回答。`i e w` 分别是无效答案、执行失败、正常提交但错误。大写表示解码原因为长度上限。每行保留匿名联合频数，不发布题面、ID 与回答。

`rates` 是预算内通过比例，`verdicts` 是终止方式和原始判决的交叉表，`contrasts` 是配对分差与得失。`change` 为对所有种子、问题等权的百分数或百分点，`count` 为有符号或无符号配对计数，`n` 统计训练种子和题的组合。`both_512` 表示最终都通过且仅单侧生成长度不超过 512 时的净差，`short_minus_final` 为 512 档相对末档的分差变化。`win`、`loss` 是左侧独对与右侧独对，失败类型来自另一侧的原始记录。开发均值按三域分别重采样后等权汇总。

## 选择 A 与跨学科预测

[计算方案](../../docs/empirical_study/order-scale/letter-calibration.md)与[首先得到的单种子结果](../../docs/empirical_study/order-scale/review-211/README.md)分别记录。已发布的单种子表图用下列命令复算。

```bash
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m experiments.order_scale.letter_calibration --review --check
python -m experiments.order_scale.letter_figures --review --check
```

完整 163 个状态齐备后，去掉 `--review` 即可复核全部调度和跨学科预测。首轮生成表图去掉 `--check`。单种子输入用 `extract.export` 导出，顺序为 `start`、种子 211 的 SFT 三种终点、GRPO 三种终点。各自按 MCI、RR、MIX 顺序。和主结果复用相同权重、相同答题文件，无新增观测。私有核查在 `env.sh` 环境下执行。

```bash
CUDA_VISIBLE_DEVICES='' "$vp" - <<'PY'
from experiments.order_scale.extract import export
from experiments.order_scale.letter_calibration import REVIEW
from experiments.order_scale.transfer import endpoint_keys
export(endpoint_keys()[:7], REVIEW, True)
PY
```

`letter-parts.csv` 中的 `gold_A`、`error_A`、`other` 是三类互斥的独对。`either_A` 为前两类合计。`won`、`lost` 是左侧、右侧独对题数，`net` 为两者之差。完整表中 `letter-predictions.csv` 保留 14 学科的留出值，`input` 为校准学科选 A 频率的相对值，`observed` 为目标学科的相对正确率。`zero`、`history`、`frequency`、`labelled` 分别为零、历史同调度、校准学科选 A 频率和校准学科实际相对正确率四种预测。`letter-errors.csv` 中 `topic_rmse` 先按学科平方再加权，`pooled_rmse` 先合并各学科差值再平方。`letter-contrasts.csv` 记录三项调度差的留出预测和实测。

## 任意单个训练种子与三种子合计的对照

`python -m experiments.order_scale.outcome_view --output "$OS_ROOT/audits/paired-full.json"` 从完整匿名面板生成 88 组调度与 MIX 的配对统计。程序按训练目标、步数、策略和种子索引。各项依次为三领域合并、数学、代码、指令、ARC 开发集、MMLU-Pro，每项保留总题次、左侧独对、MIX 独对、共同答对、分差的 95% 区间两端。末项单列 MMLU-Pro 的三类净题次（正确项为 A、错选 A、其他）。三领域在每域独立抽样，合计时同题的三个训练种子一并抽取。所有合计差值和区间与 `effects.csv` 逐点比较。加 `--review` 可只复核 211 的四个比较。

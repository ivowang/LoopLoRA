# 复算训练题的组内奖励差异

[诊断方案](../../docs/empirical_study/order-scale/training-signals.md) · [调度与预算](../../docs/empirical_study/order-scale/protocol.md) · [上游核验](../../docs/empirical_study/order-scale/runbook.md)

MCI 按数学、代码、指令三域分块训练，RR 逐步轮换，MIX 同批混合。每题的 8 次 GRPO 采样构成一组。答对 1 至 7 次记作有区分信号。全错或全对时，组内标准化的奖励优势为零。这个分类不衡量净梯度、学习收益或因果效应。

## 用公开计数复算

在仓库根目录用 Bash 运行。默认目录为 `docs/empirical_study/feedback-signal`。只需其中的 `counts/` 及本仓库代码。CSV 只依赖 Python 标准库。绘图还用到 Matplotlib 和中文字体，本机使用 Droid Sans Fallback。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
py=/root/miniconda3/bin/python
"$py" -m experiments.feedback_signal rebuild --check
"$py" -m pytest -p no:cacheprovider -q experiments/feedback_signal
```

`--check` 逐字节比对结果。环境或字体不同时可加 `--no-plots` 只核对 CSV。省略 `--check` 会重新生成。用 `--input 目录` 指定含有 `counts/` 的目录，`--output 目录` 可将复算结果另存。测试用合成数据，不读取真实训练内容。

## 从审计回执提取

先完成上游封存和独立重判。第一条提取命令仅检查种子 211 的 MCI、RR、MIX 完整终点，可加 `--with-sft` 读取配对的三条 SFT 轨迹。第二条需要全部 60 条轨迹。已公开的 211 号种子核对目录可运行 `"$py" -m experiments.feedback_signal rebuild --input docs/empirical_study/feedback-signal/review-211 --check`。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES=''
"$py" -m experiments.feedback_signal extract --main-seed 211 --output "$OS_ROOT/audits/feedback-211"
"$py" -m experiments.feedback_signal extract
```

提取程序核对配置、封存摘要、重判覆盖、组文件哈希、逐步日志及共享前缀。用首条 GRPO 轨迹中的题目标识与领域重建登记的洗牌，逐步核对所有调度和目标。存在未解决的重判差异时停止。权重和原始采样由上游审计核验。上述三张表的提取器不读取题面、示范或回答，不导出题目标识、路径或逐题记录。

## 数据口径

| 输入文件 | 记录单位 |
| --- | --- |
| `counts/histograms.csv` | 每个种子、实际训练顺序、领域按域内题序每 48 题一行。`c0` 至 `c8` 是答对相应次数的题组数。`limit` 是触及长度上限的回答数，`tokens` 是生成 token 总数。`zero_`、`varied_`、`full_` 三组分别保留相应计数，另以 `_any` 表示至少一条回答触及上限的题组数。共享前缀只在父轨迹出现。 |
| `counts/paired.csv` | 192 步预算，按种子、领域、域内四等分段和同一道题配对。九个联合频数列的前项为 MCI 或 RR，后项为 MIX。`zero`、`varied`、`full` 分别表示全错、有区分信号、全对。 |
| `counts/work.csv` | 每条轨迹实际新增的 16 步一行，`end_step` 为逻辑步号。`tokens` 计示范或生成的回答 token，`inputs` 计每条回答的提示加回答长度减一之和。`active_us` 是该窗口逐步耗时之和，四舍五入到微秒。 |

`tables/` 中 `seed=all` 逐项累加计数，等题量下比例等于逐种子比例的均值。`domain=all` 合并三个等大领域。`groups` 按题组暴露计，同题跨种子可重复。重复暴露量不能当作独立样本量。`*_pct` 为百分数，`*_pp` 为百分点。

- `schedules.csv` 列出各预算和调度。全错、有信号、全对以题组数为分母，成功率、长度上限命中率和平均长度以回答数为分母。小、中预算的 MCI 分别来自 MCI16、MCI32 分叉，RR 和 MIX 取长轨迹前缀。`sft_tokens` 按匹配题目从完整 MCI 的纯领域窗口取得，再按对应窗口核对所有 SFT 轨迹总量。仅核对 GRPO 时此列为空。
- 三个 `_token_pct` 字段以全部生成 token 为分母，`zero_no_cap` 是没有任何回答达到上限的全错组数。前者与题组占比的差异反映各类回答长度不同，未将单个组的 token 数换算成运行时间。
- `quarters.csv` 的 `first`、`last` 是各领域内从 1 开始的题序，含两端。每档预算各自四等分。`positions.csv` 在完整实验中将六种分块顺序按领域所在首、中、末段分组。完整预算分块组学完该域的开发集读出位于 `64 × position` 步，终点在 192 步。每位置两序等权，首段共享前缀出现两次，`distinct_groups` 对这两份引用去重。
- `pairs.csv` 以全部配对为分母。`only_left_mix0` 与 `only_left_mix8` 表示仅左侧有信号时 MIX 全错或全对，反向同理。`changed_pct` 为两种单侧比例之和，`net_pp` 为仅左侧减仅 MIX。复算同时核对两侧三类边际数。
- `workloads.csv` 逐轨迹列逻辑全程和去除共享前缀的实际新增工作量，另按种子、顺序和目标汇总。RR 和 MIX 的小、中预算快照不重复计入工作量。`answers` 在 SFT 中计示范，在 GRPO 中计生成。`active_s` 只累计已封存的步骤时间，不含排队、启动、重试或独立审计。

## 采样拆半与换训练种子

[检验设计](../../docs/empirical_study/order-scale/signal-replication.md)。这项补充另用 9 条正式 GRPO 轨迹与 211 的 MCI 同配置重训。`repeat_report --from-files` 在本机额外读取压缩的训练采样，核对封存、调度、采样序号、胜次、长度和文件摘要，组合时只用按题匹配的二元分向量。未解决的重判差异会阻断提取。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES=''
"$py" -m experiments.feedback_signal.repeat_report --from-files
"$py" -m experiments.feedback_signal.repeat_report --check
"$py" -m experiments.feedback_signal.repeat_figure --check
```

[汇总目录](../../docs/empirical_study/order-scale/signal-replication.md)位于 `docs/empirical_study/feedback-signal/replication`。公开复算只用最后两行。省略 `--check` 生成新表或图。第二张表中种子按数值从小到大配对。

- `counts/paired-draws.csv` 按种子、领域和调度对提供题数。`x,y,both` 依次是同一题 8 对采样中左独对、右独对、两侧都对的次数。其余是两侧都错。完整画面可由这个直方图枚举 56 种单次配对和 70 种拆半。
- `counts/paired-seeds.csv` 在两个训练种子间按题匹配。`delta` 记左对次数减右对次数，`varied` 记左侧是否有组内差异减右侧是否有组内差异。两种计数表核对边际分布。另按各调度检查它在不同对照中的 0 到 8 次胜次分布是否相同。匿名表支持逐对分解，不能独立验证题目标识的绑定，也不支持推断三个种子同时朝同方向变化的题数。
- `tables/full.csv` 列每种子的真实 8 次组内差异。`k1` 表示单侧变化中只有一次成功或一次失败的数目。`tables/seed_pairs.csv` 的每个种子对按每题一次计。`first_only` 和 `second_only` 分别为前、后一个种子才有单侧变化的题数。`tables/directions.csv` 的 `pairs` 为有序比较次数。`single` 列两次单独采样的正确性差别，`half` 列互补的四次采样组各自的区分信号，`eight` 列相同训练题在两个不同种子下的八次采样组。无条件同向减反向为 `net_pp`。条件列用 `changed` 为分母。各域、每个种子或种子对内先算边际概率的乘积后平均，得到 `marginal_pp`。
- `tables/margin.csv` 按第一组有区分信号的一侧至少要去掉多少次采样才会失去这种性质分组，换种子后同向、反向、无单侧变化的比例以 `trials` 为分母。对任一侧全对或全错而另一侧有变化的组，`min(abs(delta),8-abs(delta))` 等于这个次数。双向计数覆盖 6 种种子有序配对。分母为 0 的条件概率留空。
- `tables/success.csv` 的 `mean_gap` 和 `single_change` 以百分制显示。`mean_square`、`between_draws`、`diagonal` 与 `tables/cross_success.csv` 中的乘积均为概率的二阶量乘 100，未转换成百分点平方。`repeat` 是同配置重训，只有一个种子，无跨种子列。

## 二元奖励与组内优势

[动机与定义](../../docs/empirical_study/order-scale/advantage.md)。在前述 `repeat_report` 的两张配对计数表生成后执行。另需 `211-rl-MCI` 两次训练各自的完整封存、核验及原始采样。命令里的 `--from-files` 会重新提取 10 条训练轨迹的配对奖励，核对 165 种两组二元奖励联合计数与实际优势函数，然后以 CPU 对每对重复训练的回答计算首次不同位置。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES=''
"$vp" -m experiments.feedback_signal.advantage_report --from-files
"$py" -m experiments.feedback_signal.advantage_figure
"$py" -m experiments.feedback_signal.advantage_figure --check
```

只有公开表时，使用 `python -m experiments.feedback_signal.advantage_report --check` 和最后一条绘图检查。完成 10 个终点重训的读出和核查后，另执行 `"$vp" -m experiments.feedback_signal.advantage_report --check --from-files --cross-check`，对照 `technical-repeat` 下的权重摘要、配置和逐步采样统计。`--cross-check` 单用时仅验证公开读出表、训练计数、一致的逐步 token 差异数、停止原因差异数和奖励差异数。

- `counts/repeat-steps.csv` 按训练步聚合，每步 96 个配对。程序核验每步三项计数可由 12 个 8 次采样组产生。`by_n` 表示前 n 个生成 token 内已不同的配对数，若某个序列是另一条序列的严格前缀，首个缺少的位置算作不同。`diff_ids` 逐串检查，`diff_stop` 单列停止原因。
- `tables/repeat-stages.csv` 的 `same_output` 要求 token 和停止原因都相同。`same_output_adv_only` 进一步要求奖励也相同但优势改变。`unchanged_output_pct` 的分母为全部相同回答，`all_pct` 用全部配对。首两步与其余数学步分列，`math` 仍为前 64 步整体。
- `tables/advantage.csv` 的 `only_adv` 只要求奖励不变，不要求回答相同。`count_share_pct` 计仅优势变化在所有优势变化中所占比例。`energy_share_pct` 按两组优势差的平方和计。零分母留空。`acquired`、`dropped`、`rescaled` 把奖励不变而优势变化的配对分成由零变非零、非零变零和非零但大小改变。

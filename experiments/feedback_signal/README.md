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

提取程序核对配置、封存摘要、重判覆盖、组文件哈希、逐步日志及共享前缀。用首条 GRPO 轨迹中的题目标识与领域重建登记的洗牌，逐步核对所有调度和目标。存在未解决的重判差异时停止。权重和原始采样由上游审计核验。此处不读取题面、示范或回答，不导出题目标识、路径或逐题记录。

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

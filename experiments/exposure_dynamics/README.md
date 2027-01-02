# 复算 Ouro × CRG 的同题分解

[结果与图](../../docs/empirical_study/exposure-dynamics/README.md) · [串行与混合分差](../../docs/empirical_study/serial-vs-mixed.md) · [原机实验](../../docs/motivation/protocol.md)

在仓库根目录运行。只使用 CPU，无需底座、训练语料、分词器和网络。复算数据需要 Python 3.11 或更新版本及 NumPy。绘图另需 Matplotlib 和中文字体。测试使用 pytest。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
python -m experiments.exposure_dynamics --check --no-plots
python -m experiments.exposure_dynamics --from-zip --check
python -m pytest -q -p no:cacheprovider experiments/exposure_dynamics
```

第一条 Python 命令只读匿名频数和原机发布表。第二条从公开 ZIP 重新提取频数，按字节核对全部表图。去掉 `--check` 可重新生成，`--output 目录` 可指定另一个输出目录。默认输入始终从仓库读取。表格按 UTF-8、LF 写出，百分数和百分点保留六位小数。空白比例表示分母为零。

本次制图使用 Python 3.13.12、NumPy 2.4.4、Matplotlib 3.10.9、DejaVu Sans 和 Droid Sans Fallback。Python 3.11.15、NumPy 2.2.6 的 CSV 核对结果相同。绘图程序也识别 Noto Sans CJK 等系统字体。字体或渲染版本不同可能改变 PNG 字节，可用 `--no-plots` 单独核对数据。

## 归档与核验

[提取程序](source.py)在本地解压。每个任务核对 256 个互异 ID 和有序列表的 SHA-256，与[开发集划分](../../docs/studies/peft-scaling-replication/splits.csv)一致才按相同位置连接。摘要使用原实验的 JSON 规范，按键排序、无额外空格、非 ASCII 字符转义。程序沿用归档的逐题判定，不重新生成或更换评分器。

| 记录 | 来源与复核内容 |
| --- | --- |
| 普通串行 LoRA | [阶段证据与归档](../inflora_scaling/plain/)按每个预算读取即时、终点和五档完整的已学任务成绩 |
| 静态 InfLoRA | [即时](../inflora_scaling/diagonal/)、[终点与原有中间阶段](../inflora_scaling/records/ouro-crg/)、[恢复的中间阶段](../inflora_scaling/extra/records/ouro-crg/)。4k、16k、64k 使用原方案已恢复的阶段。核对即时记录和同阶段证据的模型与回答摘要 |
| 两组串行共同检查 | 每组读取 351 个任务与检查点组合。五档每档 55 个，另四档每档 19 个，末项即时与终点只读一次。主评和重放分别核验压缩包、元数据和逐题记录的摘要，要求对应同一模型与同一份有序回答，核对命中率、格式及终止字段 |
| 混合 LoRA | 从[全任务原始归档](../../docs/motivation/archive/looplora/ouro-crg/report/records.zip)读取 90 个任务与快照组合。核对[原生重放比较](../peft_replication/diagnostics/ouro-crg-dynamic/comparison.csv)中原始记录与原生记录共有字段的摘要、变化计数及[混合对照](../inflora_scaling/controls/ouro-crg.csv)的检查点、文本摘要、ID 和得分。未重解码原生 token |
| 公开表复核 | [汇总程序](report.py)对照原机[逐项表](../../docs/studies/motivation-handoff/archive/tasks.csv)、[均分](../../docs/studies/motivation-handoff/archive/exposure.csv)、[逐题得失](../../docs/motivation/tables/ouro-crg/changes.csv)和[阶段表](../../docs/studies/motivation-handoff/archive/prefix-tasks.csv)。核对两侧边际、即时和终点命中、得失、格式及长度计数，以及五档各已学任务的阶段命中 |

## 三张匿名输入表

以下三张表各自覆盖同一批开发题的不同切面，不能跨表累加。每个 `count` 是该行完整状态组合对应的题数，未列组合频数为零。表内不含题目 ID、题面、模型回答或 token。方法 `plain` 为普通串行 LoRA，`inflora` 为静态 InfLoRA，`mixed` 为批内混合 LoRA。预算为十项合计的样本暴露量，重复计入。

| 文件 | 分组与状态 |
| --- | --- |
| [joint.csv](../../docs/empirical_study/exposure-dynamics/tables/joint.csv) | 每档每任务一组。列出混合终点、两种串行各自即时与终点的正确性，以及串行终点是否格式无效、是否因长度上限停止。所有标记取 0 或 1 |
| [windows.csv](../../docs/empirical_study/exposure-dynamics/tables/windows.csv) | 按串行方法、预算对、任务分组。左、右各有即时和终点正确性及两个终点标记。包含八个相邻窗口和 16k → 256k，均在同一题上配对 |
| [paths.csv](../../docs/empirical_study/exposure-dynamics/tables/paths.csv) | 按串行方法、预算、任务分组，保留混合终点和串行逐阶段判定序列。只含完整五档。`path` 必须按字符串读取并保留前导零。从所属任务结束到第十项结束，每位对应一次检查，1 表示正确。第七项的 `1010` 依次为对、错、对、错 |

## 五张派生表

`task` 为原任务名时对应一项开发集。`first9` 为前九项 2,304 题，`all10` 为含末项 2,560 题。单项各 256 题，完整题集的题目等权均值也等于任务等权均值。共同即时正确题数随任务变化，合并时每题权重相同。

- [endpoints.csv](../../docs/empirical_study/exposure-dynamics/tables/endpoints.csv) 的 `both/lost/gained/neither` 依次是串行即时和最终两端对、对变错、错变对、两端错。`loss_pct` 为丢题除以即时答对题数。`lost_invalid_length` 是丢题中两种标记的交集。`mixed_only` 与 `serial_only` 按串行即时答对或答错再分为 `_i1`、`_i0`。串行独对减混合独对按即时状态分为 `delta_i1` 与 `delta_i0`，二者之和为 `final_minus_mixed`。
- [matched.csv](../../docs/empirical_study/exposure-dynamics/tables/matched.csv) 的左右两侧对应小到大预算，或同档普通 LoRA 到 InfLoRA。两侧即时答对题数为 `left_risk/right_risk`，交集为 `shared`，左独有为 `exited`，右独有为 `entered`。`shared_left_only` 和 `shared_right_only` 统计交集中只在一侧丢掉的题，`shared_both` 和 `shared_neither` 统计两侧均丢和均未丢。交集中右侧丢题数减左侧为 `shared_delta`，`entered_lost` 减 `exited_lost` 为 `turnover_delta`，两项之和为 `lost_delta`。`shared_delta_pp` 只用交集作分母。`shared_unflagged` 要求交集内两侧终点都格式有效且正常停止，`unflagged_delta` 与 `flagged_delta` 相加得到 `shared_delta`。
- [timing.csv](../../docs/empirical_study/exposure-dynamics/tables/timing.csv) 的 `lost_after_recovery` 是丢题中恢复后又错的数量。两端对分成 `kept_after_recovery` 和 `always_correct`，两端错分成仅在中间答对过的 `transient_only` 和观测期间一直错的 `never_correct`。后两类中混合终点答对的题另列为 `mixed_only_transient`、`mixed_only_never`。
- [stages.csv](../../docs/empirical_study/exposure-dynamics/tables/stages.csv) 的 `stage` 为新学完的任务序号，`task=previous` 汇总该阶段前已学完的各项。`lost_now/gained_now` 数相邻两次观测间所有对变错和错变对。`first_miss_lost/last_exit_lost` 只看即时对而最终错的题，分别记在该题第一次和最后一次从对变错的阶段。两列各自跨阶段求和都等于最终丢题数。
- [omissions.csv](../../docs/empirical_study/exposure-dynamics/tables/omissions.csv) 固定排除末项，再从前九项去掉 `omitted` 指定的一项。每次在剩下八项上重算。`left_method=mixed` 时报告右侧串行方法减混合的终点差、混合独对数及其中串行即时对的占比。其余各行报告共同题及进入与退出的分解，方向与 `matched.csv` 一致。与该比较无关的列留空。

[区间程序](analysis.py)对每个比较用独立初始化的 NumPy 随机数生成器，固定种子 20270102。每项保留题数和配对，将逐题差值归为 +1、−1、0 三类，按观测频率作多项抽样。这与在任务内成对有放回抽题、再统计各类题数等价。每次合并分子后除以总题数，重复 10,000 次，取升序第 250 和 9,750 个值。终点差用全部题，丢题率差用共同即时正确题。区间按比较单列，不构成同时区间。

[绘图程序](figures.py)直接使用重建后的派生表。[合成计数测试](test_analysis.py) · [归档与边际测试](test_source.py) · [公开表图重建测试](test_public.py)

## 配对到同一任务集合

[假设与口径](../../docs/empirical_study/exposure-dynamics/prefix-protocol.md) · [五档结果](../../docs/empirical_study/exposure-dynamics/prefix-results.md)。沿用原有五档、前九项和十项的定义。`prefix_source` 从仓库归档中核对另 45 个混合前缀的训练记录、摘要、开发题排列、原判与重放。所有检查均只读 CPU。输出到同一个 `tables` 和 `figures` 下，文件均以 `prefix-` 开头。

```bash
python -m experiments.exposure_dynamics.prefix --from-files --check
python -m experiments.exposure_dynamics.prefix --check
python -m experiments.exposure_dynamics.prefix_figure --check
```

第一行从归档逐题复核，第二行使用 `prefix-paths.csv`、`prefix-triples.csv` 和同目录已发布的逐题频数，第三行重画三幅图。去掉 `--check` 生成相应输出。

- `prefix-paths` 的二元串从本项学完的阶段开始，依次写到第十项。串行是同一训练轨迹，混合每项数对应独立训练。`prefix-triples` 为同一题普通串行、InfLoRA、混合在对角线和终点的六个二元判定。两张计数表均按相同状态聚合，不含题目或 ID。
- `prefix-gap` 的 `first_gap` 为同进度差。`final_gap = first_gap + serial_change - mixed_change`。`serial_via_mixed` 表示只有混合侧改变，终点串行独对。`via_both` 表示双方由相反的判定换为相反方向。`prefix-cells` 逐项列出全部 16 种状态。`prefix-stages` 把终点替换为第 k 阶段，分别计已见的前 k 项和前 k−1 项。`prefix-omissions` 删去一个旧任务后复算。
- `prefix-agreement` 按三组起点都对或都错分层，终点组合 `final_xyz` 的顺序为普通串行、InfLoRA、混合。`_change` 允许其他组也改变，`_alone` 限定只有该组改变。

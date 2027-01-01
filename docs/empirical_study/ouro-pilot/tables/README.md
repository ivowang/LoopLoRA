# 结果表字段

[实验方案](../../ouro-pilot.md) · [复现](../reproduction.md) · [逐项观察](../observations.md)

在 `empirical_study` 上用 [report.py](../../../../experiments/posttraining/report.py) 从题目级私有证据生成。运行中只出现已封存的表和面板。`start` 表示共同热身结束。实验名后缀为正式训练更新次数。`seq` 表示串行，`mixed` 表示每批混合，`rl` 表示在线 GRPO。`if` 是约束遵循。`depth` 始终是推理时读出深度。

| 文件 | 内容 |
| --- | --- |
| [evaluations.csv](evaluations.csv) | 各检查点、读出、协议与套件的逐题汇总、生成量、时长和核验哈希。`score` 为百分制，`success` 为通过条数。`length` 为平均 token 数，`truncated`、`invalid`、`empty` 是各自占比，原因可能重合 |
| [changes.csv](changes.csv) | 固定题目在相邻深度、时间窗口或起终点的判分转换次数。`lost` 为对变错，`gained` 为错变对 |
| [sample-depth.csv](sample-depth.csv) | 每题八次采样。`pass1` 为全体样本成功率，`pass8` 为至少成功一次的题目占比。`groups_j_of_8` 是恰有 j 次成功的题数 |
| [sample-changes.csv](sample-changes.csv) | 相邻深度的题内统计差。`first` 为后一轮，`second` 为前一轮。`valid` 表示未被判为无效答案，仍可能答错或执行失败 |
| [strata.csv](strata.csv) | 按来源、上游难度、类别或外部分组汇总。`low` 指发布方通过率不超过 0.625，`high` 表示超过该值 |
| [training.csv](training.csv) | 已复核的完整训练轨迹。以 `_s` 结尾的时长用秒计。`seconds` 从第一步开始到最后一步记录，包含中间存盘和中断时间。`active_s` 为每步计时时长之和。`tokens` 是回答 token 数，`inputs` 为因果前向的输入位置数 |
| [steps.csv](steps.csv) · [blocks.csv](blocks.csv) | 逐步日志和连续 16 步的统计。训练奖励及比例用 0 到 1 表示。评测 CSV 用百分制。`token_ce` 为单步按 token 加权的负对数概率，`loss` 为实际按样本归一化的优化目标 |
| [swanlab.csv](swanlab.csv) | 私有项目 `loora` 的回执摘要，逐标量与本地数据比对，只有完成且一致的记录才列出 |

测试面板按固定题集比较。`win`、`loss`、`tie` 分别表示第一组数值高于、低于、等于第二组的题数。对于无效或截断率，数值更高表示这种情况更多。区间为按题配对重采样的结果，不覆盖训练种子等其他变异。

`truncated_passes` 是触达生成上限但仍然通过的回答数。`without_truncated_passes` 将这部分回答的得分改记为 0，分母不变，供敏感性分析使用。初始深度图使用 `evaluations.csv` 的贪心单答和 `sample-depth.csv` 中 `upstream=all` 的分组统计。

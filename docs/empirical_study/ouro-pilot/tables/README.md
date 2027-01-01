# 结果表字段

[结果总览](../results.md) · [实验方案](../../ouro-pilot.md) · [复现](../reproduction.md) · [逐项观察](../observations.md)

主结果由 [report.py](../../../../experiments/posttraining/report.py) 从题目级私有记录生成。诊断另有独立的[数据核验与汇总程序](../../../../experiments/posttraining/README.md)。在 `empirical_study` 上运行 `python -m experiments.posttraining.check_public` 可用公开数据核对汇总和图表。`start` 表示共同热身结束。实验名后缀为正式训练更新次数。`seq` 表示串行，`mixed` 表示每批混合，`rl` 表示在线 GRPO。`if` 是约束遵循。`depth` 始终是推理时读出深度。

| 文件 | 内容 |
| --- | --- |
| [evaluations.csv](evaluations.csv) | 各检查点、读出、协议与套件的逐题汇总、生成量、时长和核验哈希。`score` 为百分制，`success` 为通过条数。`length` 为平均 token 数，`truncated`、`invalid`、`empty` 是各自占比，原因可能重合 |
| [changes.csv](changes.csv) | 固定题目在相邻深度、时间窗口或起终点的判分转换次数。`lost` 为对变错，`gained` 为错变对 |
| [paired-effects.csv](paired-effects.csv) | 终点同题配对。`first` 为串行，`second` 为混合，`diff` 为前者减后者。目标字段为 `rl_gap_minus_sft_gap` 时，两列分别为 GRPO 和 SFT 的顺序分差 |
| [interim-effects.csv](interim-effects.csv) | 第 64、128 步的开发题比较。字段与终点配对相同。两组的累计更新步数和提示总量相同，题目组成与领域暴露量不同 |
| [versus-start.csv](versus-start.csv) | 各条轨迹的终点相对同一读出下的共同起点。`first` 为终点，`second` 为起点，`win` 和 `loss` 分别为新增通过和不再通过的题数。与两终点间的差分开统计 |
| [stage-decomposition.csv](stage-decomposition.csv) | 进入对应窗口前、窗口结束和最终分数。`forward` 指起点到窗口前的变化，`gain` 是窗口内增量，`remaining` 是窗口结束后到终点的净变化。`forgotten` 只记对变错，`newly_correct` 只记错变对 |
| [stage-interaction.csv](stage-interaction.csv) | 在同一条训练轨迹内配对比较相邻读出轮数。`first` 为较深读出在 `begin` 到 `end` 步内的分数变化，`second` 为较浅读出在同一时间段的变化。`net` 覆盖起点到终点。三领域汇总只列共同的起终点窗口 |
| [depth-interaction.csv](depth-interaction.csv) | 配对比较相邻读出下的终点分差。`first`、`second` 为较深、较浅读出的串行减混合。目标交互行则比较两个深度的 GRPO 分差减 SFT 分差 |
| [gap-decomposition.csv](gap-decomposition.csv) | 串行和混合的窗口前分差、窗口内增益差、后续变化差，三项之和等于终点差。各区间按题直接计算，区间端点不可相加 |
| [cap-sensitivity.csv](cap-sensitivity.csv) | 对 `paired-effects.csv` 做同题重算，将达到长度上限的通过项改为零分。单步选项不受影响 |
| [initial-cohorts.csv](initial-cohorts.csv) | 原生四轮的开发题按共同起点八次随机采样中的通过次数分层。`none` 为 0，`variable` 为 1–7，`all` 为 8。分层后的起点和终点通过题数均用贪心单答计算 |
| [constraints.csv](constraints.csv) | 指令遵循的三个分母。`all_pass` 为全部约束通过的回答数。`per_question` 为先算每道题满足的约束比例再等权平均，与其他表的 `mean_constraints` 一致。`pooled` 为所有通过的约束数除以所有约束数。分项比例为百分数 |
| [sample-depth.csv](sample-depth.csv) | 每题八次采样。`pass1` 为全体样本成功率，`pass8` 为至少成功一次的题目占比。`groups_j_of_8` 是恰有 j 次成功的题数 |
| [sample-changes.csv](sample-changes.csv) | 相邻深度的题内统计差。`first` 为后一轮，`second` 为前一轮。`valid` 表示未被判为无效答案，仍可能答错或执行失败 |
| [strata.csv](strata.csv) | 按来源、上游难度、类别或外部分组汇总。`low` 指发布方通过率不超过 0.625，`high` 表示超过该值 |
| [training.csv](training.csv) | 已复核的完整训练轨迹。以 `_s` 结尾的时长用秒计。`seconds` 从第一步开始到最后一步记录，包含中间存盘和中断时间。`active_s` 为每步计时时长之和。`tokens` 是回答 token 数，`inputs` 为因果前向的输入位置数 |
| [domain-order.csv](domain-order.csv) | 从每步记录读取已核验训练组的实际题目序列，逐领域比对题目集合、次数和次序，列出一致的领域序列摘要和组数 |
| [steps.csv](steps.csv) · [blocks.csv](blocks.csv) | 逐步日志和连续 16 步的统计。训练奖励及比例用 0 到 1 表示。评测 CSV 用百分制。`token_ce` 为单步按 token 加权的负对数概率，`loss` 为实际按样本归一化的优化目标 |
| [swanlab.csv](swanlab.csv) | 私有项目 `loora` 的回执摘要，逐标量与本地数据比对，只有完成且一致的记录才列出 |
| [online-rewards.csv](online-rewards.csv) | 各优化步内按领域区分的训练奖励及全对、全错和有对有错的题目比例。`groups` 为该领域当步题数 |
| [rl-groups.csv](rl-groups.csv) | 在原始训练回答上重建的奖励构成、长度上限和去掉截断通过后的计数。`all` 含领域内全部 768 题，`q1–q4` 和 `t1–t3` 分别是四等分、三等分 |
| [rl-matched.csv](rl-matched.csv) | 按领域内题目对应，列出两组实际优化步范围、通过次数比较和只有一组拥有非零组内优势的题数 |
| [regrade.csv](regrade.csv) | 从保存的生成重新判分。`questions` 是题数，`n` 是回答数，`changed_score` 与 `changed_any` 分别是主分数和任意判分字段有差异的回答数 |
| [joint-counts.csv](joint-counts.csv) | 每个读出与任务的共同起点及四个终点五个二值通过标记，列全 32 种组合及频数。不能用来对齐不同读出深度的题 |
| [gap-sources.csv](gap-sources.csv) | 按起点是否通过拆开终点分差。`new` 与 `kept` 对应起点未通过和已通过。`net` 为串行减混合的净题数。`different` 为两个终点主判分不同的题数 |
| [folded-weights.csv](folded-weights.csv) | 从模型和适配器独立在 CPU 合并 QKV 的校验值。记录每个模型状态与配对解码和单独探针比对的次数 |
| [replay-observations.csv](replay-observations.csv) | 严格复核报出过差异的面板记录。`changed_score` 只比较主分数，`changed_any` 包括辅助字段 |
| [decode-repeats.csv](decode-repeats.csv) | 原生四轮的开发复跑。`tokens_changed` 为整条 token 序列不同的回答数。`gained` 和 `lost` 分别指相对首评新增通过和不再通过。`position` 为进程中的模型加载次序 |
| [decode-gaps.csv](decode-gaps.csv) | 复跑版本内两种调度的净分差。`discordant_from_primary` 为两组共 576 条三领域回答中相对各自首评判分改变的条数 |
| [decode-patterns.csv](decode-patterns.csv) | 每一组目标、步数和开发任务下，首评、换卡、正序和逆序解码的同题通过组合与题数。只列非零频数。可从中重算每一版的分数和跨版本的重复程度 |
| [decode-history.csv](decode-history.csv) | GRPO 第 128 步的进程内 ARC 探针。`vs_first`、`vs_repeat` 为与首评、换卡结果选项不同的题数。`schedule` 包含空调度，`nonempty` 只计非空调度 |
| [numeric-check.csv](numeric-check.csv) | 数值控制的六个归约事件与输出摘要。`primary`、`native`、`forward`、`reverse` 分别是与首评、换卡、正序和逆序的输出差异数。`change` 为空表示观察，0 表示全 1024，1–6 为单独改用 512 的事件编号 |
| [native-redecode.csv](native-redecode.csv) | 从头重新生成的原生四轮开发集与首评的逐面板差异。对应复跑表中的 `native`，不重复计算 |
| [fixed-decode.csv](fixed-decode.csv) | 107 个固定归约设置面板的成绩、用量、输入、输出和验证摘要。`primary` 为原始通过数。`control_match` 仅填三个独立控制有覆盖的面板 |
| [fixed-human-audit.csv](fixed-human-audit.csv) | 固定版 HumanEval+ 的 12 份记录。`first` 和 `additional` 为初次和追加复判，`timing` 为单独计时，`serial` 为五组依次运行的统一复判。`receipt_sha` 来自各次本地回执，`signature` 标识相同输入和判分版本。计时记录沿用对应输入的签名，未作为标准复判回执 |
| [fixed-effects.csv](fixed-effects.csv) | 固定设置下的各步调度差与两目标分差之差，附首评成绩。`gap_change` 为固定设置的分差减去首评分差 |
| [fixed-pairs.csv](fixed-pairs.csv) | 令每题在某版的通过差为串行减混合。`first` 和 `second` 分别为固定版和首评的通过差。`win/loss/tie` 为此差上升、下降、持平的题数。`seq_stable` 与 `mix_stable` 为两版均仅该组通过。`reversal` 为仅一组通过变成仅另一组通过 |
| [rules-coverage.csv](rules-coverage.csv) | 三个指令题集与热身、正式训练及二者并集的规则和规则组合重合度。`all_known` 为每条规则标识符均见过的题数。`same` 要求训练题的整个标识符多重集相同 |
| [rules-counts.csv](rules-counts.csv) | 约束数量和熟悉程度的分组计数。`one` 和 `multi` 按题区分，带后缀的行进一步拆分各数量组。`nontruncated_pass` 为排除截断后仍通过的题数。`partial` 至少通过一项且未全通过。`pair_seen` 和 `pair_new` 仅计两个不同且单项均已见的规则标识符，按该组合是否见过分列。`proper_subset` 与 `never_together` 将 `multi_recombined` 按是否曾在同一道含更多约束的训练题中整体出现过拆开。`pair_embedded` 与 `pair_separate` 对 `pair_new` 做同样拆分。`two`、`at_least_three`、`repeated_id` 分别是双项、三项及以上、含重复标识符的题数 |
| [rules-effects.csv](rules-effects.csv) | 指令子组中各自的串行减混合，按原始题配对。`success` 为严格题目级通过率，`loose` 只用于外部评测，`nontruncated_pass` 为截断记零。首评和固定设置分别统计 |
| [mmlu-original.csv](mmlu-original.csv) | 五个状态的首评、固定设置及轮换进程原序各自的正确数、选 A 数。`changed` 与 `binary_changed` 均与轮换进程原序对比，分别统计选项变动和正确性变动 |
| [mmlu-split.csv](mmlu-split.csv) | 在上述三版原序中，按两组的预测是否为 A 拆成互斥四类，另按金标为 A 与否拆成两类。`win`、`loss` 为仅串行、仅混合答对的题数 |
| [mmlu-summary.csv](mmlu-summary.csv) | 在所有题、十选一、文本筛选和相同内容分组这四种口径下分别汇总。`original` 为同进程原序，`accuracy` 为含原序的循环平均。`choose_A` 以所有排列为分母，`wrong_A` 仅以金标非 A 的排列为分母。先在每题内计算。`invariant` 和 `always_correct` 分别指所有排列选择同一原始索引和所有排列均答对的比例 |
| [mmlu-effects.csv](mmlu-effects.csv) | 两个目标、四种口径的逐题或逐组配对差。`first`、`second` 为串行、混合。`gap_change` 行先在每个终点用循环平均减原序，再计算串行减混合。`win`、`loss` 只计前一方或后一方指标较大的比较单位，不能把选 A 比例的增加理解为表现提高 |
| [mmlu-positions.csv](mmlu-positions.csv) | 9,981 道十选一题逐字母的正确次数、选中次数和错误选中次数。每个字母作为金标出现 `n` 次，作为非金标出现 `9n` 次 |
| [mmlu-start-patterns.csv](mmlu-start-patterns.csv) | 逐题按起点类别汇总后再计匿名频数。`options` 为选项数，`views` 对原序取 1，对循环取选项数。`both`、`seq_only`、`mix_only`、`neither` 统计本题属于该类的版本中两端均对、仅串行对、仅混合对、均错的次数。`mix_wrong_a` 是仅串行答对且混合错选 A 的次数，`seq_wrong_a` 为反向。`questions` 是该计数模式的题数，包括全零模式。每个起点类别各自的频数和为 12,032 |
| [mmlu-origins.csv](mmlu-origins.csv) | 由上表复算。每项以全部问题为分母。`share` 为起点类别的权重，`first` 和 `second` 是两个终点在该类中答对、占所有问题的百分数。`diff` 是该类对总分差的贡献，`wrong_a` 是其中答错一方选 A 的贡献。`seq_only` 和 `mix_only` 是两个方向的单独答对占比。同题多版本时先在题内平均 |
| [mmlu-timing.csv](mmlu-timing.csv) | 按分片和权重统计原始问题数、含循环移位的总选择数、输入 token 和批量推理秒数，附 QKV 与回执摘要 |
| [arc-check.csv](arc-check.csv) | 297 道开发选择题按原序再次解码，统计改选数、原序与轮换输入 token 数及耗时 |
| [arc-recovery.csv](arc-recovery.csv) | 第 64 到 128 步有多少题改变选项、改到 D、失去或新增通过。再查第 192 步选项是否恢复。基于 297 题首评 |
| [arc-rotation.csv](arc-rotation.csv) · [arc-time.csv](arc-time.csv) | 四选题在四种顺序下的表现与时间窗口配对差值。`all` 含全部 293 道四选题，`screened` 剔除 1 题。`wrong_D` 分母为正确选项非 D 的版本数 |

测试面板按固定题集比较。`win`、`loss`、`tie` 分别表示第一组数值高于、低于、等于第二组的题数。对于无效或截断率，数值更高表示这种情况更多。`dev3` 为数学、代码、指令的等权均值。汇总时每个领域独立对题目配对重采样，再做三项平均。区间不覆盖训练种子等其他变异，也未做多重比较校正。

`truncated_passes` 是因长度上限停止生成（`end=length`）但仍然通过的回答数。恰好在第 1,024 个 token 自然停止的回答不计入截断。`without_truncated_passes` 将截断通过项的得分改记为 0，分母不变，供敏感性分析使用。初始深度图使用 `evaluations.csv` 的贪心单答和 `sample-depth.csv` 中 `upstream=all` 的分组统计。

[时间和深度分差图](../figures/time-depth.png)使用 `evaluations.csv` 中的开发集成绩。每格在同一题集、同一累计优化步数和同一读出轮数下比较两种训练调度。数学、代码和指令都使用相同的颜色刻度。

[相对起点变化图](../figures/versus-start.png)使用 `versus-start.csv` 中原生四轮下各终点与共同热身的逐项对照。每个领域单列，横线表示配对抽样区间。

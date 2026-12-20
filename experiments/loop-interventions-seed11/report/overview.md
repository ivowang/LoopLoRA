# 冻结检查点干预 · 分组核验记录

[实验协议与复算](../README.md) · [训练主结果](../../../paper.md)

已核验两个底座和两个基准的 32 个相邻切换，含方向干预、六种原生位移、逐轮导数、端点生成和每次切换固定四道旧题的 CPU FP32 重算。每个底座在 TRACE、CRG 的旧题和新题各取 809、1,152 道开发题。以下均对切换等权，使用既有种子 11 的检查点。无新训练。

## 固定同一新增分支

对无 Fisher 轨迹新增的秩 8 分支，分别屏蔽各投影输入二阶矩或多读出联合 Fisher 的前八个方向，恢复原更新范数。旋转列为联合方向的四次条件旋转平均，合并前匹配删除能量与保留矩阵的奇异值。KL 从旧模型到更新后模型，在末轮、相同参考前缀上计算，单位为 nat。分数列由 vLLM 贪心生成，箭头从完整原更新指向完整幅度的联合方向干预。

| 设置 | 原更新 KL | 激活 KL | 联合 KL | 旋转 KL | 旧题分数 | 新题分数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ouro TRACE](ouro-trace/macro.csv) | 0.28233 | 0.05426 | 0.00958 | 0.24624 | 53.52 → 61.44 | 60.40 → 56.23 |
| [Ouro CRG](ouro-crg/macro.csv) | 0.24645 | 0.03414 | 0.00454 | 0.22826 | 36.55 → 44.79 | 52.60 → 39.84 |
| [Inkling TRACE](inkling-trace/macro.csv) | 0.41950 | 0.02454 | 0.02770 | 0.32580 | 59.21 → 69.12 | 65.89 → 65.12 |
| [Inkling CRG](inkling-crg/macro.csv) | 0.31918 | 0.02096 | 0.01752 | 0.26332 | 34.55 → 45.23 | 51.04 → 39.93 |

## 按特征值加权的方向重合度

箭头表示左侧估计器每个投影的前八维中，落在右侧子空间内的特征值权重比例。每次切换先加总投影，随后取比。前八维占完整迹的比例另列。末轮完整和逐次平方和都读取同一末轮，前者保留不同循环调用之间的交叉项。

| 设置 | 联合前八维 / 总迹 | 联合 → 旧 A | 联合 → 激活 | 联合 → 末轮完整 | 联合 → 平均预测 | 末轮完整前八维 / 总迹 | 末轮完整 → 逐次平方和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ouro TRACE](alignment/ouro-trace/switches.csv) | 74.19% | 4.79% | 44.96% | 95.83% | 98.02% | 74.11% | 99.11% |
| [Ouro CRG](alignment/ouro-crg/switches.csv) | 84.59% | 3.70% | 52.57% | 92.80% | 98.78% | 86.66% | 98.94% |
| [Inkling TRACE](alignment/inkling-trace/switches.csv) | 66.51% | 14.55% | 79.80% | 95.07% | 92.97% | 65.82% | 98.89% |
| [Inkling CRG](alignment/inkling-crg/switches.csv) | 79.02% | 14.91% | 82.18% | 93.06% | 98.74% | 81.18% | 98.70% |

| 设置 | 方向与旋转 | 原生轨迹 | 生成分数匹配 | 数值敏感性 |
| --- | ---: | ---: | ---: | ---: |
| Ouro TRACE | [逐切换](ouro-trace/effects.csv) | [六种位移](ouro-trace/adjacent_test.csv) | [配对](ouro-trace/score_matched.csv) | [同题](precision/ouro-trace/summary.csv) |
| Ouro CRG | [逐切换](ouro-crg/effects.csv) | [六种位移](ouro-crg/adjacent_test.csv) | [配对](ouro-crg/score_matched.csv) | [同题](precision/ouro-crg/summary.csv) |
| Inkling TRACE | [逐切换](inkling-trace/effects.csv) | [六种位移](inkling-trace/adjacent_test.csv) | [配对](inkling-trace/score_matched.csv) | [同题](precision/inkling-trace/summary.csv) |
| Inkling CRG | [逐切换](inkling-crg/effects.csv) | [六种位移](inkling-crg/adjacent_test.csv) | 核验中 | [同题](precision/inkling-crg/summary.csv) |

Ouro 上首轮生成与补三档幅度的两次执行共重复 7,844 条端点输出。TRACE 有 297 条得分不同，CRG 有 16 条得分不同。Inkling TRACE 的 3,236 条重复输出均一致。匹配结果采用首轮端点。Inkling CRG 的补充幅度、Ouro 同一引擎下的全幅度复测和六种位移移植的生成分数待核验后列入。

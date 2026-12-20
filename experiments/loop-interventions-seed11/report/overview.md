# 冻结检查点干预 · 分组核验记录

[实验协议与复算](../README.md) · [训练主结果](../../../paper.md)

当前已逐项核验 Ouro 在两个基准上的方向、位移移植、导数、原始生成和补测网格。下表对应秩 8 无 Fisher 分支，在旧检查点上改写下一阶段的新增分支，其他权重不变。原更新和方向干预均取完整步长。旋转为四次实际条件旋转的平均值。每个切换各自计算旧任务与新任务的得分，对切换等权。得分变化以百分点计，旧 KL 以 nat 计。旧分差以更新前为基准，新分差以原更新为基准。此阶段实验没有重新训练。

| 设置 | 屏蔽方向 | 旧 KL | 旧分差 | 新分差 |
| --- | --- | ---: | ---: | ---: |
| [Ouro TRACE](ouro-trace/macro.csv) | 原更新 | 0.28233 | −8.46 | 0.00 |
| Ouro TRACE | 激活 | 0.05426 | +0.54 | −1.72 |
| Ouro TRACE | 多读出联合 | 0.00958 | −0.53 | −4.17 |
| Ouro TRACE | 多读出联合的旋转 | 0.24624 | −8.31 | −0.08 |
| [Ouro CRG](ouro-crg/macro.csv) | 原更新 | 0.24645 | −8.16 | 0.00 |
| Ouro CRG | 激活 | 0.03414 | −0.26 | −7.81 |
| Ouro CRG | 多读出联合 | 0.00454 | +0.09 | −12.76 |
| Ouro CRG | 多读出联合的旋转 | 0.22826 | −7.23 | −0.87 |

| 设置 | 方向与旋转 | 原生轨迹 | 生成分数匹配 | 数值敏感性 |
| --- | --- | --- | --- | --- |
| Ouro TRACE | [逐切换](ouro-trace/effects.csv) | [六种位移](ouro-trace/adjacent_test.csv) | [配对](ouro-trace/score_matched.csv) | [同题](precision/ouro-trace/summary.csv) |
| Ouro CRG | [逐切换](ouro-crg/effects.csv) | [六种位移](ouro-crg/adjacent_test.csv) | [配对](ouro-crg/score_matched.csv) | [同题](precision/ouro-crg/summary.csv) |

主面板和补三档幅度的两次执行共重做了 7,844 条端点生成。TRACE 有 297 条得分不同，CRG 有 16 条得分不同。分数匹配表先保留原端点。Ouro 整组同进程生成复测、六种位移的生成结果和 Inkling 数值包待完整核验后列入。

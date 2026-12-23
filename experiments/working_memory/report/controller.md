# 控制器与历史约束

[主结果](overview.md) · [108 阶段明细](controller.csv) · [控制量和约束定义](../../../docs/studies/working-memory/method.md)

以下只读取训练键、控制器和历史统计，不调用底座或使用测试分数。

## 同一控制器对不同任务与提示的响应

固定每条轨迹最终的控制器，对每个任务的全部训练提示计算 $v=[b;a]$。每项任务权重相同，任务内均匀采样。令 $\mu_i=\mathbb E[v\mid i]$、$\mu=\mathbb E[v]$。下表依次为三个分量占总均方的比例。该分解不包含临时记忆状态或保留率。 [未舍入占比](condition.csv)

$$\mathbb E\|v\|^2=\|\mu\|^2+\mathbb E_i\|\mu_i-\mu\|^2+\mathbb E_i\mathbb E[\|v-\mu_i\|^2\mid i].$$

| 模型和基准 | 方法 | 公共分量 | 任务间差异 | 任务内差异 |
| --- | --- | ---: | ---: | ---: |
| Ouro TRACE | Ours | 55.646% | 42.430% | 1.923% |
| Ouro TRACE | Ours + LoRA | 54.457% | 42.537% | 3.006% |
| Ouro TRACE | Ours + InfLoRA | 49.892% | 46.829% | 3.279% |
| Ouro CRG | Ours | 74.343% | 25.434% | 0.223% |
| Ouro CRG | Ours + LoRA | 76.582% | 23.186% | 0.232% |
| Ouro CRG | Ours + InfLoRA | 70.150% | 29.569% | 0.281% |
| Inkling TRACE | Ours | 93.645% | 5.488% | 0.867% |
| Inkling TRACE | Ours + LoRA | 88.341% | 9.452% | 2.208% |
| Inkling TRACE | Ours + InfLoRA | 81.689% | 15.138% | 3.174% |
| Inkling CRG | Ours | 96.699% | 3.194% | 0.107% |
| Inkling CRG | Ours + LoRA | 96.528% | 3.387% | 0.085% |
| Inkling CRG | Ours + InfLoRA | 95.994% | 3.907% | 0.099% |

## 各阶段的系数与历史投影

各阶段在刚学完的任务上计算控制量。除投影比例和末任务下界外，每列先按阶段计算，再对阶段等权平均。

| 模型和基准 | 方法 | 投影步占比 | 末任务下界 | 任务内差异占比 | 加性项 | 当前轮系数 | 前一轮系数 | 保留率偏移 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | [Ours](ouro-trace/wm.md) | 96.3% | 76.7% | 1.9% | 0.1309 | 0.0781 | 0.0339 | 0.0459 |
| Ouro TRACE | [Ours + LoRA](ouro-trace/wm-lora.md) | 88.9% | 18.6% | 2.6% | 0.0519 | 0.0343 | 0.0163 | 0.0184 |
| Ouro TRACE | [Ours + InfLoRA](ouro-trace/wm-inflora.md) | 91.3% | 23.0% | 2.8% | 0.0533 | 0.0360 | 0.0170 | 0.0194 |
| Ouro CRG | [Ours](ouro-crg/wm.md) | 99.6% | 3.5% | 0.2% | 0.1389 | 0.0838 | 0.0371 | 0.0396 |
| Ouro CRG | [Ours + LoRA](ouro-crg/wm-lora.md) | 98.4% | 0.6% | 0.2% | 0.0554 | 0.0336 | 0.0162 | 0.0185 |
| Ouro CRG | [Ours + InfLoRA](ouro-crg/wm-inflora.md) | 97.1% | 0.7% | 0.2% | 0.0487 | 0.0330 | 0.0161 | 0.0187 |
| Inkling TRACE | [Ours](inkling-trace/wm.md) | 99.4% | 59.4% | 0.7% | 0.1650 | 0.0947 | 0.0402 | 0.0536 |
| Inkling TRACE | [Ours + LoRA](inkling-trace/wm-lora.md) | 97.5% | 13.0% | 1.7% | 0.0436 | 0.0233 | 0.0113 | 0.0116 |
| Inkling TRACE | [Ours + InfLoRA](inkling-trace/wm-inflora.md) | 98.6% | 18.9% | 2.3% | 0.0426 | 0.0233 | 0.0113 | 0.0099 |
| Inkling CRG | [Ours](inkling-crg/wm.md) | 99.6% | 4.9% | 0.1% | 0.2026 | 0.1150 | 0.0473 | 0.0621 |
| Inkling CRG | [Ours + LoRA](inkling-crg/wm-lora.md) | 96.9% | 0.4% | 0.1% | 0.0482 | 0.0290 | 0.0139 | 0.0158 |
| Inkling CRG | [Ours + InfLoRA](inkling-crg/wm-inflora.md) | 97.3% | 0.4% | 0.1% | 0.0471 | 0.0264 | 0.0128 | 0.0132 |

投影步占比以第二项任务开始的全部优化步为分母。末任务下界为开始最后一项任务时$\min_M R_T(M)/\epsilon^2$。从历史二阶矩用伪逆求得 $M_*=SC^\dagger$，代回风险重算。该下界度量历史各阶段控制量无法同时复原所占的平方预算。

对同一任务的 $v=[b;a]$，任务内差异占比为 $\mathbb E\|v-\bar v\|^2/\mathbb E\|v\|^2$。期望按该任务训练样本平均。该比值刻画同一任务内控制量随提示变化的幅度。

最后四列依次为 $b$、$a(1-\rho)$、$a(1-\rho)\rho$、$\rho-0.5$ 在各通道、各样本上的均方根。前一轮系数取展开记忆递推时上一轮归一化状态的显式系数。系数大小本身不度量实际隐藏状态或任务分数的变化。

# 跨轮工作记忆的主结果

[方法](../../../docs/studies/working-memory/method.md) · [实验协议](../../../docs/studies/working-memory/README.md) · [12 条训练记录](results.csv) · [跨后端预检](preflight.md) · [基线](../../../docs/README.md#主结果与阶段矩阵)

## 最终分数与矩阵入口

TRACE 使用官方顺序 1 的八任务严格 OP，CRG 使用十任务平均 pass@1，均为百分制。工作记忆三组的分数链接到训练阶段 × 测试任务矩阵。对照取此前同种子、同监督方式的完整记录。组合配置增加了可训练参数。

| 方法 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| LoRA | 42.09 | 26.775 | 22.89 | 30.625 |
| InfLoRA | 56.03 | 43.600 | 64.24 | 47.925 |
| Final Fisher，秩 8 | 56.85 | 44.725 | 65.88 | 47.800 |
| Multi-depth Fisher，秩 8 | 56.73 | 48.300 | 65.58 | 47.850 |
| Ours | [42.57](ouro-trace/wm.md) | [18.275](ouro-crg/wm.md) | [30.32](inkling-trace/wm.md) | [16.050](inkling-crg/wm.md) |
| Ours + LoRA | [36.16](ouro-trace/wm-lora.md) | [31.600](ouro-crg/wm-lora.md) | [25.85](inkling-trace/wm-lora.md) | [28.750](inkling-crg/wm-lora.md) |
| Ours + InfLoRA | [55.98](ouro-trace/wm-inflora.md) | [45.275](ouro-crg/wm-inflora.md) | [63.59](inkling-trace/wm-inflora.md) | [48.325](inkling-crg/wm-inflora.md) |

[旧任务和末任务](old-tasks.md) · [逐任务分差](pairs.csv) · [配对区间和答题变化](paired.md) · [控制器与历史约束](controller.md) · [格式复核](format.md) · [离线交互图](trajectories.html) · [即时与最终分 PDF](immediate-final.pdf) · [联合训练的分差与区间 PDF](joint-effects.pdf) · [逐单元格记录](cells.csv) · [末阶段跨引擎复核](trained-probe.md) · [SwanLab 核验](swanlab.csv)

![即时与最终分数](immediate-final.png)

## 即时习得和跨任务变化

即时分为矩阵对角线均值。净习得为每项任务刚学完时减去学习前的分数，再对任务取平均。BWT 不含最后一项任务，FWT 不含第一项任务，均按百分点计。净习得和 FWT 沿用原归档的冻结底座分数，最终分、即时分及 BWT 均不使用该冻结行。

| 底座和基准 | 方法 | 最终 | 即时 | 净习得 | BWT | FWT |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Inkling CRG | [Ours + InfLoRA](inkling-crg/wm-inflora.md) | 48.325 | 48.225 | +38.275 | +0.111 | +11.056 |
| Inkling CRG | [Ours + LoRA](inkling-crg/wm-lora.md) | 28.750 | 46.950 | +37.050 | -20.222 | +11.000 |
| Inkling CRG | [Ours](inkling-crg/wm.md) | 16.050 | 16.150 | +8.775 | -0.111 | +8.194 |
| Inkling TRACE | [Ours + InfLoRA](inkling-trace/wm-inflora.md) | 63.59 | 63.47 | +47.24 | +0.13 | +6.60 |
| Inkling TRACE | [Ours + LoRA](inkling-trace/wm-lora.md) | 25.85 | 65.38 | +36.80 | -45.18 | +20.72 |
| Inkling TRACE | [Ours](inkling-trace/wm.md) | 30.32 | 30.73 | +19.97 | -0.47 | +0.34 |
| Ouro CRG | [Ours + InfLoRA](ouro-crg/wm-inflora.md) | 45.275 | 44.925 | +39.175 | +0.389 | +6.389 |
| Ouro CRG | [Ours + LoRA](ouro-crg/wm-lora.md) | 31.600 | 49.900 | +43.250 | -20.333 | +7.389 |
| Ouro CRG | [Ours](ouro-crg/wm.md) | 18.275 | 18.600 | +18.175 | -0.361 | +0.472 |
| Ouro TRACE | [Ours + InfLoRA](ouro-trace/wm-inflora.md) | 55.98 | 56.42 | +35.59 | -0.50 | +12.53 |
| Ouro TRACE | [Ours + LoRA](ouro-trace/wm-lora.md) | 36.16 | 58.26 | +34.35 | -25.26 | +16.04 |
| Ouro TRACE | [Ours](ouro-trace/wm.md) | 42.57 | 43.36 | +31.02 | -0.90 | +2.82 |

## 相对归档基线的分差

差值为组合配置减对应的原始基线。Ouro 的原始基线采用 vLLM 默认执行模式，组合配置采用 eager。Inkling 两者均为 eager。后续变化贡献为 BWT 差乘以旧任务数占比，即 TRACE 的 7/8 和 CRG 的 9/10。总分差等于即时分差加上后续变化贡献。最后一列给出未乘比例的 BWT 差。

| 底座和基准 | 对照 | 最终差 | 即时差 | 后续变化贡献 | BWT 差 |
| --- | --- | ---: | ---: | ---: | ---: |
| Inkling CRG | InfLoRA | +0.400 | +0.175 | +0.225 | +0.250 |
| Inkling CRG | LoRA | -1.875 | -1.325 | -0.550 | -0.611 |
| Inkling TRACE | InfLoRA | -0.65 | -0.52 | -0.13 | -0.15 |
| Inkling TRACE | LoRA | +2.96 | +0.06 | +2.90 | +3.32 |
| Ouro CRG | InfLoRA | +1.675 | +1.000 | +0.675 | +0.750 |
| Ouro CRG | LoRA | +4.825 | +4.400 | +0.425 | +0.472 |
| Ouro TRACE | InfLoRA | -0.05 | +0.36 | -0.41 | -0.47 |
| Ouro TRACE | LoRA | -5.93 | +0.46 | -6.39 | -7.31 |

## 相同推理模式下的组合比较

Ouro 的同模式对照是在工作记忆的 eager 路径中固定控制量为零，加载归档的 LoRA 或 InfLoRA 权重后重新生成。Inkling 的原始基线已使用 eager，直接复用。执行差为同模式对照减原归档，组合差为联合训练减同模式对照。后面三列也使用同模式对照。执行差涵盖调度和数值变化。 [Ouro 的四张复测矩阵](ouro-eager/README.md) · [未舍入分差](matched.csv)

| 底座和基准 | 适配器 | 归档 | 同模式 | 联合训练 | 执行差 | 组合差 | 即时差 | 后续贡献 | BWT 差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | LoRA | 42.09 | 42.14 | 36.16 | +0.05 | -5.97 | +0.37 | -6.34 | -7.25 |
| Ouro TRACE | InfLoRA | 56.03 | 55.96 | 55.98 | -0.07 | +0.02 | +0.27 | -0.25 | -0.28 |
| Ouro CRG | LoRA | 26.775 | 26.750 | 31.600 | -0.025 | +4.850 | +4.575 | +0.275 | +0.306 |
| Ouro CRG | InfLoRA | 43.600 | 43.650 | 45.275 | +0.050 | +1.625 | +1.250 | +0.375 | +0.417 |
| Inkling TRACE | LoRA | 22.89 | 22.89 | 25.85 | +0.00 | +2.96 | +0.06 | +2.90 | +3.32 |
| Inkling TRACE | InfLoRA | 64.24 | 64.24 | 63.59 | +0.00 | -0.65 | -0.52 | -0.13 | -0.15 |
| Inkling CRG | LoRA | 30.625 | 30.625 | 28.750 | +0.000 | -1.875 | -1.325 | -0.550 | -0.611 |
| Inkling CRG | InfLoRA | 47.925 | 47.925 | 48.325 | +0.000 | +0.400 | +0.175 | +0.225 | +0.250 |

![联合训练相对适配器的分差和提示聚类区间](joint-effects.png)

[按提示配对区间的计算及逐题答题变化](paired.md) · [矢量图](joint-effects.pdf)

## 复算范围

12 条轨迹完成 108 个阶段、31,320 次更新和 17,921,316 个监督 token。复核了 614,112 条预测、对应的样本 ID、评分和加载后的 Q/V 权重。历史控制漂移在每个阶段用此前各任务的冻结键二阶矩和控制器分别重建。预检数据、历史对照与额外推理复测未计入该预算。

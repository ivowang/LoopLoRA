# 循环梯度与细化保留 · 秩 8

[实验协议](../README.md) · [稿件](../../../paper.md#410-循环梯度与预测保留的消融) · [未舍入的结果](summary.json) · [阶段与任务配对](cells.csv) · [逐任务差值](task-differences.csv) · [方向诊断](directions.csv) · [训练记录](../swanlab-runs.json)

## 阶段矩阵

点击分数查看每条新轨迹的逐任务生成成绩、训练预算、预测漂移、细化漂移和末轮 KL。点击列标题查看同一设置下六组结果、标定尺度、更新方向和首阶段生成复核。

| 配置 | [Ouro TRACE](ouro-trace/overview.md) | [Ouro CRG](ouro-crg/overview.md) | [Inkling TRACE](inkling-trace/overview.md) | [Inkling CRG](inkling-crg/overview.md) |
| --- | ---: | ---: | ---: | ---: |
| Final Local | [57.15](ouro-trace/final-local.md) | [42.750](ouro-crg/final-local.md) | [65.99](inkling-trace/final-local.md) | [46.350](inkling-crg/final-local.md) |
| Multi-depth Local | [56.76](ouro-trace/multi-local.md) | [47.875](ouro-crg/multi-local.md) | [65.59](inkling-trace/multi-local.md) | [47.150](inkling-crg/multi-local.md) |
| Prediction-only | [57.59](ouro-trace/prediction-only.md) | [47.075](ouro-crg/prediction-only.md) | [65.86](inkling-trace/prediction-only.md) | [46.900](inkling-crg/prediction-only.md) |

#### 任务分数与历史分布变化

每个底座与基准组合新增三条秩 8 训练轨迹。四个设置共 12 条新轨迹，覆盖 108 个阶段、31,320 次优化更新、984 个阶段与任务组合、614,112 条测试生成和 438 个旧任务与后续阶段的漂移配对。无 Fisher、Final Fisher 和 Multi-depth Fisher 沿用原检查点。 [完整矩阵与逐任务差值](overview.md) · [汇总数据](summary.json)

每格为**最终分数 / BWT**。TRACE 使用 OP，CRG 使用 pass@1。最终分数按百分制显示，BWT 以百分点计。Final Fisher 对应 Ouro 的 Fisher(4) 和 Inkling 的 Fisher(3)。Multi-depth Fisher 的读出集合分别为第 2 至 4 轮和第 2 至 3 轮。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| 无 Fisher | 28.47 / -34.22 | 29.175 / -19.306 | 37.50 / -32.73 | 32.475 / -13.639 |
| Final Local | 57.15 / -0.39 | 42.750 / -3.444 | 65.99 / -0.12 | 46.350 / -0.250 |
| Final Fisher | 56.85 / -1.16 | 44.725 / -1.278 | 65.88 / -0.30 | 47.800 / -0.056 |
| Multi-depth Local | 56.76 / -0.74 | 47.875 / -0.222 | 65.59 / -0.13 | 47.150 / -0.556 |
| Prediction-only | 57.59 / -0.14 | 47.075 / +0.250 | 65.86 / +0.22 | 46.900 / -0.361 |
| Multi-depth Fisher | 56.73 / +0.29 | 48.300 / +0.056 | 65.58 / +0.16 | 47.850 / -0.361 |

下表每格为**预测漂移 M / 细化漂移 R**，单位为 $10^{-3}$ nat。六组均在相同的全套诊断读出上测量。每项旧任务用自己的习得检查点作锚点，取末阶段差异后对任务等权平均。TRACE 有 7 个旧任务，CRG 有 9 个。

| 配置 | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | ---: | ---: | ---: | ---: |
| 无 Fisher | 286.81 / 117.88 | 273.52 / 164.30 | 364.12 / 102.54 | 352.91 / 105.81 |
| Final Local | 37.63 / 27.17 | 73.38 / 57.03 | 78.23 / 24.71 | 114.50 / 23.16 |
| Final Fisher | 18.63 / 14.21 | 11.61 / 5.24 | 17.84 / 6.44 | 18.57 / 4.26 |
| Multi-depth Local | 31.63 / 37.69 | 20.31 / 9.13 | 39.09 / 12.44 | 31.31 / 7.67 |
| Prediction-only | 22.30 / 21.60 | 6.15 / 3.73 | 18.93 / 7.11 | 14.64 / 3.67 |
| Multi-depth Fisher | 25.59 / 23.94 | 6.97 / 3.56 | 18.33 / 7.07 | 12.64 / 3.05 |

#### 固定读出集合，改变循环求导路径

末轮行取 Final Fisher 减 Final Local，多读出行取 Multi-depth Fisher 减 Multi-depth Local。以下分差均以百分点计，漂移差以 $10^{-3}$ nat 计。方括号内是固定训练轨迹与生成结果后，在各任务内逐题配对重采样 2,000 次的 95% 分位区间，未做多重比较校正。“R 更小”统计每对比较中前一配置的 R 低于后一配置的旧任务数。

首任务的 LoRA 因子逐张量相同。末列使用该锚点保存的输入侧度量，给出两个配置的压缩后迹之比和二次型的 Frobenius 余弦。各组使用相同正则系数，保留各自的度量尺度。 [迹与相似度定义](../README.md#首任务摘要的尺度与方向)

| 读出 | 设置 | 最终分差与区间 | 即时分差 | BWT 差 | 细化漂移差与区间 | R 更小 | 迹比 / 余弦 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 末轮 | Ouro TRACE | -0.304 [-1.384, +0.806] | +0.371 | -0.772 | -12.96 [-15.73, -10.14] | 7 / 7 | 16.77 / 0.580 |
| 末轮 | Ouro CRG | +1.975 [+0.975, +3.050] | +0.025 | +2.167 | -51.79 [-53.50, -50.17] | 9 / 9 | 5.38 / 0.957 |
| 末轮 | Inkling TRACE | -0.107 [-1.108, +0.870] | +0.047 | -0.177 | -18.26 [-20.09, -16.42] | 7 / 7 | 3.05 / 0.774 |
| 末轮 | Inkling CRG | +1.450 [+0.600, +2.301] | +1.275 | +0.194 | -18.90 [-19.94, -17.97] | 9 / 9 | 3.10 / 0.928 |
| 多读出 | Ouro TRACE | -0.030 [-0.975, +0.893] | -0.926 | +1.023 | -13.75 [-17.69, -9.76] | 7 / 7 | 2.73 / 0.806 |
| 多读出 | Ouro CRG | +0.425 [-0.326, +1.226] | +0.175 | +0.278 | -5.57 [-6.44, -4.80] | 8 / 9 | 2.61 / 0.981 |
| 多读出 | Inkling TRACE | -0.013 [-0.891, +0.881] | -0.259 | +0.281 | -5.37 [-6.88, -4.06] | 7 / 7 | 2.40 / 0.861 |
| 多读出 | Inkling CRG | +0.700 [-0.125, +1.475] | +0.525 | +0.194 | -4.61 [-5.09, -4.18] | 9 / 9 | 2.31 / 0.972 |

#### 联合分布与边缘预测分布

差值为 Multi-depth Fisher 减 Prediction-only。两组均使用完整循环梯度。 [按提示聚类的漂移区间](intervals.csv) · [生成分差区间](summary.json) · [逐任务结果](tasks.svg)

| 设置 | 最终分差与区间 | 即时分差 | BWT 差 | 预测漂移差与区间 | 细化漂移差与区间 | R 更小 | 迹比 / 余弦 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | -0.857 [-1.989, +0.288] | -1.235 | +0.432 | +3.29 [-0.20, +7.02] | +2.34 [-2.46, +8.07] | 2 / 7 | 1.80 / 0.984 |
| Ouro CRG | +1.225 [+0.400, +2.026] | +1.400 | -0.194 | +0.83 [+0.34, +1.40] | -0.16 [-0.42, +0.17] | 4 / 9 | 1.40 / 0.995 |
| Inkling TRACE | -0.277 [-1.245, +0.658] | -0.222 | -0.062 | -0.60 [-2.45, +1.19] | -0.04 [-1.12, +1.21] | 3 / 7 | 1.48 / 0.979 |
| Inkling CRG | +0.950 [+0.125, +1.725] | +0.950 | 0.000 | -2.00 [-2.59, -1.45] | -0.61 [-0.87, -0.38] | 5 / 9 | 1.38 / 0.996 |

将同一分差按任务拆开。前 $K-1$ 项旧任务与漂移评测的任务集合相同。末任务的习得与最终评测使用同一检查点。旧任务贡献为旧任务最终平均分差乘 $(K-1)/K$，末任务贡献为末任务分差除以 $K$。两项之和等于最终总分差，单位为百分点。

| 设置 | 末任务 | 旧任务即时差 | 旧任务最终差 | 末任务差 | 旧任务贡献 | 末任务贡献 | 总分差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 20Minuten | -1.338 | -0.907 | -0.513 | -0.793 | -0.064 | -0.857 |
| Ouro CRG | ab | +1.861 | +1.667 | -2.750 | +1.500 | -0.275 | +1.225 |
| Inkling TRACE | 20Minuten | -0.255 | -0.317 | +0.006 | -0.277 | +0.001 | -0.277 |
| Inkling CRG | ab | -0.083 | -0.083 | +10.250 | -0.075 | +1.025 | +0.950 |

![三种固定读出或梯度路径的比较](paths.svg)

前两组分别在末轮和多读出标定下取完整梯度减局部梯度。第三组在完整梯度下取联合分布减边缘预测分布。三列分差共用线性刻度，两列漂移差共用反双曲正弦刻度，刻度标签显示原单位。所有数值使用未舍入的单元格计算。

## 固定其他条件的差值

取左侧配置减右侧配置。交互差等于多读出的完整与局部梯度分差减末轮的相应分差，也等于完整梯度下的多读出与末轮分差减局部梯度下的相应分差。所有漂移仍以 $10^{-3}$ nat 表示。

| 对照 | 设置 | 最终 | 即时 | BWT | 预测 M | 细化 R |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Final Fisher − Final Local | Ouro TRACE | -0.304 | +0.371 | -0.772 | -18.99 | -12.96 |
| Final Fisher − Final Local | Ouro CRG | +1.975 | +0.025 | +2.167 | -61.77 | -51.79 |
| Final Fisher − Final Local | Inkling TRACE | -0.107 | +0.047 | -0.177 | -60.39 | -18.26 |
| Final Fisher − Final Local | Inkling CRG | +1.450 | +1.275 | +0.194 | -95.93 | -18.90 |
| Multi-depth Fisher − Multi-depth Local | Ouro TRACE | -0.030 | -0.926 | +1.023 | -6.04 | -13.75 |
| Multi-depth Fisher − Multi-depth Local | Ouro CRG | +0.425 | +0.175 | +0.278 | -13.33 | -5.57 |
| Multi-depth Fisher − Multi-depth Local | Inkling TRACE | -0.013 | -0.259 | +0.281 | -20.76 | -5.37 |
| Multi-depth Fisher − Multi-depth Local | Inkling CRG | +0.700 | +0.525 | +0.194 | -18.67 | -4.61 |
| Multi-depth Local − Final Local | Ouro TRACE | -0.392 | -0.086 | -0.350 | -5.99 | +10.52 |
| Multi-depth Local − Final Local | Ouro CRG | +5.125 | +2.225 | +3.222 | -53.07 | -47.90 |
| Multi-depth Local − Final Local | Inkling TRACE | -0.398 | -0.393 | -0.006 | -39.14 | -12.27 |
| Multi-depth Local − Final Local | Inkling CRG | +0.800 | +1.075 | -0.306 | -83.19 | -15.49 |
| Multi-depth Fisher − Final Fisher | Ouro TRACE | -0.118 | -1.383 | +1.445 | +6.96 | +9.73 |
| Multi-depth Fisher − Final Fisher | Ouro CRG | +3.575 | +2.375 | +1.333 | -4.64 | -1.67 |
| Multi-depth Fisher − Final Fisher | Inkling TRACE | -0.304 | -0.699 | +0.452 | +0.50 | +0.62 |
| Multi-depth Fisher − Final Fisher | Inkling CRG | +0.050 | +0.325 | -0.306 | -5.93 | -1.21 |
| Multi-depth Fisher − Prediction-only | Ouro TRACE | -0.857 | -1.235 | +0.432 | +3.29 | +2.34 |
| Multi-depth Fisher − Prediction-only | Ouro CRG | +1.225 | +1.400 | -0.194 | +0.83 | -0.16 |
| Multi-depth Fisher − Prediction-only | Inkling TRACE | -0.277 | -0.222 | -0.062 | -0.60 | -0.04 |
| Multi-depth Fisher − Prediction-only | Inkling CRG | +0.950 | +0.950 | 0.000 | -2.00 | -0.61 |
| Multi-depth Fisher − 无 Fisher | Ouro TRACE | +28.258 | -1.937 | +34.509 | -261.22 | -93.94 |
| Multi-depth Fisher − 无 Fisher | Ouro CRG | +19.125 | +1.700 | +19.361 | -266.54 | -160.74 |
| Multi-depth Fisher − 无 Fisher | Inkling TRACE | +28.082 | -0.692 | +32.884 | -345.78 | -95.47 |
| Multi-depth Fisher − 无 Fisher | Inkling CRG | +15.375 | +3.425 | +13.278 | -340.27 | -102.75 |
| 交互差 | Ouro TRACE | +0.274 | -1.297 | +1.795 | +12.95 | -0.78 |
| 交互差 | Ouro CRG | -1.550 | +0.150 | -1.889 | +48.43 | +46.23 |
| 交互差 | Inkling TRACE | +0.094 | -0.307 | +0.458 | +39.63 | +12.90 |
| 交互差 | Inkling CRG | -0.750 | -0.750 | 0.000 | +77.26 | +14.29 |

## 逐项旧任务差值

只列旧任务。BWT 列为该任务上最终减即时的变化量之差。最后一列为剔除该任务后其余旧任务等权的细化漂移差。

![逐项旧任务与剔除单项后的均值](tasks.svg)

[末阶段固定权重复测](terminal.md)

# 共享跨轮 Q/V 适配实验

[离线交互对比](trajectories.html) · [旧任务保留图](old-task-retention.pdf) · [配对分差图](paired-effects.pdf) · [最后一次切换](final-switch.md) · [TRACE 空白敏感性](whitespace.md) · [推理计时](timing.md)

[实验复现](../README.md) · [配对分析](paired.md) · [逐题变化](stability.md) · [SD-LoRA 干预](sd-interventions.md) · [成绩 CSV](scores.csv) · [完整矩阵 CSV](matrices.csv)

种子 11。Ouro 读出第 4 轮，Inkling 第 3 轮，训练只用末轮答案 CE。TRACE 为严格 OP，CRG 为 pass@1。均按任务等权报百分制。历史对齐的生成长度按任务预留。各设置名称链接到所有矩阵。

F 为最后一行均值，I 为对角均值，L 为前 T−1 项即时分减最终分的均值。旧项仅统计前 T−1 个任务，末任务的即时分与最终分相同，不计入 L。F = I − (T−1)L/T。F、I 越大越好，L 越小越好。

新增模块共享秩 5。独立版与普通秩 8 LoRA 预算接近。组合版同时保留原方法的全部参数和训练规则，相对原方法的变化包含额外容量、跨轮读取和历史约束。原方法使用相同底座和解码模式的原始权重。

## 最终均分和矩阵入口

| 方法 | [Ouro · TRACE](ouro-trace/README.md) | [Ouro · CRG](ouro-crg/README.md) | [Inkling · TRACE](inkling-trace/README.md) | [Inkling · CRG](inkling-crg/README.md) |
| --- | ---: | ---: | ---: | ---: |
| LoRA | [42.14](ouro-trace/lora.md) | [26.750](ouro-crg/lora.md) | [22.89](inkling-trace/lora.md) | [30.625](inkling-crg/lora.md) |
| SD-LoRA | [20.81](ouro-trace/sd-lora.md) | [23.600](ouro-crg/sd-lora.md) | [20.67](inkling-trace/sd-lora.md) | [27.250](inkling-crg/sd-lora.md) |
| InfLoRA | [55.96](ouro-trace/inflora.md) | [43.650](ouro-crg/inflora.md) | [64.24](inkling-trace/inflora.md) | [47.925](inkling-crg/inflora.md) |
| Final Fisher | [56.69](ouro-trace/final-fisher.md) | [44.950](ouro-crg/final-fisher.md) | [65.88](inkling-trace/final-fisher.md) | [47.800](inkling-crg/final-fisher.md) |
| Multi-depth Fisher | [56.54](ouro-trace/ours-rank8.md) | [48.400](ouro-crg/ours-rank8.md) | [65.58](inkling-trace/ours-rank8.md) | [47.850](inkling-crg/ours-rank8.md) |
| Lag + SD-LoRA | [44.60](ouro-trace/lag-sd-lora.md) | [21.000](ouro-crg/lag-sd-lora.md) | [55.17](inkling-trace/lag-sd-lora.md) | [31.300](inkling-crg/lag-sd-lora.md) |
| Lag | [46.06](ouro-trace/lag.md) | [20.850](ouro-crg/lag.md) | [56.11](inkling-trace/lag.md) | [30.950](inkling-crg/lag.md) |
| Lag + LoRA | [50.88](ouro-trace/lag-lora.md) | [28.900](ouro-crg/lag-lora.md) | [55.72](inkling-trace/lag-lora.md) | [30.200](inkling-crg/lag-lora.md) |
| Lag + InfLoRA | [48.21](ouro-trace/lag-inflora.md) | [28.350](ouro-crg/lag-inflora.md) | [57.00](inkling-trace/lag-inflora.md) | [32.900](inkling-crg/lag-inflora.md) |
| SD-LoRA + 当前映射保护 | [45.17](ouro-trace/protect-sd-lora.md) | [17.725](ouro-crg/protect-sd-lora.md) | [58.88](inkling-trace/protect-sd-lora.md) | [26.900](inkling-crg/protect-sd-lora.md) |

## Ouro · TRACE 相对原方法的变化

| 方法 | 参照 | ΔF | ΔI | ΔL | Δ旧项最终 | Δ末项 | −(T−1)ΔL/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Lag + SD-LoRA](ouro-trace/lag-sd-lora.md) | SD-LoRA | +23.79 | -1.09 | -28.43 | +27.23 | -0.30 | +24.88 |
| [Lag](ouro-trace/lag.md) | LoRA | +3.92 | -2.34 | -7.16 | +4.52 | -0.24 | +6.26 |
| [Lag + LoRA](ouro-trace/lag-lora.md) | LoRA | +8.75 | -1.95 | -12.23 | +10.00 | -0.00 | +10.70 |
| [Lag + InfLoRA](ouro-trace/lag-inflora.md) | InfLoRA | -7.75 | -1.13 | +7.56 | -9.01 | +1.12 | -6.62 |
| [SD-LoRA + 当前映射保护](ouro-trace/protect-sd-lora.md) | SD-LoRA | +24.36 | -6.17 | -34.88 | +27.98 | -0.98 | +30.52 |

## Ouro · CRG 相对原方法的变化

| 方法 | 参照 | ΔF | ΔI | ΔL | Δ旧项最终 | Δ末项 | −(T−1)ΔL/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Lag + SD-LoRA](ouro-crg/lag-sd-lora.md) | SD-LoRA | -2.600 | +1.475 | +4.528 | -4.667 | +16.000 | -4.075 |
| [Lag](ouro-crg/lag.md) | LoRA | -5.900 | -3.925 | +2.194 | -5.417 | -10.250 | -1.975 |
| [Lag + LoRA](ouro-crg/lag-lora.md) | LoRA | +2.150 | +0.050 | -2.333 | -1.694 | +36.750 | +2.100 |
| [Lag + InfLoRA](ouro-crg/lag-inflora.md) | InfLoRA | -15.300 | -2.475 | +14.250 | -17.639 | +5.750 | -12.825 |
| [SD-LoRA + 当前映射保护](ouro-crg/protect-sd-lora.md) | SD-LoRA | -5.875 | -5.050 | +0.917 | -5.333 | -10.750 | -0.825 |

## Inkling · TRACE 相对原方法的变化

| 方法 | 参照 | ΔF | ΔI | ΔL | Δ旧项最终 | Δ末项 | −(T−1)ΔL/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Lag + SD-LoRA](inkling-trace/lag-sd-lora.md) | SD-LoRA | +34.50 | -0.71 | -40.24 | +39.44 | -0.06 | +35.21 |
| [Lag](inkling-trace/lag.md) | LoRA | +33.22 | -2.25 | -40.53 | +38.04 | -0.55 | +35.46 |
| [Lag + LoRA](inkling-trace/lag-lora.md) | LoRA | +32.83 | -0.81 | -38.45 | +37.56 | -0.25 | +33.64 |
| [Lag + InfLoRA](inkling-trace/lag-inflora.md) | InfLoRA | -7.24 | +1.10 | +9.54 | -8.38 | +0.72 | -8.35 |
| [SD-LoRA + 当前映射保护](inkling-trace/protect-sd-lora.md) | SD-LoRA | +38.22 | -2.71 | -46.78 | +43.68 | -0.02 | +40.93 |

## Inkling · CRG 相对原方法的变化

| 方法 | 参照 | ΔF | ΔI | ΔL | Δ旧项最终 | Δ末项 | −(T−1)ΔL/T |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Lag + SD-LoRA](inkling-crg/lag-sd-lora.md) | SD-LoRA | +4.050 | +3.700 | -0.389 | -0.417 | +44.250 | +0.350 |
| [Lag](inkling-crg/lag.md) | LoRA | +0.325 | -5.025 | -5.944 | +1.944 | -14.250 | +5.350 |
| [Lag + LoRA](inkling-crg/lag-lora.md) | LoRA | -0.425 | -3.350 | -3.250 | +1.694 | -19.500 | +2.925 |
| [Lag + InfLoRA](inkling-crg/lag-inflora.md) | InfLoRA | -15.025 | -5.475 | +10.611 | -16.417 | -2.500 | -9.550 |
| [SD-LoRA + 当前映射保护](inkling-crg/protect-sd-lora.md) | SD-LoRA | -0.350 | -5.675 | -5.917 | +1.361 | -15.750 | +5.325 |

## 计算量与开发审计

[计算量与计时](budget.csv) · [差值明细](contrasts.csv) · [匿名开发审计](audits.csv)

时间为各阶段内部计时之和，不含进程和模型启动、预检和额外干预。开发审计只测末阶段，同一底座统一预留 192 token。审计成绩独立于历史对齐测试，开发题曾用于历史研究。

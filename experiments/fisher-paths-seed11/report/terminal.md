# 末阶段固定权重复测

[主评与配对结果](overview.md) · [复测定义](../README.md#末阶段检查点复测) · [Ouro TRACE](ouro-trace/terminal.json) · [Ouro CRG](ouro-crg/terminal.json) · [Inkling TRACE](inkling-trace/terminal.json) · [Inkling CRG](inkling-crg/terminal.json)

每个底座与基准各启动两个独立 vLLM 进程，使用相同的六个末阶段检查点，合计 283,056 条额外生成。正序进程的加载顺序为 Multi-depth Fisher → Prediction-only → Multi-depth Local → Final Local → Final Fisher → 无 Fisher，逆序进程相反。两次复测的任务顺序、题目顺序、批量和生成上限相同。每次加载和生成结束后都核对实际 Q/V 权重。主评取每条轨迹原始的全量生成，两次复测单列。训练、标定和漂移测量均沿用原记录。

## 最终分数

TRACE 用 OP，CRG 用 pass@1。分差以百分点计，使用未舍入值计算。

| 设置 | 配置 | 主评 | 正序 | 逆序 | 正序 − 主评 | 逆序 − 主评 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 无 Fisher | 28.473 | 28.448 | 28.408 | -0.024 | -0.064 |
| Ouro TRACE | Final Local | 57.153 | 57.202 | 57.258 | +0.048 | +0.105 |
| Ouro TRACE | Final Fisher | 56.849 | 56.699 | 56.605 | -0.150 | -0.245 |
| Ouro TRACE | Multi-depth Local | 56.761 | 56.603 | 56.580 | -0.158 | -0.182 |
| Ouro TRACE | Prediction-only | 57.588 | 57.703 | 57.803 | +0.115 | +0.215 |
| Ouro TRACE | Multi-depth Fisher | 56.731 | 56.604 | 56.341 | -0.127 | -0.390 |
| Ouro CRG | 无 Fisher | 29.175 | 29.100 | 29.125 | -0.075 | -0.050 |
| Ouro CRG | Final Local | 42.750 | 42.650 | 42.700 | -0.100 | -0.050 |
| Ouro CRG | Final Fisher | 44.725 | 44.700 | 44.550 | -0.025 | -0.175 |
| Ouro CRG | Multi-depth Local | 47.875 | 48.175 | 48.050 | +0.300 | +0.175 |
| Ouro CRG | Prediction-only | 47.075 | 46.800 | 47.075 | -0.275 | 0.000 |
| Ouro CRG | Multi-depth Fisher | 48.300 | 48.300 | 48.150 | 0.000 | -0.150 |
| Inkling TRACE | 无 Fisher | 37.499 | 37.499 | 37.499 | 0.000 | 0.000 |
| Inkling TRACE | Final Local | 65.991 | 65.991 | 65.991 | 0.000 | 0.000 |
| Inkling TRACE | Final Fisher | 65.884 | 65.884 | 65.884 | 0.000 | 0.000 |
| Inkling TRACE | Multi-depth Local | 65.594 | 65.594 | 65.594 | 0.000 | 0.000 |
| Inkling TRACE | Prediction-only | 65.857 | 65.857 | 65.857 | 0.000 | 0.000 |
| Inkling TRACE | Multi-depth Fisher | 65.581 | 65.581 | 65.581 | 0.000 | 0.000 |
| Inkling CRG | 无 Fisher | 32.475 | 32.475 | 32.475 | 0.000 | 0.000 |
| Inkling CRG | Final Local | 46.350 | 46.350 | 46.350 | 0.000 | 0.000 |
| Inkling CRG | Final Fisher | 47.800 | 47.800 | 47.800 | 0.000 | 0.000 |
| Inkling CRG | Multi-depth Local | 47.150 | 47.150 | 47.150 | 0.000 | 0.000 |
| Inkling CRG | Prediction-only | 46.900 | 46.900 | 46.900 | 0.000 | 0.000 |
| Inkling CRG | Multi-depth Fisher | 47.850 | 47.850 | 47.850 | 0.000 | 0.000 |

## 同轮评测中的方法分差

每列使用该次评测的两组结果相减。两次复测固定训练检查点，进程独立、配置加载顺序相反。物理卡由队列调度，卡号见各组 JSON。多项因素同时变化，分差无法单独归因于加载顺序。

| 对照 | 设置 | 主评分差 | 正序分差 | 逆序分差 |
| --- | --- | ---: | ---: | ---: |
| Final Fisher − Final Local | Ouro TRACE | -0.304 | -0.502 | -0.653 |
| Final Fisher − Final Local | Ouro CRG | +1.975 | +2.050 | +1.850 |
| Final Fisher − Final Local | Inkling TRACE | -0.107 | -0.107 | -0.107 |
| Final Fisher − Final Local | Inkling CRG | +1.450 | +1.450 | +1.450 |
| Multi-depth Fisher − Multi-depth Local | Ouro TRACE | -0.030 | +0.000082 | -0.239 |
| Multi-depth Fisher − Multi-depth Local | Ouro CRG | +0.425 | +0.125 | +0.100 |
| Multi-depth Fisher − Multi-depth Local | Inkling TRACE | -0.013 | -0.013 | -0.013 |
| Multi-depth Fisher − Multi-depth Local | Inkling CRG | +0.700 | +0.700 | +0.700 |
| Multi-depth Local − Final Local | Ouro TRACE | -0.392 | -0.598 | -0.678 |
| Multi-depth Local − Final Local | Ouro CRG | +5.125 | +5.525 | +5.350 |
| Multi-depth Local − Final Local | Inkling TRACE | -0.398 | -0.398 | -0.398 |
| Multi-depth Local − Final Local | Inkling CRG | +0.800 | +0.800 | +0.800 |
| Multi-depth Fisher − Final Fisher | Ouro TRACE | -0.118 | -0.096 | -0.264 |
| Multi-depth Fisher − Final Fisher | Ouro CRG | +3.575 | +3.600 | +3.600 |
| Multi-depth Fisher − Final Fisher | Inkling TRACE | -0.304 | -0.304 | -0.304 |
| Multi-depth Fisher − Final Fisher | Inkling CRG | +0.050 | +0.050 | +0.050 |
| Multi-depth Fisher − Prediction-only | Ouro TRACE | -0.857 | -1.099 | -1.463 |
| Multi-depth Fisher − Prediction-only | Ouro CRG | +1.225 | +1.500 | +1.075 |
| Multi-depth Fisher − Prediction-only | Inkling TRACE | -0.277 | -0.277 | -0.277 |
| Multi-depth Fisher − Prediction-only | Inkling CRG | +0.950 | +0.950 | +0.950 |
| Multi-depth Fisher − 无 Fisher | Ouro TRACE | +28.258 | +28.155 | +27.932 |
| Multi-depth Fisher − 无 Fisher | Ouro CRG | +19.125 | +19.200 | +19.025 |
| Multi-depth Fisher − 无 Fisher | Inkling TRACE | +28.082 | +28.082 | +28.082 |
| Multi-depth Fisher − 无 Fisher | Inkling CRG | +15.375 | +15.375 | +15.375 |

## 即时分数与 BWT 的复测分差

仅将末阶段一行换成该次复测值，前面各阶段保留主评结果。即时分数只受最后一项任务影响，BWT 只受其余任务的末阶段分数影响。各列均为同次评测下左侧配置减右侧配置，单位为百分点。这些差值描述固定检查点下的解码变化。

| 设置 | 对照 | 即时 · 主评 | 即时 · 正序 | 即时 · 逆序 | BWT · 主评 | BWT · 正序 | BWT · 逆序 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | Final Fisher − Final Local | +0.371 | +0.363 | +0.345 | -0.772 | -0.989 | -1.141 |
| Ouro TRACE | Multi-depth Fisher − Multi-depth Local | -0.926 | -0.948 | -0.889 | +1.023 | +1.083 | +0.743 |
| Ouro TRACE | Multi-depth Fisher − Prediction-only | -1.235 | -1.245 | -1.204 | +0.432 | +0.167 | -0.295 |
| Ouro CRG | Final Fisher − Final Local | +0.025 | +0.025 | -0.050 | +2.167 | +2.250 | +2.111 |
| Ouro CRG | Multi-depth Fisher − Multi-depth Local | +0.175 | +0.175 | +0.200 | +0.278 | -0.056 | -0.111 |
| Ouro CRG | Multi-depth Fisher − Prediction-only | +1.400 | +1.500 | +1.425 | -0.194 | 0.000 | -0.389 |
| Inkling TRACE | Final Fisher − Final Local | +0.047 | +0.047 | +0.047 | -0.177 | -0.177 | -0.177 |
| Inkling TRACE | Multi-depth Fisher − Multi-depth Local | -0.259 | -0.259 | -0.259 | +0.281 | +0.281 | +0.281 |
| Inkling TRACE | Multi-depth Fisher − Prediction-only | -0.222 | -0.222 | -0.222 | -0.062 | -0.062 | -0.062 |
| Inkling CRG | Final Fisher − Final Local | +1.275 | +1.275 | +1.275 | +0.194 | +0.194 | +0.194 |
| Inkling CRG | Multi-depth Fisher − Multi-depth Local | +0.525 | +0.525 | +0.525 | +0.194 | +0.194 | +0.194 |
| Inkling CRG | Multi-depth Fisher − Prediction-only | +0.950 | +0.950 | +0.950 | 0.000 | 0.000 | 0.000 |

## 逐题一致性

三种比较各自配对相同的评测题。文本和终止原因按题计。单题升降按箭头方向比较，CRG 记录正误切换。TRACE 包含连续得分，升降题数不体现变化幅度。OP 对各任务等权平均。

| 设置 | 配置 | 配对 | 题数 | 文本不同 | 终止不同 | 单题上升 | 单题下降 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ouro TRACE | 无 Fisher | 主评 → 正序 | 7,794 | 780 | 41 | 226 | 286 |
| Ouro TRACE | 无 Fisher | 主评 → 逆序 | 7,794 | 765 | 41 | 229 | 255 |
| Ouro TRACE | 无 Fisher | 正序 → 逆序 | 7,794 | 710 | 38 | 237 | 224 |
| Ouro TRACE | Final Local | 主评 → 正序 | 7,794 | 578 | 30 | 188 | 193 |
| Ouro TRACE | Final Local | 主评 → 逆序 | 7,794 | 577 | 24 | 193 | 198 |
| Ouro TRACE | Final Local | 正序 → 逆序 | 7,794 | 520 | 22 | 175 | 170 |
| Ouro TRACE | Final Fisher | 主评 → 正序 | 7,794 | 560 | 29 | 202 | 188 |
| Ouro TRACE | Final Fisher | 主评 → 逆序 | 7,794 | 552 | 37 | 212 | 176 |
| Ouro TRACE | Final Fisher | 正序 → 逆序 | 7,794 | 513 | 40 | 189 | 170 |
| Ouro TRACE | Multi-depth Local | 主评 → 正序 | 7,794 | 539 | 13 | 176 | 184 |
| Ouro TRACE | Multi-depth Local | 主评 → 逆序 | 7,794 | 550 | 12 | 186 | 190 |
| Ouro TRACE | Multi-depth Local | 正序 → 逆序 | 7,794 | 477 | 17 | 157 | 158 |
| Ouro TRACE | Prediction-only | 主评 → 正序 | 7,794 | 569 | 30 | 206 | 187 |
| Ouro TRACE | Prediction-only | 主评 → 逆序 | 7,794 | 582 | 28 | 227 | 187 |
| Ouro TRACE | Prediction-only | 正序 → 逆序 | 7,794 | 544 | 24 | 189 | 177 |
| Ouro TRACE | Multi-depth Fisher | 主评 → 正序 | 7,794 | 594 | 28 | 191 | 222 |
| Ouro TRACE | Multi-depth Fisher | 主评 → 逆序 | 7,794 | 598 | 23 | 210 | 211 |
| Ouro TRACE | Multi-depth Fisher | 正序 → 逆序 | 7,794 | 536 | 23 | 189 | 166 |
| Ouro CRG | 无 Fisher | 主评 → 正序 | 4,000 | 456 | 2 | 14 | 17 |
| Ouro CRG | 无 Fisher | 主评 → 逆序 | 4,000 | 423 | 3 | 15 | 17 |
| Ouro CRG | 无 Fisher | 正序 → 逆序 | 4,000 | 404 | 1 | 11 | 10 |
| Ouro CRG | Final Local | 主评 → 正序 | 4,000 | 501 | 0 | 16 | 20 |
| Ouro CRG | Final Local | 主评 → 逆序 | 4,000 | 484 | 0 | 17 | 19 |
| Ouro CRG | Final Local | 正序 → 逆序 | 4,000 | 491 | 0 | 16 | 14 |
| Ouro CRG | Final Fisher | 主评 → 正序 | 4,000 | 407 | 0 | 13 | 14 |
| Ouro CRG | Final Fisher | 主评 → 逆序 | 4,000 | 427 | 0 | 12 | 19 |
| Ouro CRG | Final Fisher | 正序 → 逆序 | 4,000 | 407 | 0 | 8 | 14 |
| Ouro CRG | Multi-depth Local | 主评 → 正序 | 4,000 | 468 | 0 | 20 | 8 |
| Ouro CRG | Multi-depth Local | 主评 → 逆序 | 4,000 | 482 | 0 | 19 | 12 |
| Ouro CRG | Multi-depth Local | 正序 → 逆序 | 4,000 | 469 | 0 | 9 | 14 |
| Ouro CRG | Prediction-only | 主评 → 正序 | 4,000 | 404 | 0 | 13 | 24 |
| Ouro CRG | Prediction-only | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Ouro CRG | Prediction-only | 正序 → 逆序 | 4,000 | 404 | 0 | 24 | 13 |
| Ouro CRG | Multi-depth Fisher | 主评 → 正序 | 4,000 | 400 | 0 | 15 | 15 |
| Ouro CRG | Multi-depth Fisher | 主评 → 逆序 | 4,000 | 415 | 0 | 14 | 20 |
| Ouro CRG | Multi-depth Fisher | 正序 → 逆序 | 4,000 | 403 | 0 | 10 | 16 |
| Inkling TRACE | 无 Fisher | 主评 → 正序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | 无 Fisher | 主评 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | 无 Fisher | 正序 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Final Local | 主评 → 正序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Final Local | 主评 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Final Local | 正序 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Final Fisher | 主评 → 正序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Final Fisher | 主评 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Final Fisher | 正序 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Multi-depth Local | 主评 → 正序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Multi-depth Local | 主评 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Multi-depth Local | 正序 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Prediction-only | 主评 → 正序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Prediction-only | 主评 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Prediction-only | 正序 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Multi-depth Fisher | 主评 → 正序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Multi-depth Fisher | 主评 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling TRACE | Multi-depth Fisher | 正序 → 逆序 | 7,794 | 0 | 0 | 0 | 0 |
| Inkling CRG | 无 Fisher | 主评 → 正序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | 无 Fisher | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | 无 Fisher | 正序 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Final Local | 主评 → 正序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Final Local | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Final Local | 正序 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Final Fisher | 主评 → 正序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Final Fisher | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Final Fisher | 正序 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Multi-depth Local | 主评 → 正序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Multi-depth Local | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Multi-depth Local | 正序 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Prediction-only | 主评 → 正序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Prediction-only | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Prediction-only | 正序 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Multi-depth Fisher | 主评 → 正序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Multi-depth Fisher | 主评 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |
| Inkling CRG | Multi-depth Fisher | 正序 → 逆序 | 4,000 | 0 | 0 | 0 | 0 |

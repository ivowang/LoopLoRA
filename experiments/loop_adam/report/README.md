# Ouro × CRG 256k　顺序 LoRA 与 InfLoRA 的优化器比较

[实验协议与复现](../README.md) · [阶段矩阵](matrices.md) · [逐任务分数](tasks.md) · [各组与 Adam 的差值](adam.md) · [实验图](figures/README.md) · [总表 CSV](scores.csv)

Ouro-1.4B，原生四轮，种子 101，十任务，每阶段每项 256 道开发题，统一 vLLM 贪心解码。每条训练流均为本轮从初始状态训练。所有同一宿主配置在第一项的梯度范数、逐步交叉熵、更新范数、结束因子和生成结果完全一致。

## 逐组结果

| 更新方式 | 即时 A | 终点 P | 旧项 F | 学习增益 | 失答 | 新答对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 顺序 LoRA · Adam | 55.55 | 28.32 | +30.25 | +52.91 | 742 | 45 |
| 顺序 LoRA · 跨轮重组 | 55.04 | 26.91 | +31.25 | +51.26 | 755 | 35 |
| 顺序 LoRA · 历史正则 | 53.83 | 36.64 | +19.10 | +51.30 | 501 | 61 |
| 顺序 LoRA · 全空间转向 | 39.57 | 16.56 | +25.56 | +38.28 | 635 | 46 |
| 顺序 LoRA · 按样本分组 | 37.23 | 23.32 | +15.45 | +32.99 | 473 | 117 |
| InfLoRA · Adam | 51.02 | 50.94 | +0.09 | +55.16 | 32 | 30 |
| InfLoRA · 跨轮重组 | 51.41 | 51.29 | +0.13 | +55.73 | 35 | 32 |
| InfLoRA · 历史正则 | 52.19 | 52.23 | -0.04 | +56.81 | 30 | 31 |
| InfLoRA · 全空间转向 | 2.50 | 2.34 | +0.17 | +1.95 | 4 | 0 |
| InfLoRA · 按样本分组 | 34.34 | 34.18 | +0.17 | +37.28 | 18 | 14 |

A 和 P 分别为刚学完各任务时及训练结束时的十项均分。F 对前九项计算刚学完到最终的净下降，故 P = A − 0.9 F。学习增益按第 2 至 10 项计算即时与学前之差，沿用此前的口径。逐项表另给出第一项的冻结底座分数。失答与新答对均在前九项的 2,304 道题上计数。

## 按问题查阅

| 问题 | 数据与核对 |
| --- | --- |
| 从哪一阶段开始损失旧题得分 | [即时与已见均分图](figures/stages.pdf) · [逐阶段均分](stage-scores.csv) · [各任务得分](matrices.md) |
| 哪些任务贡献了分差 | [配对差](paired.md) · [各次切换](path.md) · [共同答对与旧题去向](retention.md) |
| 失答和恢复涉及哪类输出 | [四项错误分析](errors.md) · [倒水题给定首个符号](jug-prefix.md) |
| 固定训练状态只换一步，分数怎么变 | [损失与方向导数](transfer.md) · [单步生成](transfer-generation.md) · [新旧题损失图](figures/transfer.pdf) |
| 历史响应偏移和净保留是否一致 | [相同历史输入](cumulative.md) · [逐项图](figures/cumulative.pdf) · [改变输入来源](input-sources.md) |
| 每步与原生 Adam 方向相差多少 | [转角上限与实测值](training.md#整步转角的上限与实测值) · [逐阶段位移和学习增益](motion.md) |
| 连续两次更新是否互相抵消 | [第十项最后 400 步](adjacent.md) · [相邻更新余弦图](figures/adjacent.pdf) |
| 训练开销和原生对照是否对齐 | [训练核验](training.md) · [同机复跑与历史记录](../README.md#本机原生复跑与历史记录) · [InfLoRA 输入谱](../records/spectra-direct.csv) |

## 跨轮方案相对各对照的配对差

| 候选 | 参照 | ΔA | ΔF | ΔP | Δ学习增益 |
| --- | --- | ---: | ---: | ---: | ---: |
| 顺序 LoRA · 跨轮重组 | 顺序 LoRA · Adam | -0.51 [-1.60, +0.59] | +1.00 [-0.56, +2.56] | -1.41 [-2.46, -0.35] | -1.65 [-3.17, -0.09] |
| 顺序 LoRA · 跨轮重组 | 顺序 LoRA · 全空间转向 | +15.47 [+13.98, +16.99] | +5.69 [+3.82, +7.55] | +10.35 [+9.18, +11.52] | +12.98 [+11.07, +14.93] |
| 顺序 LoRA · 跨轮重组 | 顺序 LoRA · 按样本分组 | +17.81 [+16.37, +19.30] | +15.80 [+13.85, +17.80] | +3.59 [+2.34, +4.88] | +18.27 [+16.41, +20.23] |
| 顺序 LoRA · 跨轮重组 | 顺序 LoRA · 历史正则 | +1.21 [+0.04, +2.38] | +12.15 [+10.29, +13.98] | -9.73 [-11.05, -8.40] | -0.04 [-1.65, +1.52] |
| InfLoRA · 跨轮重组 | InfLoRA · Adam | +0.39 [-0.82, +1.56] | +0.04 [-0.87, +0.95] | +0.35 [-0.90, +1.56] | +0.56 [-0.82, +1.95] |
| InfLoRA · 跨轮重组 | InfLoRA · 全空间转向 | +48.91 [+47.73, +50.08] | -0.04 [-0.74, +0.65] | +48.95 [+47.73, +50.20] | +53.78 [+52.39, +55.16] |
| InfLoRA · 跨轮重组 | InfLoRA · 按样本分组 | +17.07 [+15.55, +18.59] | -0.04 [-0.87, +0.78] | +17.11 [+15.62, +18.67] | +18.45 [+16.71, +20.18] |
| InfLoRA · 跨轮重组 | InfLoRA · 历史正则 | -0.78 [-2.03, +0.43] | +0.17 [-0.78, +1.09] | -0.94 [-2.19, +0.31] | -1.09 [-2.52, +0.35] |

差值为前者减后者，单位为百分点。区间使用种子 101 按任务分层配对重抽 10,000 次。所有结论只覆盖当前训练预算、顺序、种子与开发题。

## 核验数据

| 更新方式 | 已核验逐题计分 | 训练步骤 |
| --- | --- | --- |
| 顺序 LoRA · Adam | [计分](../records/lora-adam.json.gz) | [逐步日志](../records/logs/lora-adam.json.gz) |
| 顺序 LoRA · 跨轮重组 | [计分](../records/lora-loop.json.gz) | [逐步日志](../records/logs/lora-loop.json.gz) |
| 顺序 LoRA · 历史正则 | [计分](../records/lora-penalty.json.gz) | [逐步日志](../records/logs/lora-penalty.json.gz) |
| 顺序 LoRA · 全空间转向 | [计分](../records/lora-global.json.gz) | [逐步日志](../records/logs/lora-global.json.gz) |
| 顺序 LoRA · 按样本分组 | [计分](../records/lora-sample.json.gz) | [逐步日志](../records/logs/lora-sample.json.gz) |
| InfLoRA · Adam | [计分](../records/inflora-adam.json.gz) | [逐步日志](../records/logs/inflora-adam.json.gz) |
| InfLoRA · 跨轮重组 | [计分](../records/inflora-loop.json.gz) | [逐步日志](../records/logs/inflora-loop.json.gz) |
| InfLoRA · 历史正则 | [计分](../records/inflora-penalty.json.gz) | [逐步日志](../records/logs/inflora-penalty.json.gz) |
| InfLoRA · 全空间转向 | [计分](../records/inflora-global.json.gz) | [逐步日志](../records/logs/inflora-global.json.gz) |
| InfLoRA · 按样本分组 | [计分](../records/inflora-sample.json.gz) | [逐步日志](../records/logs/inflora-sample.json.gz) |

[冻结底座](../records/base.json.gz) · [复算脚本](../report.py) · [原始权重和生成核验](../audit.py)

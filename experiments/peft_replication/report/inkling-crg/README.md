# Inkling 2 Mini Base × CRG

**中间结果，已复核 1/10 档。** 训练和推理均为 d=3，seed 101。表中报告开发集十项 pass@1 的等权平均，以百分制展示。差值取串行减混合，单位为百分点。下表含 2 个已复核模型，合计 5,120 条主评回答与同量独立重放回答，逐题一致。

| 暴露量 | 更新步数 | 混合 LoRA | 串行 LoopLoRA | 差值 | 串行高 / 平 / 混合高 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 60 | 20.39 | 1.80 | −18.59 | 0 / 2 / 8 |

混合组每个点来自同一条训练轨迹。串行组每档从底座重新开始，完成全部任务后评测。单种子对照无法分离训练顺序、容量、优化器切换、损失权重和历史保护的各自影响。

[宏平均](averages.csv) · [逐任务与重放摘要](scores.csv) · [贡献与逐项剔除](comparison.csv) · [首次达到与后续回落](thresholds.csv) · [训练核算](training.csv) · [逐任务标定](calibration.csv) · [首任务重合部分](prefixes.csv)

首次达到只在表中已有的档位查找，空白表示尚未观测到。比值为混合预算除以串行预算。保留零分参照用于校核，不能据此判定学会。

## 混合 LoRA

| 任务 | 1k |
| --- | ---: |
| base conversion | 5.47 |
| binary alternation | 28.13 |
| binary matrix | 20.31 |
| caesar cipher | 0.00 |
| cryptarithm | 0.00 |
| isomorphic strings | 52.73 |
| jugs | 8.20 |
| rotate matrix | 45.31 |
| string manipulation | 43.36 |
| ab | 0.39 |

## 串行 LoopLoRA

| 任务 | 1k |
| --- | ---: |
| base conversion | 0.00 |
| binary alternation | 0.00 |
| binary matrix | 7.42 |
| caesar cipher | 0.00 |
| cryptarithm | 0.00 |
| isomorphic strings | 0.39 |
| jugs | 1.17 |
| rotate matrix | 5.47 |
| string manipulation | 3.52 |
| ab | 0.00 |

## 逐项差值（百分点）

| 任务 | 1k |
| --- | ---: |
| base conversion | −5.47 |
| binary alternation | −28.13 |
| binary matrix | −12.89 |
| caesar cipher | 0.00 |
| cryptarithm | 0.00 |
| isomorphic strings | −52.34 |
| jugs | −7.03 |
| rotate matrix | −39.84 |
| string manipulation | −39.84 |
| ab | −0.39 |

## Binary Alternation 与其余九项

按原实验的任务拆分分别计算分差。十项等权宏平均始终使用全部任务。

| 暴露量 | 十项分差 | Binary Alternation 分差 | 其余九项平均分差 |
| ---: | ---: | ---: | ---: |
| 1k | −18.59 | −28.13 | −17.53 |

## 原始回答检查

每格为混合 / 串行的题数。首个 token 即 EOS 的回答包含在空字符串中。仅含空白指至少有一个空白字符且无其他字符。达到上限指未生成 EOS，可能与文本列重叠。保留全部题目和原始计分规则。逐任务计数见 [scores.csv](scores.csv)。

| 暴露量 | 首个即 EOS | 空字符串 | 仅含空白 | 达到上限 | 格式有效 | 正确 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 0 / 1,094 | 0 / 1,094 | 0 / 362 | 22 / 432 | 2,443 / 285 | 522 / 46 |

[实验设置和预算](../../../../docs/studies/peft-scaling-replication/README.md) · [执行与核验](../../README.md)

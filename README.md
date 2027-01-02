# Scaling Continual Learning on Looped Transformers

**在 Looped Transformer 上，什么条件下串行学习可以接近混合训练？**

本文的写作、实验与复现工作在 `empirical_study` 分支进行。原实验来自 `motivation`，换机复现记录来自 `main`。两条历史分支保留原状。

| 入口 | 内容 |
| --- | --- |
| [研究问题与分解图](docs/empirical_study/README.md) | 从均分、逐题得失、训练顺序到循环轮次，按问题查证据 |
| [论文与主要数据](paper.md) · [文档索引](docs/README.md) | 实验设定、即时分与最终分、逐任务差距 |
| [同一道题在不同训练量下的表现](docs/empirical_study/exposure-dynamics/README.md) | 九档预算的得分与丢题分解、五档逐阶段变化、三幅图 |
| [分块、轮换和混合](docs/empirical_study/order-scale/protocol.md) · [循环读出](docs/empirical_study/loop-readout/protocol.md) | 三个配对种子、六种顺序、三个预算，区分选项内容、位置与字母 |
| [原实验总览](docs/motivation/README.md) · [比较协议](docs/motivation/protocol.md) | 两个底座、两个基准、三种训练方式的覆盖范围 |
| [训练量曲线](docs/motivation/exposure/README.md) · [逐任务查分](docs/motivation/README.md#按训练量查逐任务分数) | 固定任务集合，比较 1k 到 256k 的九档样本暴露量 |
| [任务数曲线](docs/motivation/task-count/README.md) | Ouro × CRG 五档训练量，每个阶段只比较同一组已见任务 |
| [后训练文献与数据核查](docs/empirical_study/post-training-evidence.md) | 持续 RLVR、跨领域评测及 Dolci 公开数据统计 |
| [Ouro 三领域实验](docs/empirical_study/ouro-pilot.md) | [结果总览](docs/empirical_study/ouro-pilot/results.md) · [阶段矩阵](docs/empirical_study/ouro-pilot/stages.md) · [11 套外部评测](docs/empirical_study/ouro-pilot/external.md) · [逐项观察](docs/empirical_study/ouro-pilot/observations.md) · [数据表](docs/empirical_study/ouro-pilot/tables/README.md) |
| [后训练诊断](docs/empirical_study/ouro-pilot/fixed-decode.md) | [指令组合](docs/empirical_study/ouro-pilot/rules.md) · [ARC 选项](docs/empirical_study/ouro-pilot/arc-check.md) · [MMLU-Pro 选项](docs/empirical_study/ouro-pilot/mmlu-check.md) · [无需 GPU 的图表核验](experiments/posttraining/README.md) |
| [历史数据与复现记录](docs/studies/motivation-handoff/README.md) · [本机复现命令](experiments/motivation_handoff/README.md) | 原机汇总、换机复评和重训分别保存 |

原实验使用 seed 101 和开发集。源机的[交接说明](docs/motivation/handoff/README.md)记录当时的分支、路径和环境。复现固定版本时请按本机复现命令操作。

<details>
<summary>历史资料 · LoopLoRA 方法实验（seed 11）</summary>

LoopLoRA 在冻结循环核的各轮复用逐任务 LoRA 增量。它用多个读出标定共享权重的低秩 Fisher 摘要，并约束后续任务引入的历史权重位移。两档主实验秩为 8 和 32。 [论文草稿](paper.md) · [写作与结果索引](docs/README.md) · [方法推导](docs/studies/shared-fisher-lora/method.md)

## 实验结果

Ouro-1.4B 和 Inkling 2 Mini Base 各自在 TRACE 和 CRG Algorithmic 上比较两档 LoopLoRA、六个顺序训练基线和一个离线混合训练基线。所有配置仅在原生末轮计算任务交叉熵，Ouro 为第 4 轮，Inkling 为第 3 轮。顺序训练每学完一项任务用 vLLM 评测全部测试任务，混合训练在相同累计步数评测。训练种子为 11，持续学习实验在各基准上固定一个任务顺序。

| 内容 | 入口 |
| --- | --- |
| 主结果与消融 | [论文表 1 和表 2](paper.md#实验结果汇总) · [32 张主结果矩阵](docs/README.md#主结果与阶段矩阵) · [Ouro 的 6 张消融矩阵](docs/README.md#ouro-秩-8-消融) |
| 离线混合 LoRA | [4 张混合训练矩阵](docs/README.md#离线混合训练) · [同等步数对比图](experiments/mixed-lora-seed11/report/performance-by-step.svg) · [逐任务分差](experiments/mixed-lora-seed11/report/comparison.md) · [配方和日志](experiments/mixed-lora-seed11/README.md) |
| 指标与资源 | [最终分数、即时分数、净习得、BWT、FWT、参数量与状态大小](experiments/trace-native-ce-seed11/report/comparison.md) · [精确数据](experiments/trace-native-ce-seed11/report/comparison.json) |
| 核验 | [计分与检查点](docs/README.md#计分与核验) · [训练与评测日志](docs/guides/swanlab.md) |

在安装项目依赖的 CPU 环境中运行 `python -m experiments.trace-native-ce-seed11.comparison --check-published` 复核顺序训练汇总表，运行 `python -m experiments.mixed-lora-seed11.report` 复核四张离线混合训练矩阵和预算。逐条生成文本和检查点保留在实验数据盘。

## 复现与归档

- [共享 LoRA 配方、GPU 预检与运行入口](experiments/trace-crg-shared-fisher-seed11/README.md)
- [Inkling 2 Mini Base 的三轮配方、预检与运行记录](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg)
- [六个顺序训练基线的配方与核验](experiments/trace-crg-seven-methods-seed11/README.md)
- [Ouro 的 vLLM 后端](docs/guides/ouro-vllm.md) · [SwanLab 日志指南](docs/guides/swanlab.md)
- [早期谱分段及补充实验](docs/README.md#补充实验与历史记录)

训练和推理在 [looplora/](looplora/)，核验在 [tests/](tests/)，配方、结果与日志在 [experiments/](experiments/)。

</details>

# LoopLoRA · motivation

**[换机接手 Scaling Continual Learning on LoopLMs](docs/motivation/handoff/README.md)** · [内网迁移与环境](docs/motivation/handoff/environment.md) · [检查点与续接](docs/motivation/handoff/runs.md)

## [动机实验报告总入口](docs/motivation/README.md)

本分支比较批内混合 LoRA、串行原始 LoRA 和串行 InfLoRA。按[增加每项数据量](docs/motivation/exposure/README.md)或[增加已训练任务数](docs/motivation/task-count/README.md)查看曲线、即时成绩和最终成绩。[旧版实验](docs/motivation/archive/README.md)单独归档。

[按模型、基准、方法和训练量查分](docs/motivation/README.md#按训练量查逐任务分数) · [结果解读](docs/motivation/notes/README.md) · [论文第 4.9 节](paper.md#49-混合训练与串行训练的数据量曲线)

<details>
<summary>主实验与论文资料（seed 11）</summary>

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

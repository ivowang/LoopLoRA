# LoopLoRA

LoopLoRA 在冻结循环核的各轮复用逐任务 LoRA 增量。它用多个读出标定共享权重的低秩 Fisher 摘要，并约束后续任务引入的历史权重位移。两档主实验秩为 8 和 32。 [论文草稿](paper.md) · [写作与结果索引](docs/README.md) · [方法推导](docs/studies/shared-fisher-lora/method.md)

## 实验结果

Ouro-1.4B 和 Inkling 2 Mini Base 各自在 TRACE 和 CRG Algorithmic 上完成了两档 LoopLoRA 和六个顺序训练基线的训练与评测。另设普通 LoRA 离线混合训练对照。所有配置仅在原生末轮计算任务交叉熵，Ouro 为第 4 轮，Inkling 为第 3 轮。每学完一项任务用 vLLM 评测全部测试任务，混合训练在相同累计步数评测。两套任务流均使用种子 11 和一个顺序。

| 内容 | 入口 |
| --- | --- |
| 主结果与消融 | [论文表 1 和表 2](paper.md#实验结果汇总) · [32 张主结果矩阵](docs/README.md#主结果与阶段矩阵) · [Ouro 的 6 张消融矩阵](docs/README.md#ouro-秩-8-消融) |
| 离线对照 | [混合训练矩阵](docs/README.md#离线混合训练) · [LoRA + mixed training 的预算和批次构造](experiments/mixed-lora-seed11/README.md) · [在线训练记录](experiments/mixed-lora-seed11/README.md#swanlab) |
| 指标与资源 | [最终分数、即时分数、净习得、BWT、FWT、参数量与状态大小](experiments/trace-native-ce-seed11/report/comparison.md) · [精确数据](experiments/trace-native-ce-seed11/report/comparison.json) |
| 核验 | [计分与检查点](docs/README.md#计分与核验) · [训练与评测日志](docs/guides/swanlab.md) |

在安装项目依赖的 CPU 环境中运行 `python -m experiments.trace-native-ce-seed11.comparison --check-published`，可用仓库内的矩阵和训练记录复核汇总表。逐条生成文本和检查点保留在实验数据盘。

## 复现与归档

- [共享 LoRA 配方、GPU 预检与运行入口](experiments/trace-crg-shared-fisher-seed11/README.md)
- [Inkling 2 Mini Base 的三轮配方、预检与运行记录](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg)
- [六个顺序训练基线的配方与核验](experiments/trace-crg-seven-methods-seed11/README.md)
- [Ouro 的 vLLM 后端](docs/guides/ouro-vllm.md) · [SwanLab 日志指南](docs/guides/swanlab.md)
- [早期谱分段及补充实验](docs/README.md#补充实验与历史记录)

训练和推理在 [looplora/](looplora/)，核验在 [tests/](tests/)，配方、结果与日志在 [experiments/](experiments/)。

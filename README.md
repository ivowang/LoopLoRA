# LoopLoRA

LoopLoRA 在冻结循环核的各轮复用逐任务 LoRA 增量。它用多个读出标定共享权重的低秩 Fisher 摘要，并约束后续任务引入的历史权重位移。两档主实验秩为 8 和 32。 [论文草稿](paper.md) · [写作与结果索引](docs/README.md) · [方法推导](docs/studies/shared-fisher-lora/method.md)

## 实验结果

Ouro-1.4B 的 CRG 主比较和消融采用四轮末轮任务监督，已核验各训练阶段对全部十个测试任务的表现。 [CRG 主表](experiments/trace-crg-shared-fisher-seed11/report/main-summary.md#crg-algorithmic) · [CRG 主比较矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md) · [CRG 消融](experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md)

TRACE 主比较及 Ouro 对应消融统一使用原生末轮监督并重跑。可从[两底座、两任务流的结果索引](docs/README.md#主结果与阶段矩阵)点击每个已核验的分数，直接查看完整阶段矩阵。 [Ouro 与 Inkling 的新配方](experiments/trace-native-ce-seed11/README.md)

## 复现与归档

- [共享 LoRA 配方、GPU 预检与运行入口](experiments/trace-crg-shared-fisher-seed11/README.md)
- [Inkling 2 Mini Base 的三轮配方、预检与运行记录](experiments/trace-native-ce-seed11/README.md#inkling-trace-与-crg)
- [六个基线的配方与核验](experiments/trace-crg-seven-methods-seed11/README.md)
- [Ouro 的 vLLM 后端](docs/guides/ouro-vllm.md) · [SwanLab 日志指南](docs/guides/swanlab.md)
- [早期谱分段及补充实验](docs/README.md#补充实验与历史记录)

训练和推理在 [looplora/](looplora/)，核验在 [tests/](tests/)，配方、结果与日志在 [experiments/](experiments/)。

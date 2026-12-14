# LoopLoRA

LoopLoRA 在冻结循环核的各轮复用逐任务 LoRA 增量。它用多个读出标定共享权重的低秩 Fisher 摘要，并约束后续任务引入的历史权重位移。两档主实验秩为 8 和 32。 [论文草稿](paper.md) · [写作与结果索引](docs/README.md) · [方法推导](docs/studies/shared-fisher-lora/method.md)

## 已核验的 Ouro-1.4B 结果

两档 Ours 和六条基线在 TRACE 官方顺序 1 与 CRG Algorithmic 上比较。每行使用一个训练阶段的检查点覆盖全部测试任务。

| 任务流 | 六条基线与两档 Ours | 秩 8 的三项消融与参照 |
| --- | --- | --- |
| TRACE 官方顺序 1 | [8×8 阶段矩阵](experiments/trace-crg-shared-fisher-seed11/report/trace-matrices.md) | [8×8 阶段矩阵](experiments/trace-crg-shared-fisher-seed11/report/trace-ablations.md) |
| CRG Algorithmic | [10×10 阶段矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-matrices.md) | [10×10 阶段矩阵](experiments/trace-crg-shared-fisher-seed11/report/crg-ablations.md) |

[主表与资源](experiments/trace-crg-shared-fisher-seed11/report/main-summary.md) · [消融汇总](experiments/trace-crg-shared-fisher-seed11/report/ablation-summary.md) · [按方法定位矩阵](docs/README.md)

## 复现与归档

- [共享 LoRA 配方、GPU 预检与运行入口](experiments/trace-crg-shared-fisher-seed11/README.md)
- [Inkling 2 Mini Base 的三轮配方、预检与运行记录](docs/README.md#inkling-2-mini-base-主比较)
- [六个基线的配方与核验](experiments/trace-crg-seven-methods-seed11/README.md)
- [Ouro 的 vLLM 后端](docs/guides/ouro-vllm.md) · [SwanLab 日志指南](docs/guides/swanlab.md)
- [早期谱分段及补充实验](docs/README.md#补充实验与历史记录)

训练和推理在 [looplora/](looplora/)，核验在 [tests/](tests/)，配方、结果与日志在 [experiments/](experiments/)。

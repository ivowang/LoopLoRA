# LoopLoRA

**谱分段 LoopLoRA** 在冻结的 Ouro 循环核上学习每任务的低秩更新。方法按奇异值顺序将分量分配到四轮，用第 2、3、4 轮的读出标定联合 Fisher，约束跨轮累计位移。主实验并列报告总秩 8 与 32，硬分段后每轮分别分配 2 与 8 个分量。 [论文方法](paper.md#3-方法)

## 论文主结果

两种秩预算的 Ours 和六个基线在 TRACE 官方顺序 1 与 CRG Algorithmic 上使用种子 11 和四轮 vLLM。每个阶段结束后评测全部任务，共得到 16 张完整矩阵。 [论文主表](paper.md#44-论文主结果) · [汇总与计分](experiments/trace-crg-fisher234-seed11/report/main-summary.md) · [按方法找表](docs/README.md#论文主结果) · [配置与复现](experiments/trace-crg-fisher234-seed11/README.md)

- [TRACE 官方顺序 1 · 八张 8×8 矩阵](experiments/trace-crg-fisher234-seed11/report/trace-matrices.md)
- [CRG Algorithmic · 八张 10×10 矩阵](experiments/trace-crg-fisher234-seed11/report/crg-matrices.md)

## 机制消融

以总秩 8、Fisher(2,3,4) 的 Ours 为参照，六项对照各有 TRACE 和 CRG 完整阶段矩阵。 [论文消融表](paper.md#45-总秩-8-的机制消融) · [12 张矩阵与计分](experiments/trace-crg-fisher234-rank8-ablation-seed11/report/summary.md) · [配方与日志](experiments/trace-crg-fisher234-rank8-ablation-seed11/README.md)

## 补充实验

TRACE 两顺序深度实验使用总秩 8 的 LoopLoRA，比较两轮与四轮在同一测试子集上的表现。扩秩、Fisher 标定深度和其他机制实验见文档索引。 [TRACE 两顺序结果](docs/studies/spectral-looplora/README.md) · [补充实验复现](experiments/trace-spectral-vllm-seed11/README.md) · [补充实验与历史记录](docs/README.md#补充实验与历史记录)

## 仓库结构

| 路径 | 内容 |
|---|---|
| [paper.md](paper.md) | 论文方法、主结果、补充实验与局限 |
| [docs/](docs/README.md) | 文档索引与常用入口 |
| [docs/studies/](docs/studies/) | 各研究线的方法、结果与诊断 |
| [experiments/trace-crg-fisher234-seed11/](experiments/trace-crg-fisher234-seed11/README.md) | 双秩 Ours 主实验、16 张矩阵及复现 |
| [总秩 8 消融](experiments/trace-crg-fisher234-rank8-ablation-seed11/README.md) | 六项对照、12 张矩阵及复现 |
| [experiments/trace-crg-seven-methods-seed11/](experiments/trace-crg-seven-methods-seed11/README.md) | 六个基线的配置、归档及核验 |
| [experiments/trace-spectral-vllm-seed11/](experiments/trace-spectral-vllm-seed11/README.md) | TRACE 两顺序深度实验的 vLLM 入口与复现 |
| [docs/guides/](docs/guides/) | 模型、数据、后端和历史结果复现 |
| [experiments/trace-order1-seed11/](experiments/trace-order1-seed11/README.md) · [顺序 2](experiments/trace-order2-seed11/README.md) | 原训练配方、检查点索引和 Transformers 结果 |
| [looplora/](looplora/) | Ouro、适配器、训练、评测和复现入口 |
| [tests/](tests/) | 训练、评分、检查点和归档核验 |

LoRA 方法使用 `looplora.run` 训练，通过 `looplora.deferred` 调用 vLLM 评测。两个 prompt 方法的训练和 vLLM 评测入口是 `looplora.prompt_evaluation`。谱段和历史正则分别实现在 `looplora.spectral` 与 `looplora.spectral_fisher`。

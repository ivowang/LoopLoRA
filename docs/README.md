# LoopLoRA 文档

## 论文主结果

两种秩预算的 Ours 和六个基线各有两张完整矩阵。行是学完当前任务的训练阶段，列是全部测试任务。冻结 Ouro 的阶段 0 分数在每套 benchmark 中共用。 [论文主表](../paper.md#44-论文主结果) · [汇总与预算](../experiments/trace-crg-fisher234-seed11/report/main-summary.md)

| 方法 | [TRACE 官方顺序 1](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md) | [CRG Algorithmic](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md) |
| --- | --- | --- |
| LoRA | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#lora) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#lora) |
| O-LoRA | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#o-lora) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#o-lora) |
| SD-LoRA | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#sd-lora) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#sd-lora) |
| InfLoRA | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#inflora) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#inflora) |
| HiDe-Prompt | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#hide-prompt) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#hide-prompt) |
| CODA-Prompt | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#coda-prompt) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#coda-prompt) |
| Ours，秩 8 | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#ours-rank-8) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#ours-rank-8) |
| Ours，秩 32 | [8×8](../experiments/trace-crg-fisher234-seed11/report/trace-matrices.md#ours-rank-32) | [10×10](../experiments/trace-crg-fisher234-seed11/report/crg-matrices.md#ours-rank-32) |

## 机制消融

以总秩 8、Fisher(2,3,4) 的 Ours 为参照。报告包括最终、即时、迁移、逐轮范数及生成耗时。 [论文消融表](../paper.md#45-总秩-8-的机制消融) · [六项对照定义](studies/fisher234-rank8-ablation/README.md) · [结果汇总](../experiments/trace-crg-fisher234-rank8-ablation-seed11/report/summary.md) · [TRACE 六张 8×8 矩阵](../experiments/trace-crg-fisher234-rank8-ablation-seed11/report/trace-matrices.md) · [CRG 六张 10×10 矩阵](../experiments/trace-crg-fisher234-rank8-ablation-seed11/report/crg-matrices.md)

## 方法、复现与日志

| 想查什么 | 入口 |
| --- | --- |
| 谱分段与联合 Fisher | [论文方法](../paper.md#3-方法) |
| 六个基线在 Ouro 上的实现 | [基线说明](../paper.md#42-对比基线) · [两个 prompt 移植](../experiments/trace-crg-seven-methods-seed11/README.md#prompt-methods-on-ouro) · [LoRA 基线细节](studies/spectral-looplora/baselines.md) |
| 主实验如何复现 | [两种秩的配方与复现](../experiments/trace-crg-fisher234-seed11/README.md) · [对应的六个基线](../experiments/trace-crg-seven-methods-seed11/README.md) · [Ouro 的 vLLM 后端](guides/ouro-vllm.md) |
| 任务顺序、数据和计分 | [论文实验设置](../paper.md#41-实验设置) · [TRACE 数据](studies/spectral-looplora/protocol.md) · [CRG 生成划分](../experiments/crg-algorithmic-seed11/README.md#数据与训练预算) |
| 实验日志和核验 | [Rank 8 核验](../experiments/trace-crg-fisher234-rank8-seed11/review.md) · [Rank 32 核验](../experiments/trace-crg-fisher234-seed11/review.md) · [基线日志与复核](../experiments/trace-crg-seven-methods-seed11/review.md) · [当前主结果的精确分数与溯源](../experiments/trace-crg-fisher234-seed11/report/main-summary.json) |
| 查看 SwanLab | [Rank 8 主轨迹](../experiments/trace-crg-fisher234-rank8-seed11/swanlab-runs.json) · [Rank 32 主轨迹](../experiments/trace-crg-fisher234-seed11/rank32-swanlab-runs.json) · [消融追踪](../experiments/trace-crg-fisher234-rank8-ablation-seed11/swanlab-runs.json) · [基线追踪](../experiments/trace-crg-seven-methods-seed11/swanlab-runs.json) · [追踪指南](guides/swanlab.md) |

## 补充实验与历史记录

| 研究线 | 训练范围 | 方法、结果与分析 |
| --- | --- | --- |
| TRACE 两顺序配对深度，总秩 8 | 两顺序各八任务 | [五方法结果](studies/spectral-looplora/README.md) · [顺序 1 矩阵](studies/spectral-looplora/vllm-order-1.md) · [顺序 2 矩阵](studies/spectral-looplora/vllm-order-2.md) · [复现](../experiments/trace-spectral-vllm-seed11/README.md) |
| 早期 CRG 四方法对照 | Algorithmic 十任务 | [结果与分析](../experiments/crg-algorithmic-seed11/results.md) · [四张矩阵](../experiments/crg-algorithmic-seed11/report/summary.md) · [数据与复现](../experiments/crg-algorithmic-seed11/README.md) |
| Benchmark 选型 | TRACE 与 CRG | [文献与选型记录](studies/benchmark-selection/2026-12-review.md) |
| 原谱分段 LoopLoRA 的 Transformers 评测 | 两顺序各八任务 | [两顺序汇总](studies/spectral-looplora/transformers-results.md) · [SD-LoRA 检查点诊断](studies/spectral-looplora/sd-lora-audit.md) · [原始评测复现](guides/reproduce-spectral-looplora.md) |
| 四轮增益 LoopLoRA | 两顺序各八任务 | [方法与四组对照](studies/depth-gain/method.md) · [结果与阶段矩阵](studies/depth-gain/results.md) · [复现](../experiments/trace-depth-gain-seed11/README.md) |
| 逐分量谱路由与整体增益，联合 Fisher | 两顺序各八任务 | [方法](studies/spectral-fisher-routing/method.md) · [结果与矩阵](studies/spectral-fisher-routing/README.md) |
| 每轮秩 8 的硬谱分段 | 两顺序各八任务 | [方法](studies/spectral-rank32/method.md) · [结果与矩阵](studies/spectral-rank32/README.md) · [实验配方](../experiments/trace-spectral-rank32-seed11/README.md) |
| 深度 2、3、4 的联合 Fisher，硬分段总秩 8 | 两顺序各八任务 | [方法](studies/spectral-fisher-depths/method.md) · [四深度结果、pass@1 与矩阵](studies/spectral-fisher-depths/README.md) · [实验配方](../experiments/trace-spectral-fisher-depths-seed11/README.md) |
| 四读出联合 Fisher 与静态 InfLoRA，硬分段总秩 8 | 两顺序各八任务 | [可视化分析](studies/spectral-fisher-all-depths/visual-analysis.md) · [方法与对照](studies/spectral-fisher-all-depths/method.md) · [四深度结果、pass@1 与矩阵](studies/spectral-fisher-all-depths/README.md) · [实验配方](../experiments/trace-spectral-fisher-all-depths-seed11/README.md) |
| Fisher(2,3,4) 与静态 InfLoRA，四轮训练后的深度外推 | 两顺序各八任务，均四轮重训 | [额外循环的权重设置](studies/eight-inference-depths/method.md) · [八轮推理结果和阶段矩阵](studies/eight-inference-depths/depth-8.md) · [实验配方与核验](../experiments/trace-eight-inference-depths-seed11/README.md) |
| 逐轮残差 InfLoRA 与静态 InfLoRA，vLLM | 两顺序各八任务 | [方法](studies/residual-inflora/method.md) · [结果与矩阵](studies/residual-inflora/README.md) · [顺序差分解](studies/residual-inflora/order-sensitivity.md) |
| 逐轮系数与历史读出响应的四组对照 | 两顺序各八任务 | [方法](studies/loop-response/method.md) · [实验协议](studies/loop-response/README.md) · [结果及机制诊断](studies/loop-response/results.md) |
| 谱分段 InfLoRA 与静态 InfLoRA | 两顺序各八任务 | [方法](studies/spectral-inflora/method.md) · [结果](studies/spectral-inflora/README.md) · [循环共享约束分析](studies/spectral-inflora/loop-analysis.md) |
| 可学习谱路由、全共享与逐轮整体增益 | 两顺序各八任务 | [方法](studies/learned-spectral-routing/method.md) · [结果与同范数干预](studies/learned-spectral-routing/README.md) |
| 部分共享谱路由与读出敏感的历史保护 | 两顺序各前两个任务 | [方法](studies/inflora-mechanisms/method.md) · [机制实验](studies/inflora-mechanisms/README.md) |

运行配置、原始分数、核验与日志通过各研究线结果页链接到 [实验归档](../experiments/)。

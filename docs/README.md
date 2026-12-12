# LoopLoRA 文档

## 常用入口

| 想查什么 | 入口 |
| --- | --- |
| TRACE 与 CRG 的七方法对照 | [总表与预算](../experiments/trace-crg-seven-methods-seed11/report/summary.md) · [TRACE 七张矩阵](../experiments/trace-crg-seven-methods-seed11/report/trace-matrices.md) · [CRG 七张矩阵](../experiments/trace-crg-seven-methods-seed11/report/crg-matrices.md) · [实验协议与复现](../experiments/trace-crg-seven-methods-seed11/README.md) |
| CRG 四轮持续学习 | [结果与分析](../experiments/crg-algorithmic-seed11/results.md) · [完整阶段矩阵](../experiments/crg-algorithmic-seed11/report/summary.md) · [数据与运行入口](../experiments/crg-algorithmic-seed11/README.md) |
| TRACE 之后用什么 benchmark | [近期文献与四轮实验配方](studies/benchmark-selection/2026-12-review.md) |
| 四轮增益 LoopLoRA | [方法与四组对照](studies/depth-gain/method.md) · [结果与阶段矩阵](studies/depth-gain/results.md) · [复现](../experiments/trace-depth-gain-seed11/README.md) |
| 谱分段 LoopLoRA 与主实验 | [论文方法](../paper.md#3-方法) · [五方法结果](studies/spectral-looplora/README.md) · [顺序 1 矩阵](studies/spectral-looplora/vllm-order-1.md) · [顺序 2 矩阵](studies/spectral-looplora/vllm-order-2.md) |
| TRACE 数据、任务顺序和评分 | [实验协议](studies/spectral-looplora/protocol.md) · [基线实现](studies/spectral-looplora/baselines.md) |
| 在 vLLM 上复现主实验 | [准备、训练、重放与汇总](../experiments/trace-spectral-vllm-seed11/README.md) · [Ouro 后端](guides/ouro-vllm.md) |
| 核对原始评测 | [Transformers 归档复现](guides/reproduce-spectral-looplora.md) |
| 查看正在运行的实验指标 | [SwanLab 的 loora 项目与记录口径](guides/swanlab.md) |

## 研究记录

下表归档已完成的 Ouro-1.4B、TRACE、种子 11 实验。

| 研究线 | 训练范围 | 方法、结果与分析 |
| --- | --- | --- |
| 原谱分段 LoopLoRA 的 Transformers 评测 | 两顺序各八任务 | [两顺序汇总](studies/spectral-looplora/transformers-results.md) · [SD-LoRA 检查点诊断](studies/spectral-looplora/sd-lora-audit.md) |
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

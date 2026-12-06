# TRACE 两顺序逐轮残差实验

在冻结 Ouro-1.4B 上使用 TRACE 官方两条顺序和种子 11。每条顺序训练八个任务，每个任务遍历五次训练集，合计 2,220 次更新。逐轮残差的方向上限为 2，共享热身比例 0.20，共享和残差系数学习率分别为 \(5\times10^{-4}\) 与 \(2.5\times10^{-3}\)。两轮采用配对面板，四轮同时报告完整测试与配对面板。对照使用原静态 InfLoRA 的阶段检查点，在同一引擎和样本上全部重评。 [结果表](../../docs/results/trace-inflora-residual-vllm-seed11.md) · [方法](../../docs/inflora-residual.md)

## 复现和归档

训练和评测入口、模型版本、数据清单及原静态检查点的准备步骤见 vLLM 复现文档。准备时用 `runner.py prepare` 校验原文件并生成四份锁定配方。随后用 `runner.py run` 在最多四张空闲卡上生成冻结参考、训练残差组并评测。运行目录保留阶段进度，可继续补评。

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
root=/data0/ziyi/looplora/trace-inflora-residual-vllm-seed11-20261206
CUDA_VISIBLE_DEVICES='' python experiments/trace-inflora-residual-vllm-seed11/report.py --root "$root"
~~~

报告入口核验 64 个阶段与深度组合的评测分片、任务样本身份、32 个阶段检查点 SHA-256、共同冻结参考和训练批次计数，然后重算比较表。大型检查点留在数据盘。归档索引记录实际路径和摘要。 [vLLM 运行说明](../../docs/vllm-evaluation.md) · [归档索引](artifacts.json) · [四组运行记录](reference/) · [调度与冻结日志](logs/) · [独立审查及 GPU 对照](review.md)

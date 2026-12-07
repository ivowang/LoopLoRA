# TRACE 两顺序逐轮残差实验

在冻结 Ouro-1.4B 上使用 TRACE 官方两条顺序和种子 11。每条顺序训练八个任务，每个任务遍历五次训练集，合计 2,220 次更新。逐轮残差的方向上限为 2，共享热身比例 0.20，共享和残差系数学习率分别为 \(5\times10^{-4}\) 与 \(2.5\times10^{-3}\)。两轮采用固定测试子集，四轮同时报告完整测试与同一个子集。静态对照使用原 InfLoRA 的阶段检查点，在同一引擎和样本上评测。 [总表与阶段矩阵](../../docs/results/trace-inflora-residual-vllm-seed11/README.md) · [方法](../../docs/inflora-residual.md)

## 复现和归档

训练和评测入口、模型版本、数据清单及原静态检查点的准备步骤见 vLLM 复现文档。准备时用 `runner.py prepare` 校验原文件并生成四份锁定配方。随后用 `runner.py run` 在最多四张空闲卡上生成冻结参考、训练残差组并评测。运行目录保留阶段进度，可继续补评。

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
root=/data0/ziyi/looplora/trace-inflora-residual-vllm-seed11-20261206
CUDA_VISIBLE_DEVICES='' python experiments/trace-inflora-residual-vllm-seed11/report.py --root "$root"
~~~

报告入口核验 64 个阶段与深度组合的评测分片、任务样本身份、32 个阶段检查点 SHA-256、共同冻结参考和训练批次计数，然后重算比较表。大型检查点留在数据盘。归档索引记录实际路径和摘要。 [vLLM 运行说明](../../docs/vllm-evaluation.md) · [归档索引](artifacts.json) · [四组运行记录](reference/) · [调度与冻结日志](logs/) · [独立审查及 GPU 对照](review.md)

## 完整阶段矩阵

八张 8 × 8 表共使用 512 个任务得分。原评测归档提供 260 个，另有 252 个从相同阶段检查点补评。补评使用同一 vLLM、固定样本、prompt 和生成参数。深度 2 每组补 21 项，深度 4 每组补 42 项。数值记录包含样本数、有序样本 ID 摘要、阶段检查点 SHA-256 与评测器身份。 [补评分数](supplementary-scores/)

可用仓库归档在 CPU 上重建两份阶段表。

~~~bash
bundle=experiments/trace-inflora-residual-vllm-seed11
results=docs/results/trace-inflora-residual-vllm-seed11
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' python "$bundle/stage_task_matrices.py" render \
  --output-dir "$results"
~~~

要重跑缺失的阶段任务评分，在原实验完成后用每张空闲卡执行一个顺序、方法和深度的组合。下例为顺序 1 的静态 InfLoRA 深度 4。可将顺序改为 `order2`，方法改为 `inflora_residual`，深度改为 `2`。每次调用为该组合指定独立的输出文件，已验证完成的阶段会在重启时复用。

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
root=/data0/ziyi/looplora/trace-inflora-residual-vllm-seed11-20261206
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python "$bundle/stage_task_matrices.py" evaluate \
  --root "$root" --order order1 --method inflora --depth 4 \
  --output "$root/supplementary-scores/order-1/inflora/depth-4.json"
~~~

把 `render` 的 `--supplement-dir` 指向数据盘的 `supplementary-scores`，即可用重跑结果生成两份表。补评汇总和原协议的即时、最终、BWT 指标使用同一批已归档的对角线和末行数据。

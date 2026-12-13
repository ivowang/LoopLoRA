# TRACE 联合 Fisher 谱路由实验

使用冻结的 Ouro-1.4B、TRACE 官方两条八任务顺序、种子 11。每条顺序分别训练逐分量谱路由和逐轮整体增益。两组使用相同的联合 Fisher 历史正则。 [方法](../../docs/studies/spectral-fisher-routing/method.md) · [硬分段参考](../../docs/studies/spectral-looplora/README.md)

## 配方与评测

从早期 TRACE 两顺序的秩 8 硬分段配方派生。每任务每投影秩 8、训练五遍、有效批 16、最长 2,048 token、学习率 0.0003。沿用历史强度 0.1、宽度 8 的探针、秩 24 的 Fisher 摘要和 0.2 倍的两轮辅助 CE。两组在约 10% 热身后用均匀路由切入谱参数化，随后训练路由和谱因子。强度学习率为 0.00075，路由学习率为 0.01。均匀配比下，每轮系数是强度的 1/2，对应原硬谱过渡在均匀端点的 1/4 和原强度学习率的缩放。 [正式数据与训练协议](../../docs/studies/spectral-looplora/protocol.md)

四条轨迹共用重新生成的冻结 Ouro 参考和 vLLM 0.18.0。每个训练阶段后评测八项任务。深度 2 用 1,817 条配对样本。深度 4 用 7,794 条完整测试样本，同时保留同一子集的分数。本实验的汇总表比较最终宏均分、即时分数、BWT，以及同样本的两轮到四轮增幅。深度 4 的完整测试和配对子集在汇总中各自标明。

## 实现和核验

注册联合 Fisher 的逐分量与整体增益配方，复用现有谱因子、Fisher 标定和 vLLM 装载路径。CPU 测试覆盖历史惩罚到路由的梯度、冻结分支恢复和逐轮因子打包。正式运行先生成共享冻结参考，再用真实 Ouro 的小规模两阶段训练核验两组路由和历史冻结，在两种推理深度对照 Transformers 和 vLLM 的目标 token 概率。正式训练用完整的五遍配方。 [独立核验](review.md)

## 复现

从仓库根目录在已有 Python 3.11 环境运行。调度器以最多四张空闲 GPU 执行分阶段任务。 [环境](../../docs/guides/ouro-vllm.md) · [数据与模型准备](../../docs/guides/reproduce-spectral-looplora.md#环境与输入)

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-spectral-fisher-routing-seed11
output=/data0/ziyi/looplora/trace-spectral-fisher-routing-seed11-repro
python "$bundle/runner.py" prepare --output "$output"
python "$bundle/runner.py" run --output "$output" --gpu-limit 4
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$output"
```

用 `runner.py status --output "$output"` 查看完成的训练和评测。备份配置、训练记录、分数和检查点摘要后，可在 CPU 上重建两条顺序的汇总与完整阶段矩阵。

## 结果与归档

正式运行保存在 `/data0/ziyi/looplora/trace-spectral-fisher-routing-seed11-20261208`，代码提交为 `a994045`。仓库中保存配置、冻结参考、预检、64 份正式评测分片和训练与评测日志。数据盘上 32 个正式阶段检查点和 4 个预检检查点通过 SHA-256 核验。 [结果总览](../../docs/studies/spectral-fisher-routing/README.md) · [归档索引](artifacts.json) · [汇总数据](report/summary.json)

用已有 JSON 复算汇总时，指定 `reference/` 为输入目录。

```bash
bundle=experiments/trace-spectral-fisher-routing-seed11
archive_report=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$bundle/reference" --output "$archive_report"
cmp "$bundle/report/summary.json" "$archive_report/summary.json"
```

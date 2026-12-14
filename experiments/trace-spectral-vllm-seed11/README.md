# TRACE 两顺序深度实验的 vLLM 复现

Ouro-1.4B、TRACE 官方两条八任务顺序、种子 11。按总秩 8 配方从冻结 Ouro 重新训练两条谱分段轨迹。旧谱分段以及顺序 LoRA、O-LoRA、InfLoRA、SD-LoRA 使用各自的原始训练检查点做 vLLM 重放。旧谱分段提供同后端的训练复现参照。 [方法](../../docs/studies/spectral-looplora/method.md) · [数据和训练协议](../../docs/studies/spectral-looplora/protocol.md) · [复现核验](review.md) · [论文主实验](../trace-crg-seven-methods-seed11/README.md)

每条轨迹在深度 2 和 4 各评测八个阶段，每阶段测试全部八项任务。深度 2 使用固定的 1,817 条样本，深度 4 用完整的 7,794 条样本，并保留同一固定子集的分数。所有评测共用同一 vLLM 版本和冻结模型参考。

## 复现

从仓库根目录在 Python 3.11 环境执行。调度器校验数据清单、Ouro 权重和原始检查点摘要，先在两个深度验证实际检查点的 vLLM 加载及后两轮谱段的作用，再使用空闲 GPU 跑训练和评测。默认最多四张卡。 [依赖与后端](../../docs/guides/ouro-vllm.md) · [数据与模型准备](../../docs/guides/reproduce-spectral-looplora.md#环境与输入)

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-spectral-vllm-seed11
output=/data0/ziyi/looplora/trace-spectral-vllm-seed11-repro
python "$bundle/runner.py" prepare --output "$output"
python "$bundle/runner.py" run --output "$output" --gpu-limit 4
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$output"
```

如需指定数据、权重和 GPU，分别使用 `prepare --manifest`、`--cache-dir`、`--checkpoint-roots <顺序1目录> <顺序2目录>` 和 `run --gpus 0 1 2 3`。用 `runner.py status --output "$output"` 查看各组进度。使用相同代码和输出目录续跑会复用已提交的阶段检查点和评测分片。

## 运行产物

正式运行保存在 `/data0/ziyi/looplora/trace-spectral-vllm-seed11-20261208`，源码提交为 `35ffab2`。新训练的谱分段结果位于 `train/order*/looplora/`，重放结果位于 `replay/order*/<方法>/`。配置、冻结参考、训练统计、192 份阶段与深度分片及日志已归档于仓库。新训练权重保存在数据盘，文件路径与 SHA-256 见索引。 [归档索引](artifacts.json) · [原顺序 1 配方与检查点索引](../trace-order1-seed11/README.md) · [原顺序 2 配方与检查点索引](../trace-order2-seed11/README.md)

汇总核验样本标识、检查点摘要、评测器和训练计数。已有归档可在 CPU 上重建五方法汇总、复现差值和两份完整矩阵。 [五方法结果](../../docs/studies/spectral-looplora/README.md) · [汇总数据](report/summary.json) · [顺序 1 矩阵](../../docs/studies/spectral-looplora/vllm-order-1.md) · [顺序 2 矩阵](../../docs/studies/spectral-looplora/vllm-order-2.md)

```bash
bundle=experiments/trace-spectral-vllm-seed11
archive_report=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$bundle/reference" --output "$archive_report"
cmp "$bundle/report/summary.json" "$archive_report/summary.json"
```

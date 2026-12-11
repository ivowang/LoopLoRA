# TRACE 四轮增益实验

[方法](../../docs/studies/depth-gain/method.md) · [独立评审](review.md)

在 Ouro-1.4B 上使用 TRACE 两条官方顺序、种子 11，分别从冻结底座训练八个阶段。每个阶段学习训练切分的至多 1,000 条选定样本，共五遍。每个方法每任务每投影的秩预算为 8。有效批量为 16，微批最多 16 条和 8,192 个 padded token，长度上限为 2,048。四轮模型使用第 4 轮的目标 token CE，AdamW 梯度裁剪上限为 1。InfLoRA 沿用四轮投影输入和限额 128 的标定切分。 [TRACE 与基线设置](../../docs/studies/spectral-looplora/baselines.md)

| 方法 | 因子学习率 | 系数学习率 |
| --- | ---: | ---: |
| 四轮增益 LoopLoRA | 0.0003 | 0.005 |
| 固定增益对照 | 0.0003 | 固定为 1 |
| InfLoRA | 0.0005 | — |
| SD-LoRA | 0.001 | 0.008 |

因子学习率沿用普通 LoRA 和基线的已有开发选择。共享增益表预先固定学习率为 0.005，为此前逐投影谱路由学习率的一半。SD-LoRA 使用已核验的共享幅度实现。此次将所有方法统一为第 4 轮单读出训练，因此重新训练两种基线。 [SD-LoRA 归档与核验](../../docs/studies/spectral-looplora/sd-lora-audit.md) · [谱路由配方](../trace-learned-routing-seed11/README.md)

每个阶段用同一个 vLLM 0.18.0 评分协议测试全部八项任务，共 7,794 条完整样本。为每条轨迹保存 8 行训练阶段 × 8 列评测任务的矩阵。报告第八阶段宏平均、即时习得、相对学习前的即时增益、BWT 和五个准确率任务的贪心 pass@1。冻结底座提供共享的阶段 0。

## 运行

使用现有 Ouro 模型、已核验 TRACE 数据和 repo 的 Python 环境。运行目录应位于数据盘。 [环境和下载](../../docs/guides/reproduce-spectral-looplora.md#环境与输入)

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
study=experiments/trace-depth-gain-seed11
output=/data0/ziyi/looplora/trace-depth-gain-seed11
python "$study/runner.py" prepare --output "$output"
python "$study/runner.py" run --output "$output" --gpus 0 1 2 3
```

同一源码和输出目录支持续跑已提交的训练阶段与评测分片。正式作业前，每组在真实 Ouro 上训练两个短阶段，覆盖 8,192 padded token 的长批和 vLLM 阶段切换。GPU 0–3 共享训练和阶段评测队列。`status` 查看训练与评测数量。`report.py` 从完成的运行目录核验检查点、数据、训练计数和评分分片，再生成结果表。

```bash
python "$study/runner.py" status --output "$output"
python "$study/report.py" --root "$output"
python -m experiments.swanlab_tracking "$output"
```

SwanLab 在 `loora` 项目下记录各阶段的损失、深度增益、任务成绩和进度。 [SwanLab](../../docs/guides/swanlab.md)

## 结果与归档

八条轨迹的配置、冻结参考、完整评分分片和原始日志保存在本目录。检查点在数据盘，索引逐个记录 SHA-256。 [结果与遗忘分析](../../docs/studies/depth-gain/results.md) · [完整主表](report/summary.md) · [顺序 1 矩阵](report/order-1.md) · [顺序 2 矩阵](report/order-2.md) · [归档索引](artifacts.json)

# TRACE 与 CRG 的三读出 Fisher，谱分段总秩 8

这两条轨迹提供论文的 Rank 8 Ours 主结果。TRACE 最终 OP 为 55.68，CRG 最终宏平均 pass@1 为 26.83%。 [两种秩并列的主结果](../trace-crg-fisher234-seed11/report/main-summary.md) · [Rank 8 与基线的快照](report/primary/main-summary.md) · [快照的 TRACE 矩阵](report/primary/trace-matrices.md) · [快照的 CRG 矩阵](report/primary/crg-matrices.md)

两条轨迹分别从冻结的 Ouro-1.4B 开始，使用种子 11。每个新任务在循环核的 Q/V 投影上学习总秩 8 的更新，过渡结束后四轮各使用 2 个按奇异值降序排列的分量。每次任务结束后用 128 条当前任务样本，对第 2、3、4 轮的读出等权标定联合 Fisher。探针宽度 8，摘要秩 24，历史正则强度 0.1。 [历史谱分段方法](../../docs/studies/spectral-looplora/method.md)

| Benchmark | 完整任务流 | 监督训练 | 每阶段测试 |
| --- | --- | --- | --- |
| TRACE | 官方顺序 1，8 任务 | 最多 1,000 条/任务，5 遍，四轮 CE + 0.2 × 两轮 CE | 全部 8 个测试任务，共 7,794 条 |
| CRG | Algorithmic 官方顺序，10 任务 | 1,600 条/任务，3 遍，四轮 CE | 全部 10 个测试任务，共 4,000 条 |

训练与 vLLM 评测均执行四轮。任务流、测试划分和计分与六种已核验的基线配方对齐。相对早期总秩 32 的配方，本实验同时改变了总秩和 Fisher 读出。此前 TRACE 总秩 8 的两读出和三读出结果提供历史同秩参考。 [基线归档](../trace-crg-seven-methods-seed11/README.md) · [TRACE 既有同秩对照](../../docs/studies/spectral-fisher-depths/README.md)

## 复现

从仓库根目录运行。要复现原始运行源码，使用提交 `dc29c20`。调度器使用物理 GPU 租约，在 GPU 0–3 的空闲卡上并行训练和评测。单个阶段的检查点提交后即可开始该阶段的 vLLM 评测。检查点、CRG 逐题生成和原始日志位于数据盘，已提交的阶段可续跑。准备阶段核验数据划分和两条配置。TRACE 在当前后端生成四轮冻结参考，CRG 可复用同一后端下已核验的冻结底座逐题结果。

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python_bin=/root/miniconda3/envs/sea/bin/python
study=experiments.trace-crg-fisher234-rank8-seed11
output=/data0/ziyi/looplora/trace-crg-fisher234-rank8-seed11
"$python_bin" -m "$study.runner" prepare --output "$output"
"$python_bin" -m "$study.stage_scheduler" --output "$output"
```

可通过 `--gpus` 指定候选卡，调度器最多同时使用四张卡。用已有登录会话同步项目 `loora`。

```bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking "$output"
```

两条轨迹的目录为 `trace/looplora/` 和 `crg/looplora/`。各轨迹的 `results.json` 包含冻结参考、完整的阶段 × 任务矩阵、逐阶段训练计数和四轮指标。 [锁定配置](configurations/) · [SwanLab 运行](swanlab-runs.json) · [追踪指南](../../docs/guides/swanlab.md)

训练评测完成后，复核每阶段的任务覆盖、训练暴露量、Fisher 标定计数和检查点摘要，并逐题重新计分 CRG 的生成结果。汇总与矩阵由以下命令生成。

```bash
CUDA_VISIBLE_DEVICES='' "$python_bin" -m "$study.report" --root "$output" --output "$output/report"
CUDA_VISIBLE_DEVICES='' "$python_bin" -m "$study.promote" --root "$output" --output "$output/report/primary"
```

第二条命令用已核验的两张新 Ours 矩阵和六个基线的历史矩阵重建七方法主结果。共同的阶段零分数与新 Ours 配方一致。

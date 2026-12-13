# TRACE 四读出 Fisher 与静态 InfLoRA

Ouro-1.4B，TRACE 两条官方八任务顺序，种子 11。两组每任务每投影的总秩均为 8。Ours 用硬谱分段和深度 1、2、3、4 的等权联合 Fisher 从冻结底座训练。静态 InfLoRA 用早期 TRACE 两顺序的检查点重放。 [方法](../../docs/studies/spectral-fisher-all-depths/method.md) · [TRACE 两顺序参考实验](../trace-spectral-vllm-seed11/README.md)

四种推理深度和两组方法共用 7,794 条完整测试样本。每个训练阶段都评测全部八项任务。结果同时保留原固定子集和五项准确率任务的贪心 pass@1。 [评分口径](../../docs/studies/spectral-fisher-all-depths/method.md#实验配方)

## 复现

从仓库根目录使用 Python 3.11。调度器验证真实 Ouro 的标定、原检查点和两个方法在四种深度的读出。全部预检通过后，最多租用四张闲置 GPU 训练和评测。 [数据和模型](../../docs/guides/reproduce-spectral-looplora.md#环境与输入) · [vLLM 后端](../../docs/guides/ouro-vllm.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-spectral-fisher-all-depths-seed11
output=/data0/ziyi/looplora/trace-spectral-fisher-all-depths-seed11-repro
python "$bundle/runner.py" prepare --output "$output"
python "$bundle/runner.py" run --output "$output" --gpu-limit 4
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$output"
~~~

用 `runner.py status --output "$output"` 查看进度。同一源码和输出目录可从已提交的阶段和分片续跑。

## 结果归档

两种方法在两条顺序、八个训练阶段和四种推理深度上的 128 份评测分片已归档。检查点保存在数据盘，归档索引记录路径和 SHA-256。正式运行源码为 `68fe63b81483cb02423426c29c0c1b229bdef78c`。 [中文结果](../../docs/studies/spectral-fisher-all-depths/README.md) · [归档索引](artifacts.json) · [核验](review.md)

CPU 可从 `reference/` 重建两份阶段矩阵和汇总 JSON、Markdown。

~~~bash
bundle=experiments/trace-spectral-fisher-all-depths-seed11
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD:/root/.cache/looplora/vendor" \
  python "$bundle/report.py" --root "$bundle/reference" --output /tmp/looplora-fisher1234-report
~~~

每份阶段矩阵按训练阶段为行、评测任务为列。 [顺序 1 矩阵](report/order1-matrices.md) · [顺序 2 矩阵](report/order2-matrices.md) · [汇总](report/summary.md) · [原始分片](reference/) · [日志](logs/)

归档支持重建逐阶段曲线、深度增益、即时学习与历史变化、逐任务差值、顺序差和 pass@1 图。另用数据盘上的前两阶段检查点计算 Fisher 摘要和更新的交叉评分。 [可视化与复现](../../docs/studies/spectral-fisher-all-depths/visual-analysis.md)

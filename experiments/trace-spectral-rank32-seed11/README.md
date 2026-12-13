# TRACE 硬谱分段秩 32

在 Ouro-1.4B 上沿用硬分段与联合 Fisher，按奇异值顺序分配 32 个分量，每轮 8 个。两条 TRACE 官方八任务顺序使用种子 11。训练设置从早期秩 8 配对深度实验继承。 [分段定义和对照](../../docs/studies/spectral-rank32/method.md)

## 评测

两条新轨迹使用 vLLM 0.18.0，验证并复用同源码的冻结 Ouro 参考。每个阶段后评测全部八项任务。深度 2 使用 1,817 条固定配对样本，深度 4 使用 7,794 条完整测试并记录相同的配对子集。原秩 8 硬分段和静态 InfLoRA 取自已归档的 TRACE 两顺序 vLLM 实验。 [硬分段及 InfLoRA 参照](../../docs/studies/spectral-looplora/README.md)

正式运行前，在真实 Ouro 上用短配方核对 32 个谱系数的训练、2,048 token 长输入、Fisher 标定和检查点恢复。深度 2 和 4 分别核对 vLLM 与 Transformers 的 math SDPA 参考的目标 token 对数概率、重复加载和对后两轮谱段的响应。八阶段的推理缓冲区为每投影每轮 64 个方向。调度器在预检通过后启动正式训练和评测，最多租用 4 张闲置 GPU。 [核验记录](review.md)

## 复现

在仓库根目录用已有 Python 3.11 环境运行。 [数据与模型准备](../../docs/guides/reproduce-spectral-looplora.md#环境与输入) · [后端设置](../../docs/guides/ouro-vllm.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-spectral-rank32-seed11
output=/data0/ziyi/looplora/trace-spectral-rank32-seed11-repro
python "$bundle/runner.py" prepare --output "$output"
python "$bundle/runner.py" run --output "$output" --gpu-limit 4
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$output"
~~~

用 `runner.py status --output "$output"` 检查预检、训练和评测。使用相同源码和输出目录可从已提交的检查点和评测分片续跑。

## 结果与归档

正式运行保存在 `/data0/ziyi/looplora/trace-spectral-rank32-seed11-20261209-math-preflight`，运行源码提交为 `6da0f48`。仓库中保存了两份训练配方、冻结参考、预检、32 份正式评测分片及日志。数据盘上的 16 个正式检查点和 3 个通过预检的检查点可按 SHA-256 核验。 [结果总览](../../docs/studies/spectral-rank32/README.md) · [归档索引](artifacts.json) · [顺序 1 矩阵](report/order1-matrices.md) · [顺序 2 矩阵](report/order2-matrices.md)

从已归档的 JSON 在 CPU 上重建汇总和矩阵。

~~~bash
bundle=experiments/trace-spectral-rank32-seed11
archive_report=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$bundle/reference" --output "$archive_report" &&
cmp "$bundle/report/summary.json" "$archive_report/summary.json" &&
cmp "$bundle/report/summary.md" "$archive_report/summary.md" &&
cmp "$bundle/report/order1-matrices.md" "$archive_report/order1-matrices.md" &&
cmp "$bundle/report/order2-matrices.md" "$archive_report/order2-matrices.md"
~~~

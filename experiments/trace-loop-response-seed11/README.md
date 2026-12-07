# TRACE 八任务的跨轮响应实验

两条官方顺序、种子 11。每条顺序运行逐轮系数自由或绑定、历史风险联合或逐轮计算的四个组合。完整八任务训练后，评测器为每个深度保存 8 × 8 个阶段任务得分。 [方法](../../docs/studies/loop-response/method.md) · [实验协议](../../docs/studies/loop-response/README.md) · [实验结果](../../docs/studies/loop-response/results.md) · [独立复核](review.md)

## 运行

在独立工作树中使用仓库的 Ouro 和 TRACE 环境。调度器校验数据、模型和配方，等待空闲 GPU。第一项作业用 MeetingBank 的最长批和 ScienceQA 目标 token 最多的批测试 BF16 训练及历史摘要，再用 vLLM 分别在深度 2 和 4 回放检查点。通过后才运行两份冻结参考、训练、逐阶段测试和开发集 KL/NLL 诊断。 [环境](../../docs/guides/reproduce-spectral-looplora.md#环境与输入) · [vLLM 依赖](../../docs/guides/ouro-vllm.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
runner=experiments/trace-loop-response-seed11/runner.py
output=/data0/ziyi/looplora/trace-loop-response-seed11-repro
python "$runner" prepare --output "$output"
python "$runner" run --output "$output" --gpu-limit 4
~~~

用 `python "$runner" status --output "$output"` 查看预检、训练阶段和评测进度。可用 `--gpus 0 1 2 3` 限制候选卡。运行目录保留各阶段检查点、训练配置、完整评测分片和日志，续跑时自动复用已完成的工作。

## 结果与归档

本次正式运行归档包含八份配置、64 个训练阶段、128 份评测分片、八组开发集诊断和运行日志。检查点保留在数据盘。索引记录了原始路径、SHA-256 和归档覆盖范围，日志按统一换行保存。历史静态 InfLoRA 提供相同样本上的 vLLM 参考结果。 [归档索引](artifacts.json) · [配置与分片](reference/) · [完整汇总](report/summary.md) · [运行日志](logs/)

在仓库根目录用 CPU 从归档重建汇总及 16 张阶段矩阵。

~~~bash
bundle=experiments/trace-loop-response-seed11
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$bundle/reference" \
  --output "$(mktemp -d)"
~~~

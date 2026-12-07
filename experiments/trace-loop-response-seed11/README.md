# TRACE 八任务的跨轮响应实验

两条官方顺序、种子 11。每条顺序运行逐轮系数自由或绑定、历史风险联合或逐轮计算的四个组合。完整八任务训练后，评测器为每个深度保存 8 × 8 个阶段任务得分。 [方法](../../docs/studies/loop-response/method.md) · [实验协议](../../docs/studies/loop-response/README.md) · [独立复核](review.md)

## 运行

在独立工作树中使用仓库的 Ouro 和 TRACE 环境。调度器校验数据、模型和配方，等待空闲 GPU。第一项作业用 MeetingBank 的最长批和 ScienceQA 目标 token 最多的批测试 BF16 训练及历史摘要，再用 vLLM 分别在深度 2 和 4 回放检查点。通过后才运行两份冻结参考、训练、逐阶段测试和开发集 KL/NLL 诊断。 [环境](../../docs/guides/reproduce-spectral-looplora.md#环境与输入) · [vLLM 依赖](../../docs/guides/ouro-vllm.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
runner=experiments/trace-loop-response-seed11/runner.py
output=/data0/ziyi/looplora/trace-loop-response-seed11-20261207
python "$runner" prepare --output "$output"
python "$runner" run --output "$output" --gpu-limit 4
~~~

用 `python "$runner" status --output "$output"` 查看预检、训练阶段和评测进度。可用 `--gpus 0 1 2 3` 限制候选卡。运行目录保留各阶段检查点、训练配置、完整评测分片和日志，续跑时自动复用已完成的工作。

## 结果

调度完成后运行汇总程序，核对每组数据身份、覆盖范围及训练预算，生成深度 2/4 的阶段矩阵和因子对照。汇总还记录摘要的两种 KL 估计、实际开发集 KL 及更新量。历史静态 InfLoRA 的对应 vLLM 结果提供外部参考。

~~~bash
CUDA_VISIBLE_DEVICES='' python experiments/trace-loop-response-seed11/report.py --root "$output"
~~~

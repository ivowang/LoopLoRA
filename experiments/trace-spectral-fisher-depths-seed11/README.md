# TRACE 三读出联合 Fisher

使用 Ouro-1.4B、TRACE 两条官方八任务顺序和种子 11，训练总秩 8 的硬分段 LoopLoRA。实验组的联合 Fisher 使用深度 2、3、4 的读出，对照沿用原秩 8 检查点的深度 2、4 标定。训练 CE 配方对齐四轮主读出和两轮辅助读出。 [方法与对照](../../docs/studies/spectral-fisher-depths/method.md)

两组在 vLLM 0.18.0 下共用新的冻结底座参考。每种推理深度在每个阶段评测全部八项任务，使用相同的 7,794 条完整测试样本。每份分片同时保留原固定的 1,817 条样本的分数。原秩 8 的每个阶段检查点经过摘要核对，然后做三种深度的重放。 [原主实验](../trace-spectral-vllm-seed11/README.md)

## 复现

在仓库根目录用已有 Python 3.11 环境运行。调度器先标定冻结参考，验证真实 Ouro 的三阶段训练和三种推理深度，再用最多四张空闲卡执行完整比较。 [环境与数据](../../docs/guides/reproduce-spectral-looplora.md#环境与输入) · [vLLM 后端](../../docs/guides/ouro-vllm.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-spectral-fisher-depths-seed11
output=/data0/ziyi/looplora/trace-spectral-fisher-depths-seed11-repro
python "$bundle/runner.py" prepare --output "$output"
python "$bundle/runner.py" run --output "$output" --gpu-limit 4
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$output"
~~~

用 `runner.py status --output "$output"` 查看进度。同一源码和输出目录可续跑已提交的阶段和分片。

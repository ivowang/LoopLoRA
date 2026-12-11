# TRACE 四轮训练、八深度推理

Ouro-1.4B，两个官方八任务顺序，种子 11。硬谱分段加 Fisher(2,3,4) 与原始静态 InfLoRA 各自重新训练，名义总秩 8，训练深度 4。每阶段在推理深度 1 至 8 上用 vLLM 评测同一组完整 TRACE 样本。 [方法与公平性口径](../../docs/studies/eight-inference-depths/method.md)

## 复现

从仓库根目录使用 Python 3.11 和已归档的 vLLM 0.18.0 环境。调度器先核验原配方、数据、检查点和实际八深度推理路径，之后使用不超过四张空闲 GPU。 [数据与 Ouro 快照](../../docs/guides/reproduce-spectral-looplora.md#环境与输入) · [vLLM 后端](../../docs/guides/ouro-vllm.md)

~~~bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
bundle=experiments/trace-eight-inference-depths-seed11
output=/data0/ziyi/looplora/trace-eight-inference-depths-seed11-repro
python "$bundle/runner.py" prepare --output "$output"
python "$bundle/runner.py" run --output "$output" --gpu-limit 4 --gpus 0 1 2 3
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$output"
~~~

用 `runner.py status --output "$output"` 查看进度。使用相同源码和输出目录可以继续已有训练阶段和评测分片。预检同时保存 BF16 跨后端误差，以及超出 0.5 nats 时的 IEEE FP32 复核结果。预检源码的 SHA-256 记录在准备回执中，更新预检后使用新输出目录执行 `prepare`。 [预检口径](../../docs/studies/eight-inference-depths/method.md#推理预检)

从已准备的输出目录启动 SwanLab 追踪，可在 `loora` 下按顺序和方法查看四条轨迹。 [SwanLab 入口与记录口径](../../docs/guides/swanlab.md)

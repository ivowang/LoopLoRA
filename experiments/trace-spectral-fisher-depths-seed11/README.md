# TRACE 三读出联合 Fisher

使用 Ouro-1.4B、TRACE 两条官方八任务顺序和种子 11，训练总秩 8 的硬分段 LoopLoRA。实验组的联合 Fisher 使用深度 2、3、4 的读出，对照沿用原秩 8 检查点的深度 2、4 标定。训练 CE 配方对齐四轮主读出和两轮辅助读出。 [方法与对照](../../docs/studies/spectral-fisher-depths/method.md)

两组在 vLLM 0.18.0 下共用新的冻结底座参考。每种推理深度在每个阶段评测全部八项任务，使用相同的 7,794 条完整测试样本。每份分片同时保留原固定的 1,817 条样本的分数。原秩 8 的每个阶段检查点经过摘要核对，然后做三种深度的重放。 [TRACE 两顺序参考实验](../trace-spectral-vllm-seed11/README.md)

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
python "$bundle/depth1.py" run --root "$output" --gpu-limit 4
CUDA_VISIBLE_DEVICES='' python "$bundle/four_depth_report.py" --root "$output"
~~~

用 `runner.py status --output "$output"` 查看进度。同一源码和输出目录可续跑已提交的阶段和分片。

一轮评测会校验两条新轨迹的完整训练记录和全部检查点，然后用同样本重放两组。可在两份新训练的 `training.json` 写完后单独启动。训练和评测调度器使用相同的物理 GPU 租约。一轮预检以及分片记录在输出目录的 `depth1/`。四深度汇总同时给出官方八任务成绩和五项准确率任务的单次生成 pass@1。 [指标定义](../../docs/studies/spectral-fisher-depths/method.md#一轮推理与-pass1)

## 结果与归档

正式运行保存在 `/data0/ziyi/looplora/trace-spectral-fisher-depths-seed11-20261210`。训练和深度 2 至 4 的评测用 `1b924ff`，一轮补测用 `405e93d`。归档记录了共同底座、四个深度的预检和 128 份评测分片。数据盘上的 32 个正式检查点和 3 个预检检查点已通过 SHA-256 核验。 [四深度结果与矩阵](../../docs/studies/spectral-fisher-depths/README.md) · [归档索引](artifacts.json) · [核验记录](review.md)

从已归档的 JSON 在 CPU 上重建两个汇总和全部矩阵。

~~~bash
bundle=experiments/trace-spectral-fisher-depths-seed11
archive_report=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python "$bundle/report.py" --root "$bundle/reference" --output "$archive_report" &&
CUDA_VISIBLE_DEVICES='' python "$bundle/four_depth_report.py" --root "$bundle/reference" --output "$archive_report" &&
cmp "$bundle/report/four-depth-summary.json" "$archive_report/four-depth-summary.json"
~~~

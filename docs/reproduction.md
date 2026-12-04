# 复现 TRACE 顺序 1、种子 11

本文覆盖谱分段 LoopLoRA 和 SD-LoRA 的八任务正式对比。锁定配置、原始结果、开发选择与评测日志已随仓库归档。训练与检查点重放各自使用独立的输出目录。 [实验归档](../experiments/trace-order1-seed11/README.md)

## 环境与输入

在仓库根目录执行以下命令。原实验使用 Python 3.11.15、PyTorch `2.10.0+cu128`、CUDA 12.8 和 NVIDIA A800-SXM4-40GB。先安装 CUDA 12.8 版 PyTorch，再安装项目依赖。 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v2100)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.10.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

原评测使用 `transformers==4.57.6`、`huggingface-hub==0.36.2`、`tokenizers==0.22.2`、`safetensors==0.7.0`、`rouge==1.0.1` 和 `sacrebleu==2.6.0`。评测日志还记录了这些包的安装文件清单摘要。 [依赖版本](../requirements.txt) · [原始评测日志示例](../experiments/trace-order1-seed11/reference/looplora/evaluation-8-depth-4.json)

生成 TRACE 发布版的种子 11 数据。准备器会从源缓存读取或下载并校验发布包。已有离线包时，在同一命令加上 `--archive /path/to/TRACE-Benchmark.zip`。发布包 SHA-256 为 `11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8`。 [原始数据清单](../experiments/trace-order1-seed11/trace-manifest.json)

```bash
python -m looplora.data prepare --suite trace --seed 11 --output-dir data/trace-seed11
TRACE_MANIFEST="$PWD/data/trace-seed11/manifest.json"
```

下载固定版本的 `ByteDance/Ouro-1.4B`，包括权重、自定义模型代码和 tokenizer。若已备有下列九个文件组成的本地快照，可设置 `LOOPLORA_OURO_SNAPSHOT` 指向该目录。在其他机器迁移 Hugging Face 缓存时，保留 `snapshots` 到 `blobs` 的链接及其目标。 [固定模型版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1) · [Hugging Face 下载说明](https://huggingface.co/docs/huggingface_hub/en/guides/download)

```bash
export OURO_CACHE="$PWD/weights/hf/hub"
python - <<'PY'
import os
from huggingface_hub import snapshot_download

print(snapshot_download(
    "ByteDance/Ouro-1.4B",
    revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    cache_dir=os.environ["OURO_CACHE"],
    allow_patterns=["model.safetensors", "config.json", "configuration_ouro.py",
                    "modeling_ouro.py", "merges.txt", "special_tokens_map.json",
                    "tokenizer.json", "tokenizer_config.json", "vocab.json"],
))
PY
```

在原实验主机上可复用 `sea` 环境及已准备的文件。其他机器使用各自的数据、缓存与检查点路径。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sea
export PYTHONPATH=/root/.cache/looplora/vendor
TRACE_MANIFEST=/root/.cache/looplora/data/trace-seed11/manifest.json
OURO_CACHE=/root/.cache/looplora/hf/hub
TRACE_CHECKPOINT_ROOT=/data0/ziyi/looplora/spectral-20261203/formal
```

## 归档核验

`verify` 在 CPU 上核对归档配置、模型版本、数据清单、冻结参考、结果与 32 份阶段评测日志。传入数据清单、模型缓存或 `--checkpoint-root` 可继续核验对应的外部文件。模型核验覆盖权重和快照实现，检查点核验覆盖两种方法的 16 个文件。 [摘要索引](../experiments/trace-order1-seed11/artifacts.json)

```bash
python -m looplora.reproduce verify
python -m looplora.reproduce verify --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE"
```

## 从原检查点重放评测

将 `TRACE_CHECKPOINT_ROOT` 指向数据盘上的检查点根目录。其下使用索引的两个 `archive_dir` 目录名，各存放 `stage-1.pt` 至 `stage-8.pt`。`prepare` 校验检查点摘要，并在重放配置中引用数据盘路径。`evaluate` 分发深度 2 与 4 的评测，随后汇总结果并逐项比较。评测中断后可在相同评测器和配置下重用已有日志。切换评测器版本时选用新的输出目录。

```bash
TRACE_CHECKPOINT_ROOT="${TRACE_CHECKPOINT_ROOT:-/path/to/formal}"
TRACE_REPLAY_OUT="$PWD/runs/trace-order1-seed11/replay-fresh"

python -m looplora.reproduce prepare --mode replay --output "$TRACE_REPLAY_OUT" \
  --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE" --checkpoint-root "$TRACE_CHECKPOINT_ROOT"
python -m looplora.reproduce evaluate --output "$TRACE_REPLAY_OUT" --gpus 0 1 2 3
```

## 从头训练两种方法

为从头训练选用空的输出目录。`prepare` 将归档配方重定位到当前的数据、模型缓存和运行目录。两个训练任务可在 GPU 0 和 1 上并行运行。任务结束后评测使用 `--gpus` 指定的 GPU，设备编号以空格分隔。

```bash
TRACE_TRAIN_OUT="$PWD/runs/trace-order1-seed11/retrain"

(
  set -e
  set -o pipefail
  export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
  python -m looplora.reproduce prepare --mode train --output "$TRACE_TRAIN_OUT" \
    --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE"
  CUDA_VISIBLE_DEVICES=0 python -u -m looplora.run --config "$TRACE_TRAIN_OUT/looplora/config.json" \
    2>&1 | tee -a "$TRACE_TRAIN_OUT/looplora/train.log" &
  looplora_pid=$!
  CUDA_VISIBLE_DEVICES=1 python -u -m looplora.run --config "$TRACE_TRAIN_OUT/sd-lora/config.json" \
    2>&1 | tee -a "$TRACE_TRAIN_OUT/sd-lora/train.log" &
  sd_lora_pid=$!
  wait "$looplora_pid"
  wait "$sd_lora_pid"
  python -m looplora.reproduce evaluate --output "$TRACE_TRAIN_OUT" --gpus 0 1 2 3
)
```

## 比较结果

`evaluate` 写出每种方法的 `results.json`。可用 `python -m looplora.reproduce verify --results-root "$TRACE_TRAIN_OUT"` 独立比较结果，检查重放结果时使用 `"$TRACE_REPLAY_OUT"`。比较器逐项精确核对得分、样本数、样本 ID 摘要、面板得分和指标汇总，并核对每阶段的更新数、目标 token 数、padding token 数和训练状态字节数。耗时作为运行记录保留。不同硬件或数值后端可能使从头训练得到不同得分，比较器会报告差异所在。

两条流程的阶段 0 均复用归档的冻结 Ouro 参考。它来自先前的深度 2 面板和深度 4 完整测试。原冻结评测使用了未提交的评测器版本，来源记录缺少源码摘要。两种训练方法的原始日志记录了相同的评测器指纹。 [冻结参考及来源](../experiments/trace-order1-seed11/frozen-reference.json)

整理后已用固定 tokenizer 在 CPU 上重新构造两种方法的训练批次。八个阶段的更新次数、目标 token 数和填充 token 数逐项匹配原训练记录。 [训练预算核验日志](../experiments/trace-order1-seed11/logs/validation/reproduction-training-budget.log)

已在四张 A800 上从 16 个原始阶段检查点完成整套重放。每种方法重新生成 65 个得分单元，得分、样本数、有序样本 ID 和面板得分均与原结果一致。冻结阶段 0 的每种方法 16 个单元来自共同归档。核验记录包含重放源码提交和实际评测器指纹。 [重放核验记录](../experiments/trace-order1-seed11/logs/validation/reproduction-checkpoint-replay.json) · [执行日志](../experiments/trace-order1-seed11/logs/validation/reproduction-checkpoint-replay.log)

加入模型权重摘要校验后，两种方法的最终检查点在深度 2 的八项分数再次匹配。现行训练代码也从冻结底座重训了两种方法的 C-STANCE 阶段，每种方法完成五遍、315 次更新。训练损失、批次计数、两种适配器状态及 LoopLoRA 的校准张量均与原档案一致。从头训练的 GPU 核验覆盖首个任务。 [评测器复核](../experiments/trace-order1-seed11/logs/validation/reproduction-checkpoint-replay.json) · [首阶段重训核验](../experiments/trace-order1-seed11/logs/validation/reproduction-stage1-retrain.log)

以下命令从原始结果重新生成配对汇总表。也可把最后两个路径指向新运行的两份结果。

```bash
TRACE_BUNDLE=experiments/trace-order1-seed11
python -m looplora.report --scope main --expected-seed 11 \
  --compare looplora_spectral:sd_lora --manifest "$TRACE_BUNDLE/trace-manifest.json" \
  "$TRACE_BUNDLE/reference/looplora" "$TRACE_BUNDLE/reference/sd-lora"
```

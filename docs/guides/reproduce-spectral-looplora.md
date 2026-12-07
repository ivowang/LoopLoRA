# 复现谱分段 LoopLoRA 的 TRACE 五方法实验

本文覆盖谱分段 LoopLoRA、顺序 LoRA、O-LoRA、InfLoRA 和 SD-LoRA 在 TRACE 作者两条八任务顺序上的正式对比，训练种子为 11。训练与检查点重放各自使用独立的输出目录。`--methods` 可以指定本次复现的方法子集。 [文档索引](../README.md) · [主实验](../studies/spectral-looplora/README.md) · [顺序 1 归档](../../experiments/trace-order1-seed11/README.md) · [顺序 2 归档](../../experiments/trace-order2-seed11/README.md) · [基线实现与选参](../studies/spectral-looplora/baselines.md)

## 环境与输入

在仓库根目录执行以下命令。原实验使用 Python 3.11.15、PyTorch `2.10.0+cu128`、CUDA 12.8 和 NVIDIA A800-SXM4-40GB。先安装 CUDA 12.8 版 PyTorch，再安装项目依赖。 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v2100)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.10.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

原评测使用 `transformers==4.57.6`、`huggingface-hub==0.36.2`、`tokenizers==0.22.2`、`safetensors==0.7.0`、`rouge==1.0.1` 和 `sacrebleu==2.6.0`。评测日志还记录了这些包的安装文件清单摘要。 [依赖版本](../../requirements.txt) · [原始评测日志示例](../../experiments/trace-order1-seed11/reference/looplora/evaluation-8-depth-4.json)

生成 TRACE 发布版的种子 11 数据。准备器会从源缓存读取或下载并校验发布包。已有离线包时，在同一命令加上 `--archive /path/to/TRACE-Benchmark.zip`。发布包 SHA-256 为 `11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8`。 [原始数据清单](../../experiments/trace-order1-seed11/trace-manifest.json)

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

所选归档决定任务顺序。两条顺序使用同一份数据清单，检查点根目录与运行输出按顺序指定。

```bash
TRACE_BUNDLE="$PWD/experiments/trace-order1-seed11"
TRACE_RUN_ROOT="$PWD/runs/trace-order1-seed11"
```

复现顺序 2 时选用以下归档与输出根目录。示例的检查点根目录是原实验主机上的路径。 [顺序 2 归档](../../experiments/trace-order2-seed11/README.md)

```bash
TRACE_BUNDLE="$PWD/experiments/trace-order2-seed11"
TRACE_RUN_ROOT="$PWD/runs/trace-order2-seed11"
TRACE_CHECKPOINT_ROOT=/data0/ziyi/looplora/trace-order2-seed11-20261205/formal
```

## 归档核验

`verify` 在 CPU 上核对归档配置、模型版本、数据清单、冻结参考、结果与所选顺序的 80 份阶段评测日志。传入数据清单、模型缓存或 `--checkpoint-root` 可继续核验对应的外部文件。模型核验覆盖权重和快照实现，检查点核验覆盖五种方法的 40 个文件。 [顺序 1 索引](../../experiments/trace-order1-seed11/artifacts.json) · [顺序 2 索引](../../experiments/trace-order2-seed11/artifacts.json)

```bash
python -m looplora.reproduce verify --bundle "$TRACE_BUNDLE"
TRACE_CHECKPOINT_ROOT="${TRACE_CHECKPOINT_ROOT:-/path/to/formal}"
python -m looplora.reproduce verify --bundle "$TRACE_BUNDLE" \
  --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE" --checkpoint-root "$TRACE_CHECKPOINT_ROOT"
```

## 从原检查点重放评测

将 `TRACE_CHECKPOINT_ROOT` 指向数据盘上的检查点根目录。其下使用索引提供的 `archive_dir` 目录名，各存放 `stage-1.pt` 至 `stage-8.pt`。`prepare` 校验检查点摘要，并在重放配置中引用数据盘路径。`evaluate` 分发深度 2 与 4 的评测，随后汇总结果并逐项比较。评测中断后可在相同评测器和配置下重用已有日志。切换评测器版本时选用新的输出目录。

```bash
TRACE_REPLAY_OUT="$TRACE_RUN_ROOT/replay-fresh"

python -m looplora.reproduce prepare --bundle "$TRACE_BUNDLE" --mode replay --output "$TRACE_REPLAY_OUT" \
  --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE" --checkpoint-root "$TRACE_CHECKPOINT_ROOT"
python -m looplora.reproduce evaluate --bundle "$TRACE_BUNDLE" --output "$TRACE_REPLAY_OUT" --gpus 0 1 2 3
```

## 从头训练主表方法

为从头训练选用空的输出目录。`prepare` 将归档配方重定位到当前的数据、模型缓存和运行目录。`sweep` 在前四张卡上分发训练，空闲的卡继续处理队列中的其他方法。训练完成后分发评测。

```bash
TRACE_TRAIN_OUT="$TRACE_RUN_ROOT/retrain"

(
  set -e
  set -o pipefail
  export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
  python -m looplora.reproduce prepare --bundle "$TRACE_BUNDLE" --mode train --output "$TRACE_TRAIN_OUT" \
    --manifest "$TRACE_MANIFEST" --cache-dir "$OURO_CACHE"
  mkdir -p "$TRACE_TRAIN_OUT/queue"
  slot=0
  for method in o-lora inflora sd-lora looplora lora; do
    ln -sfn "$TRACE_TRAIN_OUT/$method/config.json" "$TRACE_TRAIN_OUT/queue/$slot-$method.json"
    slot=$((slot + 1))
  done
  python -m looplora.sweep --config-dir "$TRACE_TRAIN_OUT/queue" --gpus 0,1,2,3
  python -m looplora.reproduce evaluate --bundle "$TRACE_BUNDLE" --output "$TRACE_TRAIN_OUT" --gpus 0 1 2 3
)
```

单独训练顺序 LoRA 时，准备配置加 `--methods lora`，并将 `"$TRACE_TRAIN_OUT/lora/config.json"` 传给 `looplora.baseline_runner --config`。训练 O-LoRA 和 InfLoRA 时，准备配置加 `--methods o-lora inflora` 并传入对应的两份配置。该入口在训练期间并行评测已保存的阶段。 [基线正式运行入口](../studies/spectral-looplora/baselines.md#运行)

## 比较结果

`evaluate` 先写出各方法的 `results.json`，再对照归档。可用 `python -m looplora.reproduce verify --bundle "$TRACE_BUNDLE" --results-root "$TRACE_TRAIN_OUT"` 独立比较结果，检查重放结果时传入 `"$TRACE_REPLAY_OUT"`。如果只跑了部分方法，给 `prepare`、`evaluate` 和带 `--results-root` 的 `verify` 传入同一个 `--methods` 列表。比较器逐项精确核对得分、样本数、样本 ID 摘要、面板得分和指标汇总，并核对每阶段的更新数、目标 token 数、padding token 数和训练状态字节数。耗时作为运行记录保留。不同硬件或数值后端可能使从头训练得到不同得分，比较器会报告差异所在。

两条顺序中五种方法的阶段 0 均复用归档的冻结 Ouro 参考。它来自先前的深度 2 面板和深度 4 完整测试。原冻结评测使用了未提交的评测器版本，来源记录缺少源码摘要。正式日志记录各自的评测器指纹，历次正式评测的模型快照和依赖摘要相同。 [冻结参考及来源](../../experiments/trace-order1-seed11/frozen-reference.json) · [O-LoRA 与 InfLoRA 审计](../../experiments/trace-order1-seed11/report/additional-baselines-audit.json) · [顺序 LoRA 审计](../../experiments/trace-order1-seed11/report/lora-audit.json)

整理后已用固定 tokenizer 在 CPU 上重新构造原 LoopLoRA 与 SD-LoRA 的训练批次。八个阶段的更新次数、目标 token 数和填充 token 数逐项匹配原训练记录。新增 O-LoRA 与 InfLoRA 正式训练日志的计数也逐阶段匹配原两臂。 [训练预算核验日志](../../experiments/trace-order1-seed11/logs/validation/reproduction-training-budget.log) · [新增基线审计](../../experiments/trace-order1-seed11/report/additional-baselines-audit.json)

整理原两臂归档时，已在四张 A800 上从 16 个原始阶段检查点完成整套重放。LoopLoRA 与 SD-LoRA 各重新生成 65 个得分单元，得分、样本数、有序样本 ID 和面板得分均与原结果一致。后续使用新增基线的评测器分别重放两臂首阶段深度 4 和末阶段深度 2 的共 20 个单元，得分和样本仍然匹配。核验记录包含重放源码提交和实际评测器指纹。 [原两臂完整重放](../../experiments/trace-order1-seed11/logs/validation/reproduction-checkpoint-replay.json) · [新增基线评测器核验](../../experiments/trace-order1-seed11/logs/validation/baselines-old-checkpoint-replay.json)

LoopLoRA 与 SD-LoRA 的从头训练核验覆盖 C-STANCE 的五遍、315 次更新。训练损失、批次计数、适配器状态及 LoopLoRA 的校准张量均与原记录一致。O-LoRA 与 InfLoRA 在新增代码上分别完成八阶段训练、检查点恢复和正式生成评测，各产生 65 个已训练阶段的得分单元。InfLoRA 的开发与正式首阶段在不同物理卡上使用了相同的固定输入方向，从第 140 次更新的日志开始出现差异。正式报告使用独立训练得到的正式检查点。 [原两臂首阶段重训](../../experiments/trace-order1-seed11/logs/validation/reproduction-stage1-retrain.log) · [新增基线检查点验收](../../experiments/trace-order1-seed11/logs/validation/additional-baselines-checkpoints.json) · [InfLoRA 首阶段核验](../../experiments/trace-order1-seed11/logs/validation/inflora-prefix-arithmetic-audit.json)

合入复现入口修复前，用含修复的代码重放了 O-LoRA 与 InfLoRA 首阶段的深度 4 正式检查点。四个得分单元的分数、样本数、有序样本 ID 和面板得分均与对应原始日志一致。 [新增基线首阶段重放](../../experiments/trace-order1-seed11/logs/validation/additional-baselines-checkpoint-replay.json)

顺序 1 的顺序 LoRA 从冻结底座独立完成八阶段正式训练和 65 个评测单元。C-STANCE 和 FOMC 的检查点因子与选定开发配置逐位一致。真实 Ouro 的短验证还覆盖检查点恢复后继续训练，以及深度 2 与 4 的缓存生成。 [前两阶段核验](../../experiments/trace-order1-seed11/logs/validation/lora-prefix-audit.json) · [长输入核验](../../experiments/trace-order1-seed11/logs/validation/lora-ouro-long.log)

以下命令从所选顺序的五份原始结果重新生成主表及配对差值。用新运行的目录替换归档目录，即可汇总重跑结果。输入两份归档的全部结果路径可生成按顺序和深度分组的配对报告。 [顺序 1 主表](../../experiments/trace-order1-seed11/report/main-table.md) · [顺序 2 主表](../../experiments/trace-order2-seed11/report/main-table.md) · [两顺序配对报告](../../experiments/trace-order2-seed11/report/paired-orders.md)

```bash
python -m looplora.report --scope main --expected-seed 11 \
  --compare looplora_spectral:lora --compare looplora_spectral:o_lora --compare looplora_spectral:inflora \
  --compare looplora_spectral:sd_lora --manifest "$TRACE_BUNDLE/trace-manifest.json" \
  "$TRACE_BUNDLE/reference/o-lora" "$TRACE_BUNDLE/reference/inflora" \
  "$TRACE_BUNDLE/reference/sd-lora" "$TRACE_BUNDLE/reference/looplora" "$TRACE_BUNDLE/reference/lora"
```

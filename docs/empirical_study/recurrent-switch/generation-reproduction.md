# 自由生成的执行与核验

> **执行记录**　下文保留首次跨机验收的原设置。16k 字符串同构的终点在本机有 2 / 256 题与原机不同，首次验收已停止。后续数字使用[本机三路核对](local-protocol.md)，同一对照中的所有掩码都在 A800 上生成。

[生成协议](generation-protocol.md) · [历史原件](../../../experiments/motivation_handoff/README.md) · [条件概率诊断](../../../experiments/recurrent_switch/README.md) · [执行代码](../../../experiments/recurrent_switch/free_run.py)

## 命令

在仓库根目录使用 Bash。交接原件保持只读。输入核验重建四项任务原始主评和独立重放的各批输入及完整生成，逐题核对 token、解码、终止原因及评分。测试的临时数值文件也放在私有输出目录内。

```bash
set -euo pipefail
umask 077
export WORK="${WORK:-$HOME/looplm-scaling}"
export OS_ROOT="${OS_ROOT:-/data0/ziyi/looplora/order-scale-ouro}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py="$WORK/venv-ouro/bin/python"
job=experiments.recurrent_switch.free_run
CUDA_VISIBLE_DEVICES='' "$py" -B -m unittest discover -s experiments/recurrent_switch -t . -p 'test_free*.py'
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" --check-inputs
```

选择已分配的空卡，以下示例使用卡 0。可先执行两个端点，随后恢复剩余组合。单独指定 `--task`、`--budget`、`--mask` 均支持多个值，省略取全部。默认每个组合先跑 `0000` 和 `1111`，再按二进制从小到大执行剩余 14 个掩码。每个掩码都独立生成该项全部 256 题。

自选掩码列表中的端点自动排在最前。单独执行或复核内部掩码前，同一组合的两个端点都必须已有完整证据并通过当前代码和原始输入的复核。例如，单独运行 `--mask 0011` 前需已完成 `--mask 0000 1111`。任一端点缺失或仅保存了未提交的原始输出时，先运行两个端点的生成命令。程序为每个组合缓存已复核端点，再次使用前重新校验来源和原始 token、数组及回执三个文件的 SHA-256。

```bash
check=(--budget 16000 --task isomorphic_strings --mask 0000 1111)
CUDA_VISIBLE_DEVICES=0 "$py" -B -m "$job" "${check[@]}"
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" --verify "${check[@]}"
CUDA_VISIBLE_DEVICES=0 "$py" -B -m "$job"
CUDA_VISIBLE_DEVICES='' "$py" -B -m "$job" --verify
```

## 结果文件

每个 `$OS_ROOT/switch-generation/<budget>/<task>/` 下的 `mask-XXXX.json.gz` 保存原始批次 token、批次布局、运行统计和摘要，`mask-XXXX.npz` 保存原题序的判分数组，`mask-XXXX.json` 保存回执。前缀相同的锁文件防止同一掩码并发写入。生成结束后先原子写入 token，再解码、判分和发布回执。若在提交回执前中断，重启会核验已有 token 并完成判分。通过核验的掩码可直接跳过。

端点有差异时，保留文件、标为 `mismatch` 并报错。回执的 `report.differences.primary` 与 `report.differences.replay` 分别记录差异位置、变化字段及原始和实际结果。此时不覆盖证据，不允许当作通过的完整组合读入。所有逐题材料仅存本机。`--verify` 为只读模式，核对历史登记和实际输出，独立从原始 token 重建每一项数值，比较数组和回执。解码时的实际轮序、缓存对象和位置由运行时钩子检查。离线复核可验证封存的调用数和缓存长度。

## 联合读取

独立读数不需要加载 PyTorch。两种读出的数组按同一开发集原顺序排列。先核对完整 ID 摘要和检查点，再按相同行列配对。掩码列号为其二进制整数值，左侧为最早一轮。

```python
import os
from pathlib import Path
import numpy as np
from experiments.ouro_crg_full_sft.common import read
from experiments.recurrent_switch.results import read_cell as teacher
from experiments.recurrent_switch.free_results import read_cell as generated

root = Path(os.environ["OS_ROOT"])
cell = "16000/binary_matrix"
left = root / "switch" / cell
right = root / "switch-generation" / cell
a = read(left / "chunk-0.json")["spec"]
b = read(right / "mask-0000.json")["spec"]
assert all(a[k] == b[k] for k in ("ids_sha256", "checkpoints", "base", "tokenizer_and_model"))
scores, answers = teacher(left), generated(right)
np.testing.assert_array_equal(scores["index"], answers["index"])
logp = scores["answer_logp"]
hit = answers["correct"].astype(float)
```

| 数组 | 形状 | 口径 |
| --- | --- | --- |
| `index` | 256 | 原始题序从 0 开始 |
| `correct`、`format_valid` | 256 × 16 | 历史判题器的正确性和格式有效性 |
| `stop`、`generated_tokens` | 256 × 16 | 是否命中 EOS、实际生成长度。未命中即达到长度上限 |
| `n_elements` | 256 | 目标矩阵的元素总数 |
| `aligned` | 256 × 16 | 矩阵可按目标维度解析。原判题器把维度也列为格式要求，因此与矩阵的格式有效性相同 |
| `element_correct`、`element_fraction` | 256 × 16 | 逐题命中的元素数及比例。无法对齐时分别为 −1、NaN |
| `gold` | 256 | 分类正确选项。实际答案 `True` 记为 1（分析记号 A），`False` 记为 0（分析记号 B） |
| `choice` | 256 × 16 | 分类实际选项，编码同上，格式无效记 −1 |

矩阵和分类的专用字段仅在对应任务出现。布尔数组先转数值再相减。元素率按题取均值，并给出可对齐题数。按正确选项分组时保留该组全部无效输出。

# 内网拉取与环境

[换机接手](README.md) · [检查点与续接](runs.md) · [详细复现命令](../reproduce.md)

沿用[接手首页](README.md)设置的 `WORK`、`REPO`、`DATA`、`SRC` 和 `PULL`。以下命令都在**接收端**运行。当前版本的核验使用 `$WORK/reference`，拉取工具来自 `$REPO` 的 `motivation` 分支。若新机已有相同底座和切分，可直接指向已有文件，通过下面的内容校验后复用。

## 内网文件

[pull.sh](../../../experiments/inflora_scaling/handoff/pull.sh) 通过 SSH 只读源机。两端用 Linux、Bash、GNU tar 和 coreutils。接收端另需 GNU find、cmp、sed，无需 rsync。首次只取 `audit`。每组单独暂存，核对文件清单、类型和 SHA-256 后才放到目标路径，拒绝覆盖已有目录。中断时从失败的组开始重取，随后拉取还未处理的组，跳过已显示 `Verified` 的组。源机交接目录为所有者私有，连接别名需有相应读取权限。

| 组名 | 文件量约值 | 接收端位置及用途 |
| --- | ---: | --- |
| `audit` | 下载 27 MiB，解包 120 MiB | `$DATA/audit`。两套切分和底座的非权重快照，共 91 个文件 |
| `ouro` | 2.67 GiB | `$DATA/ouro`。完整 Ouro 快照，先取 audit |
| `inkling` | 18.19 GiB | `$DATA/inkling`。完整 Inkling 快照，先取 audit |
| `cache` | 10.63 GiB | `$DATA/cache/replication-20261217/inkling-cache`。已有无损缓存，也可从完整权重重建 |
| `series` | 16.73 GiB | `$DATA/series/inflora-20261222`。训练、阶段模型、恢复件、逐题评测及预检。含暂停前保留的原件 |
| `mixed` | 1.80 GiB | `$DATA/mixed`。四条全任务混合对照的原始目录和核验依赖 |

所有组解包后合计约 51 GiB，另留新实验和工作目录的空间。读已发布表格只需 Git。源机交接目录为 `/root/cl-in-looplm/motivation-handoff-b861352`，其中 `audit.tar.gz` 和 `scale-run/` 已从临时目录独立保存。`index/` 是大文件清单，大文件仍从[原目录](runs.md#源机位置)按清单流式读取。清单固定于本次交接，不会主动吸收后续变更。

```bash
# 首页已经拉过 audit 时，只需复核
(cd "$DATA/audit" && sha256sum --strict --quiet -c audit.sha256)
export REP_DATA="$DATA/audit/inputs"
export E1_INPUT_ROOT="$REP_DATA"
export LOOPLORA_OURO_SNAPSHOT="$DATA/audit/models/ouro"
export INKLING_SNAPSHOT="$DATA/audit/models/inkling"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export STUDY=experiments.inflora_scaling
cd "$WORK/reference"
```

## 两套 Python

**完整交接使用 Python 3.11.18。** 离线 `verify_suite` 不核对补丁号，但从迁入的原件重建全任务 mixed 对照时，Ouro × TRACE 和两组 Inkling 会[逐字段核对 Python 版本](../../../experiments/peft_replication/dependencies.py)。本分支根目录的 `requirements.txt` 沿用主实验的另一套 PyTorch。把两套解释器与主实验环境分开。原机实际使用的包以 [Ouro](../../../experiments/peft_replication/preflight/ouro-trace-native/dependencies.json)、[Inkling CRG](../../../experiments/peft_replication/preflight/inkling-crg/dependencies.json) 和 [Inkling TRACE](../../../experiments/peft_replication/preflight/inkling-trace/dependencies.json) 的 `versions`、`transformers_sources` 和 `snapshot` 字段为准。

| 依赖 | Ouro | Inkling |
| --- | --- | --- |
| PyTorch / Triton | 2.14.0+cu130 / 3.8.0 | 同左 |
| Transformers | 4.57.6 | 5.25.1 |
| huggingface-hub / tokenizers / safetensors | 0.36.2 / 0.22.2 / 0.7.0 | 2.6.0 / 0.23.3 / 0.8.0 |
| Accelerate | 不需要 | 1.13.0 |
| rouge / sacrebleu | 1.0.1 / 2.6.0 | 同左 |

已有匹配环境时只设置 `OURO_PY` 和 `INK_PY` 的绝对路径即可。新建环境用分支中的 [共用包](../../../experiments/inflora_scaling/handoff/requirements-common.txt)、[Ouro 清单](../../../experiments/inflora_scaling/handoff/requirements-ouro.txt) 和 [Inkling 清单](../../../experiments/inflora_scaling/handoff/requirements-inkling.txt)。两份模型清单已包含共用包的引用。按原机实际安装版本展开依赖后分别为 51、66 个包，适用于 Linux x86_64。发行包元数据中 `torch` 为 `2.14.0`，运行时必须读到 `2.14.0+cu130`。使用接收端已有包源，以下方实际检查为准。

清单从交接时原机的环境提取，原始预检只锁定其中与实验身份有关的版本和源码。使用 `--no-deps` 避免解析出另一组依赖。原机 Inkling 的 Transformers 声明依赖 `kernels`，运行这组实验时未安装该包，因而 `pip check` 会提示这一项。原生前向使用固定的 eager 注意力和 grouped_mm。重建 CRG 和绘图另需下文列出的工具。

```bash
unset PYTHONPATH
cd "$WORK/reference"
"$PY311" -c 'import platform; assert platform.python_version() == "3.11.18", platform.python_version()'
export OURO_PY="$WORK/venv-ouro/bin/python" INK_PY="$WORK/venv-inkling/bin/python"
for model in ouro inkling; do
    venv="$WORK/venv-$model"
    test ! -e "$venv"
    "$PY311" -m venv "$venv"
    "$venv/bin/python" -m pip install --no-deps \
        -r "$REPO/experiments/inflora_scaling/handoff/requirements-$model.txt"
done
```

Inkling 的 GPU 前向还要通过 Triton 编译[专家算子](../../../experiments/trace-native-ce-seed11/packed_experts.py)。接收端需有匹配的 Python 开发头文件及 C/C++ 编译器。按本机工具链设置 `CC` 和 `CXX`，源机临时目录里的编译器路径不通用。离线核验无需编译算子。

## 复核四组原始记录

用此处的 `audit` 即可。无需设备、完整权重、Inkling 缓存、`INF_ROOT` 或 `REP_ROOT`。每组会检查对应依赖与源文件、解包既有日志、重算原始生成和独立重放的成绩，并在临时目录比较已发布表格。不要在同一个 Python 进程中来回切换两个模型的依赖。

```bash
cd "$WORK/reference"
export CUDA_VISIBLE_DEVICES=''
for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
    py="$OURO_PY"
    if [[ "$tag" == inkling-* ]]; then py="$INK_PY"; fi
    "$py" -B - "$tag" <<'PY'
import sys, torch
from experiments.inflora_scaling.engine import identity
if str(torch.__version__) != "2.14.0+cu130":
    raise RuntimeError(torch.__version__)
identity(sys.argv[1])
PY
    "$py" -B -m "$STUDY.verify_suite" "$tag"
done
```

| tag | pairs | plain | comparison_answers_per_pass | inflora_immediate_tasks |
| --- | ---: | ---: | ---: | ---: |
| ouro-crg | 54 | 54 | 276,480 | 90 |
| ouro-trace | 9 | 0 | 30,294 | 72 |
| inkling-crg | 9 | 0 | 46,080 | 90 |
| inkling-trace | 9 | 0 | 30,294 | 72 |

`comparison_answers_per_pass` 只计混合组和 InfLoRA，每遍各算一次。Ouro × CRG 另有 `plain_answers_per_pass=147456`。这次交接的五个首任务对照均得到 `same_factors=True`、`same_projection=True`、`changed_tasks=[]`。输出中的 `new_runs` 统计已归档的训练轨迹，命令不会发起训练。

若只要复算排程和生成报告，以下命令在副本中运行。前五条会重写训练清单，`workload` 需要一个已设置的 `INF_ROOT`。旧清单中的 68 条和 32 条轨迹包含收缩范围前的计划。核对后仍按 [active-stages.csv](../../studies/inflora-scaling/active-stages.csv) 读现行范围。

```bash
(
    cd "$WORK/reference"
    export INF_ROOT="$WORK/schedule-check"
    for module in protocol prefix workload extra.schedule scope; do
        "$OURO_PY" -B -m "$STUDY.$module"
    done
    "$OURO_PY" -B -m "$STUDY.trace_formats" --final
    "$OURO_PY" -B -m "$STUDY.report" --final
    "$OURO_PY" -B -m "$STUDY.study_tables" --check
)
```

绘图额外使用 Matplotlib 3.11.2。在仓库根目录用装好该包的 Python 对四个 tag 分别执行 `python -B -m experiments.inflora_scaling.figure "$tag"`。输出详见[生成曲线与分数表](../reproduce.md#生成曲线与分数表)。

## 底座与缓存

要做前向、训练或核验完整模型时才切换到带权重的快照。两台机器若已有相同底座，可跳过相应的传输命令，把变量指向原机已有的**快照目录**。按以下锁定版本核对。使用仅含指定快照文件的目录，避免额外的模型源码或 JSON 混入校验。

- [ByteDance/Ouro-1.4B 固定版本](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)，权重 `model.safetensors`。源机权重位于临时盘。如文件失效，使用接收端已有副本或按该版本取得同一权重。
- [thinkingmachines/Inkling-2-Mini-Base 固定版本](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a)，权重 `model-00001-of-00001.safetensors`，保留发布版分词器、生成配置和 `tiktoken/`。

```bash
bash "$PULL" "$SRC" "$DATA" ouro inkling cache
export LOOPLORA_OURO_SNAPSHOT="$DATA/ouro"
export INKLING_SNAPSHOT="$DATA/inkling"
export REP_CACHE="$DATA/cache/replication-20261217/inkling-cache"
cd "$WORK/reference"
"$OURO_PY" -B -c 'from experiments.ouro_crg_full_sft.common import verify_model; verify_model()'
"$INK_PY" -B - <<'PY'
import os
from pathlib import Path
from looplora.inkling import verified_weight_digest
from experiments.inflora_scaling.engine import identity
print(verified_weight_digest(Path(os.environ["INKLING_SNAPSHOT"])))
identity("inkling-trace")
PY
```

若不拉取 cache，可从全量权重在 CPU 上一次生成。只向新目录运行，已有缓存不可覆盖。加载器校验 693 个张量的名称、形状、精度和内容，缓存 653 个张量，40 个专家投影沿用无损存储。正式运行使用这个单卡加载入口。

```bash
export REP_CACHE="$WORK/inkling-cache"
CUDA_VISIBLE_DEVICES='' "$INK_PY" -B -m experiments.trace-native-ce-seed11.inkling_storage \
    --snapshot "$INKLING_SNAPSHOT" --cache "$REP_CACHE"
```

## 源机不可用时恢复切分

若主实验机器已有同源 JSONL，按下方层级放好或在新数据目录建立软链接。必须保留任务目录名、原始字节和行顺序。也可以在空目录执行以下命令。重建 CRG 需要 reasoning-gym 0.1.24，TRACE 使用[固定 ZIP](https://drive.google.com/file/d/1S0SmU0WEw5okW_XvP2Ns0URflNzZq6sV/view)，SHA-256 为 `11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8`。

```bash
cd "$WORK/reference"
export REP_DATA="$WORK/rebuilt-inputs" E1_INPUT_ROOT="$WORK/rebuilt-inputs"
mkdir -p "$REP_DATA/extension"
"$OURO_PY" -m pip install --no-deps reasoning-gym==0.1.24
"$OURO_PY" -B -m experiments.ouro_crg_full_sft.inputs "$REP_DATA" --data-only
"$OURO_PY" -B -m looplora.data prepare --suite trace --seed 11 \
    --output-dir "$REP_DATA/extension/trace" --archive /path/to/TRACE-Benchmark.zip
```

数据准备种子为 11，训练种子为 101。按 [CRG 清单](../../../experiments/crg-algorithmic-seed11/data-manifest.json) 和 [TRACE 清单](../../../experiments/trace-order1-seed11/trace-manifest.json) 校验。两个根分别为 `$REP_DATA/crg/<任务>/` 和 `$REP_DATA/extension/trace/<任务>/`。开发集按 NFKC 和空白归一的提示剔除与 test 重合的题，再按原顺序每项最多取 256 道。test 只用于排重。最终为 CRG 16,000 条训练、2,560 条开发，TRACE 7,047 条训练、1,683 条开发。用[有序 ID 摘要](../../studies/peft-scaling-replication/splits.csv)和四组离线复核确认。

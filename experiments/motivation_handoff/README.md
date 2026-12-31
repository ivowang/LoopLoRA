# 复现 motivation 的原生训练与评测

[本机验收与历史数据](../../docs/studies/motivation-handoff/README.md) · [交接清单](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/README.md) · [依赖和输入](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/environment.md) · [恢复原件](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/runs.md)

本目录放接收端命令。固定实验版本为 `b861352f560c14cd3a9341646d3663e24578ef7e`，交接代码为 `ff1e1cb73392d37a64e77f4d457a8f3601417de7`。以下命令从 `empirical_study` 分支的仓库根目录运行，使用 Linux Bash，完整训练环境用 Python 3.11.18。不要以其他实验的根依赖替换这两套环境。

## 只查历史数字

使用有固定 Git 对象的完整仓库，不需要 GPU、原始回答或底座。阶段以 `tag,budget,k` 定位，任务行另加 `position`。按已见任务重算等权均分，并核对每项即时与最终分对应的任务和权重。去掉 `--check` 可重新导出本分支的四张历史 CSV 和六张原图。

```bash
git fetch origin motivation
python3 -B -m experiments.motivation_handoff.archive --check
```

## 接收端目录

已配置的接收端直接使用下面的 `WORK`。全部文件在本机，原机可离线。核验前不要更改私有目录中的已有原件、缓存、底座链接或固定版本。

```bash
set -euo pipefail
umask 077
export WORK="$HOME/looplm-scaling"
job=experiments/motivation_handoff/run.sh
py="$WORK/venv-ouro/bin/python"
```

| 相对 `WORK` 的目录 | 用途 |
| --- | --- |
| `LoopLoRA` | 单独检出交接代码，读取 Git 固定对象和迁移工具 |
| `reference` | 从原始提交 `git archive` 解出的完整副本，保留七个相对链接 |
| `source/{audit,series,mixed,cache}` | 原始切分、训练状态、推理因子、逐题结果、混合对照、Inkling 无损缓存，按交接清单核对 SHA-256 |
| `source/{ouro,inkling}` | 完整底座，非权重文件来自 audit。权重复用本机同 SHA-256 的文件 |
| `venv-ouro`、`venv-inkling` | PyTorch 2.14.0+cu130、Triton 3.8.0，Transformers 分别为 4.57.6、5.25.1 |
| `reproduction`、`reproduction-runs` | 独立重训用的新副本和训练、评测状态 |
| `repeat-runs` | 本机重复一次 1k InfLoRA 训练，单列权重和逐步数值的一致性 |
| `recheck`、`logs` | 原权重重新生成的输出、各项接收端日志 |

新机器按交接清单建立 `WORK`、`reference`、两套环境并拉取原件。全量下载约 51 GiB，另需运行与依赖空间。复用本机底座时，Ouro 的 `model.safetensors` 应为 `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`，Inkling 的 `model-00001-of-00001.safetensors` 应为 `7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0`。本机采用交接的 Inkling 缓存。绘图可单独安装至 `$WORK/plot311`，使用 Matplotlib 3.11.2、NumPy 2.3.5、fontTools 4.63.0。脚本也支持在 `$WORK/plot-fonts` 优先加载该版 fontTools。其他版本生成的 PDF 字体子集可能不同。

## 核对全量历史资料

```bash
(cd "$WORK/source/audit" && sha256sum -c --strict --quiet audit.sha256)
for group in series mixed cache; do
    (cd "$WORK/source/$group" && sha256sum -c --strict --quiet transfer.sha256)
done
for tag in ouro-crg ouro-trace inkling-crg inkling-trace; do
    bash "$job" verify "$tag"
done
bash experiments/motivation_handoff/rebuild.sh
```

`verify` 调用原生离线主评及重放复算、交接的训练原件核验、四组 Mixed LoRA 对照重建。最后一步会在 `reference` 写回同名对照，再与 Git 比较。`rebuild.sh` 在临时导出中独立重建排程、表页与三种格式的图，检查全树路径、链接和文件内容。旧 ZIP 中含历史阶段的部分保留原件。

## 本机 GPU 验收

首次部署时先执行一次 `"$py" -B -m experiments.motivation_handoff.prepare "$WORK/reproduction"`。脚本拒绝覆盖已有目录。它排除旧训练输出、预检和派生表页，只修改副本的 PCI 编号允许列表、对应测试及两处源码摘要。原生训练、合并、生成、计分代码不变。运行命令以文件锁串行占用单卡，并校验空卡、PCI 顺序和设备身份。

以 Ouro × CRG、空闲 GPU 0 为例。其他组合将 tag 换为 `ouro-trace`、`inkling-crg`、`inkling-trace`，卡号仅允许 0–3。每个组合先做一次预检。

```bash
bash "$job" preflight ouro-crg 0
bash "$job" inflora ouro-crg 0
bash "$job" plain ouro-crg 0
bash "$job" mixed ouro-crg 0
bash "$job" audit-mixed ouro-crg
bash "$job" repeat ouro-crg 0
```

四组预检齐备后，可用 `"$py" -B -m experiments.motivation_handoff.plans --check` 在接收端新副本重建训练批次。它依次启动对应模型的环境，逐个核对新排程与迁入日志的样本批次摘要、累计步数和实际暴露量。全任务混合比到 256k，前缀混合按两套连续轨迹分别核对。该命令隐藏所有 GPU。

`inflora` 在 1k 独立训练，生成全任务主评和独立重放，恢复中间权重并逐任务核对即时分。`plain` 在历史覆盖的 Ouro × CRG 上做同预算串行原始 LoRA。训练输出和双遍归档保存在新副本及 `reproduction-runs`，从头复跑须启用新的空目录。

`mixed` 从连续训练的起点运行到第一档。Ouro × CRG 使用原 `ouro_peft_scaling` 训练入口，完整计划由初始 128k 延长为 512k，保留当前完整排程，完成第 60 步的首次持久化后退出。逐批与原机的 1k 前缀核对。Ouro × TRACE 调用 `ouro_native` 与 `native_decode`，Inkling 调用 `inkling` 和原生串行评测入口的 `--evaluate mixed` 模式。三组均分别重做该入口要求的 mixed 和 cl 预检，预检参数不进入主训练。Inkling 的 prefill 和 softcap 诊断沿用原件，TRACE 的词表暂存通过本次生成日志重新核对。CRG 的第一档是 60 步，TRACE 是 64 步。`audit-mixed` 只读核验本机训练链、优化器、因子及主评与重放回答。

`repeat` 使用已通过的本机预检，从底座重新训练 InfLoRA 到 1k，仅进行训练与状态核验。核对每次更新的数据摘要、监督 token 数、微批数、任务切换、标定量、损失、梯度范数和最终推理因子的张量摘要。设备、耗时及恢复件封装分别记录。模型文件摘要与因子张量摘要分别比较。

```bash
bash "$job" inputs ouro-crg cpu mixed 256000
bash "$job" checkpoint ouro-crg 0 mixed 256000
"$py" -B -m experiments.motivation_handoff.verified ouro-crg mixed 256000
```

后面三条命令依次核对原权重和原逐题回答、从该权重在本机原生生成一遍、离线重算本地结果。方法可选 `mixed`、`inflora`、`plain`，预算可选 `1000` 或 `256000`。检查按原题序进行，分别记录生成 token 序列、文本、停止原因发生改变的**题数**。断点续接需沿用同一设备和来源。串行组另比对历史与当前合并后的 Q/V 摘要。混合组只记录实际可核的因子及本机投影。Inkling × TRACE 将本机设备和投影绑定到分块，沿用原日志读法核验每遍 41 个分块。

`verified` 启动独立的 `run.sh audit` 进程从原机及本机逐题文件重算分数和差异计数。只有输入与输出摘要通过核对才生成 `readback.json`。汇总时校验该回执及评分代码版本，末任务的即时记录与终点记录须在所有终点字段上完全相同。

原始因子文件的哈希与合并后投影的哈希分别记录。`projections` 在 CPU 上从两个底座的 safetensors 直接读取 Q/V，逐个核验原机保存的因子文件，再以 FP32 按原顺序累加、加回底座、转换到底座精度，按物理层和 Q、V 顺序计算摘要。它不加载 GPU 推理代码。结果只用于复核接收端的合并过程，不改变主评的权重。CPU 结果也可能因计算库或硬件而改变。

### 固定启动代码与离线回读

长任务启动后修改在读脚本可能导致 Shell 读到新版本的尾部。执行前可将启动文件和运行时依赖导出至单独目录。下面固定了接收端首批重训之后使用的版本。

```bash
runner=be5e189a45aadec01a939797e6708637e2c23f4b
git cat-file -e "$runner^{commit}" 2>/dev/null || git fetch origin "$runner"
dir="$WORK/launch/$runner"
mkdir -p "$dir"
git archive "$runner" experiments/motivation_handoff | tar -xf - -C "$dir"
job="$dir/experiments/motivation_handoff/run.sh"
```

在 `empirical_study` 分支用独立进程从磁盘验证每条训练。将 `inflora` 替换为 `plain`、`mixed`、`repeat` 分别回读对应记录。`numerics` 用 CPU 检查首任务 Q/V 输入因子和最初标定的摘要，先做 QR，再对两组基的主夹角余弦平方取均值。该值对基向量换符号或在同一子空间内旋转不变。预检单独复算可加 `--pilots-only`。

完整复核 18 个原权重终点、9 条 1k 重训和 4 条训练复跑后，在 `empirical_study` 分支运行以下命令。`report` 读取私有材料，去掉 `--check` 可导出分数和摘要。训练日志在独立的 SwanLab 环境中镜像至私有项目 `loora`，不向云端上传题目、生成文本、模型或私有路径。

```bash
python3 -m pytest -q tests/test_motivation_handoff.py
bash experiments/motivation_handoff/verify-training.sh ouro-crg inflora
CUDA_VISIBLE_DEVICES='' "$py" -B -m experiments.motivation_handoff.numerics --check
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 "$py" -B -m experiments.motivation_handoff.projections --check
"$py" -B -m experiments.motivation_handoff.report --check
sw="$HOME/.cache/looplora/swanlab-venv/bin/python"
"$sw" -B -m experiments.motivation_handoff.tracking ouro-crg inflora
"$sw" -B -m experiments.motivation_handoff.tracking ouro-crg inflora --verify
```

其他训练日志用对应的 tag 和方法名。将方法名换为 `scores` 可按任务序号同步该组合所有终点与即时分。最后执行 `"$sw" -B -m experiments.motivation_handoff.tracking --receipts` 只导出通过服务端完整读回的记录摘要。

<details>
<summary>复核 Inkling × TRACE 1k 的 ScienceQA 首字符计分</summary>

完成该组合的原权重重评和从头训练后，在 CPU 上按原实验的 `trace_formats.inspect` 对同一批回答重算。原始指标保留空白。另算的去开头空白命中数只用于核对源实验已报告的格式现象。

```bash
set -euo pipefail
export WORK="${WORK:-$HOME/looplm-scaling}"
cd "$WORK/reference"
unset PYTHONPATH
export REP_DATA="$WORK/source/audit/inputs" CUDA_VISIBLE_DEVICES=''
"$WORK/venv-inkling/bin/python" -B - <<'PY'
from experiments.inflora_scaling.trace_formats import inspect
from experiments.inflora_scaling.protocol import inputs, settings
from experiments.ouro_crg_full_sft.common import digest, sha
from pathlib import Path
import os, gzip, json
tag, task = 'inkling-trace', 'ScienceQA'
i = settings(tag)[2].index(task)
dev = inputs(tag, 'dev')[i]
work = Path(os.environ['WORK'])
for arm in ('inflora','mixed'):
    for key, folder in (
        ('original',work/'source/series/inflora-20261222' if arm=='inflora' else work/'source/mixed/replication-20261217'),
        ('fixed',work/f'recheck/{tag}/{arm}/1000/native'),
        ('trained',work/'reproduction-runs' if arm=='inflora' else work/f'reproduction-runs/mixed/{tag}/1000/original')):
        base = folder / (f'inflora/{tag}/1000/eval/000064' if arm=='inflora' and key!='fixed' else f'eval/{tag}/{arm}/1000')
        assert len(dev)==256 and (base/'replay'/f'{task}.json').is_file()
        for kind in (('replay',) if key=='fixed' else ('primary','replay')):
            f = base/kind
            meta = json.loads((f/f'{task}.json').read_text())
            assert sha(f/f'{task}.jsonl.gz')==meta['sha256']
            with gzip.open(f/f'{task}.jsonl.gz','rt') as g:
                rows = [json.loads(line) for line in g]
            assert [r['id'] for r in rows]==[r['id'] for r in dev] and digest(rows)==meta['rows_sha256']
            if kind=='primary':
                first=rows
            elif key!='fixed':
                assert rows==first
        result=inspect(task, [r['prediction'] for r in rows],dev)
        assert result['raw_correct']==len(rows)*meta['score']
        print(arm,key,result)
PY
```

</details>

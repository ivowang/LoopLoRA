# 复现 motivation 的原生训练与评测

[本机验收与历史数据](../../docs/studies/motivation-handoff/README.md) · [交接清单](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/README.md) · [依赖和输入](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/environment.md) · [恢复原件](https://github.com/ivowang/LoopLoRA/blob/ff1e1cb73392d37a64e77f4d457a8f3601417de7/docs/motivation/handoff/runs.md)

本目录放接收端命令。固定实验版本为 `b861352f560c14cd3a9341646d3663e24578ef7e`，交接代码为 `ff1e1cb73392d37a64e77f4d457a8f3601417de7`。以下命令从 `main` 仓库根目录运行，使用 Linux Bash，完整训练环境用 Python 3.11.18。不要以其他实验的根依赖替换这两套环境。

## 只查历史数字

使用有固定 Git 对象的完整仓库，不需要 GPU、原始回答或底座。每行以 `tag,budget,k` 定位，按已见任务重算等权均分，并核对完整终点。去掉 `--check` 可重新导出本分支的三张历史 CSV。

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
| `reproduction`、`reproduction-runs` | 串行重训用的新副本和训练、评测状态 |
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
```

`inflora` 在 1k 独立训练，生成全任务主评和独立重放，恢复中间权重并逐任务核对即时分。`plain` 在历史覆盖的 Ouro × CRG 上做同预算串行原始 LoRA。训练输出和双遍归档保存在新副本及 `reproduction-runs`，从头复跑须启用新的空目录。

```bash
bash "$job" inputs ouro-crg cpu mixed 256000
bash "$job" checkpoint ouro-crg 0 mixed 256000
bash "$job" audit ouro-crg cpu mixed 256000
```

后面三条命令依次核对原权重和原逐题回答、从该权重在本机原生生成一遍、离线重算本地结果。方法可选 `mixed`、`inflora`、`plain`，预算可选 `1000` 或 `256000`。检查按原题序进行，分别记录生成 token 序列、文本、停止原因发生改变的**题数**。断点续接需沿用同一设备和来源。串行组另比对历史与当前合并后的 Q/V 摘要。混合组只记录实际可核的因子及本机投影，不把历史缺项当作一致。

```bash
python3 -m pytest -q tests/test_motivation_handoff.py
```

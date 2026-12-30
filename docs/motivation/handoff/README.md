# Scaling Continual Learning on LoopLMs · 换机接手

[实验报告总入口](../README.md) · [内网拉取与环境](environment.md) · [检查点与续接](runs.md) · [原实验方案](../protocol.md)

这份交接记录截至 2026-12-30。**工作分支是 `motivation`，已有结果以 [`b861352`](https://github.com/ivowang/LoopLoRA/tree/b861352f560c14cd3a9341646d3663e24578ef7e) 为基准。** 在做过主实验的机器上单独检出此分支，保留原 `main` 工作目录、环境和数据盘。独立研究沿用这里的 seed 101 开发集实验。`main` 的 seed 11 测试集结果及本分支中继承的论文草稿另有用途。

| 到新机器后要做什么 | 需要从源机拿什么 | 如何确认已接上 |
| --- | --- | --- |
| 查成绩、核对配对关系、重建报告 | 只需 Git | [先做仓库自检](#第一步-单独检出并核对报告) |
| 从原始回答重判、核对训练日志 | `audit`，约 27 MiB，无需显卡或权重 | [两套环境与四组离线复核](environment.md#复核四组原始记录) |
| 检查历史因子、优化器和完整检查点 | `audit`、`series`，全任务混合对照另取 `mixed` | [训练状态和实物检查](runs.md#核对迁入的原件) |
| 做原生前向或复跑 | `audit` 或同源切分，以及带权重的完整底座。Inkling 还要无损缓存。复用已有状态时取相应组 | [核对底座](environment.md#底座与缓存) · [区分恢复和独立复跑](runs.md#恢复同一条轨迹) |

## 第一步 单独检出并核对报告

以下命令在新机器的 Linux Bash 中执行。`WORK` 选新的私有目录。若通过已有仓库的其他 Git URL 访问，沿用该 URL。不要把 `main` 的代码、根目录依赖或数据路径直接覆盖到这里。只查表可用 Python 3.11，若要核验全部原件，直接将 `PY311` 指向 Python 3.11.18 的可执行文件。

```bash
set -euo pipefail
umask 077
export WORK="$HOME/looplm-scaling"
export REPO="$WORK/LoopLoRA" DATA="$WORK/source"
export REF=b861352f560c14cd3a9341646d3663e24578ef7e
export PY311="${PY311:-python3.11}"
"$PY311" -V
mkdir -p "$WORK"
git clone --branch motivation --single-branch git@github.com:ivowang/LoopLoRA.git "$REPO"
cd "$REPO"
git merge-base --is-ancestor "$REF" HEAD
git status --short --branch
export CUDA_VISIBLE_DEVICES=''
unset PYTHONPATH
mkdir "$WORK/reference"
git archive "$REF" | tar -xf - -C "$WORK/reference"
(
    cd "$WORK/reference"
    test -L experiments/peft_replication/report
    test -f experiments/ouro_peft_scaling/report/records.zip
    "$PY311" -B -S -m experiments.inflora_scaling.report --final
    "$PY311" -B -S -m experiments.inflora_scaling.study_tables --check
)
cat "$WORK/reference/docs/motivation/tables/progress.csv"
```

预期打印 `81 of 81 InfLoRA, 54 of 54 plain LoRA`，第二条 Python 命令成功时不输出。这里从已有证据重建表格和页面，保留已归档的 TRACE 格式核查结果。逐题重判在下一步。解出的 `reference` 是可丢弃的固定版本副本，日常编辑和提交在 `$REPO`。若已有独立的 `motivation` 检出，可跳过 clone。在新 shell 中重新设置上面的路径，已有的副本无须再次解包。

## 第二步 接入源机器

新机可经内网读取源机。使用有权读取源目录的 SSH 别名或 `用户@内网地址`。连接地址、凭据、数据和权重都留在内网。命令中的 `SRC` 只用于这台实验源机，与 GitHub 的 `origin` 无关。

```bash
cd "$REPO"
export SRC=your-source-ssh-alias
export PULL="$REPO/experiments/inflora_scaling/handoff/pull.sh"
ssh -T -- "$SRC" 'test -r /root/cl-in-looplm/motivation-handoff-b861352/audit.tar.gz'
bash "$PULL" "$SRC" "$DATA" audit
```

看到 `Verified .../audit` 后，按[环境页](environment.md)核对两套 Python 和四组归档。只有要使用训练实物时才需要[其他组](runs.md)。上述操作不会启动训练、操作主分支或要求源机重装软件。

## 现有工作的边界

本轮划入现行报告的训练和评测已完成。以下数字是对账用的覆盖数。**没有等待自动续跑的正式队列。** 已暂停的三个组合仍能找到[具体预算和前缀位置](runs.md#暂停前保留了什么)。Inkling × TRACE 混合组的旧 512k 计划只跑到 334,667 次暴露，见[四条 mixed 的保存位置](runs.md#全任务-mixed-的最后保存位置)。交接不指定后续研究要做哪些实验。

| 命令中的 tag | 原生深度 / 任务数 | 完整预算 | 增加任务数 | 去重配对位置 | 即时分数量，InfLoRA / 串行原始 LoRA |
| --- | --- | --- | --- | ---: | ---: |
| `ouro-crg` | 4 / 10 | 9 档 | 5 档 × 10 阶段 | 54 | 90 / 90 |
| `ouro-trace` | 4 / 8 | 9 档 | 已暂停 | 9 | 72 / — |
| `inkling-crg` | 3 / 10 | 9 档 | 已暂停 | 9 | 90 / — |
| `inkling-trace` | 3 / 8 | 9 档 | 已暂停 | 9 | 72 / — |

- [增加数据量](../exposure/README.md)固定完整任务集合。1k 到 256k 逐档加倍。混合原始 LoRA 沿一条轨迹取九个检查点，每种串行方法在每档从底座独立训练。1k 是 1,000 次监督样本暴露，重复计数，标定另列。
- [增加任务数](../task-count/README.md)仅取 Ouro × CRG 的 4k、16k、64k、128k、256k。每个点都匹配前 k 个任务及累计暴露量。k 小于 10 的混合对照只学相同前缀。k 等于 10 共用完整终点，所以配对位置共 36 + 50 − 5 = 81。串行原始 LoRA 的 54 个位置都在其中。
- 串行即时分取任务刚结束时的检查点，最终分取同一次训练全部任务结束时的检查点。共 324 + 90 = 414 对。任务数曲线只汇总当前阶段前 k 项。分别报告每项和等权均分。TRACE 保留原文计分，去空白只做诊断。
- 统一用原生训练与推理，Ouro 为四轮，Inkling 为三轮。混合为批内混合，原始 LoRA 为一组连续更新的 rank-8 Q/V，学习率 0.0003。静态 InfLoRA 为逐任务 rank-8，学习率 0.0005。精确的标定、微批、损失和生成规则见[实验方案](../protocol.md)。
- [protocol.py](../../../experiments/inflora_scaling/protocol.py) 在此分支固定了来自 [`5d7cff2`](https://github.com/ivowang/LoopLoRA/tree/5d7cff222163a39564138e41935c6a34f3872115) 的主实验配方和核心源码摘要。直接用此分支随附的实现，避免用另一台机器上 `main` 的最新文件替换。

## 此次交接已验证的范围

在源机独立检出固定版本，使用新的数据路径、隔离的两套依赖和禁用显卡的进程，演练了六组文件的本地迁移、四组逐题复核和实物核验。63 条现行训练加上 4 条复用的 mixed 已对账。从迁入的原件重建后，171 份现行证据、成绩表、两页总览及 31 张图的 PNG、SVG、PDF 均与原提交逐字节一致。[四个历史压缩包的成员差异](runs.md#暂停前保留了什么)另有说明。接收端的 SSH 连通性、包源和 GPU 执行尚未在目标机验证。

## 找文件

| 需要查什么 | 唯一优先入口 |
| --- | --- |
| 已纳入哪些阶段、哪些只评当前任务 | [active-stages.csv](../../studies/inflora-scaling/active-stages.csv) 和 [scope.py](../../../experiments/inflora_scaling/scope.py)。早期 `stages.csv` 的 evaluate 列和 `trials*.csv` 包含历史范围 |
| 配对键与指标 | [表格说明](../tables/README.md) · [进度](../tables/progress.csv) · [去重的 81 行](../tables/means.csv)。按 `tag, budget, k` 联接，逐任务再加 `task`。实际累计量看 `examples` |
| 模型、数据、训练、评测与证据 | [运行代码](../../../experiments/inflora_scaling/) · [原命令手册](../reproduce.md) · [清单](../../studies/inflora-scaling/README.md) · [结果解读](../notes/README.md) |
| 旧实验 | [归档入口](../archive/README.md)。旧串行 LoopLoRA、批间混合、全参深度实验与现行结果分开。四组全任务 mixed 仍依赖部分旧归档，保留七个相对符号链接 |

本分支的 [paper.md 第 4.9 节](../../../paper.md#49-混合训练与串行训练的数据量曲线)记录了此前的写作上下文。`study_tables` 默认会改这份草稿和对应笔记中的标记区，接手核验时用 `--check`。历史正文与新研究的写作分开维护。

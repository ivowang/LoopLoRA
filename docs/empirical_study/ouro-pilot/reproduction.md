# Ouro 三领域后训练的复现步骤

[协议与指标](../ouro-pilot.md) · [数据来源](../public-data.md) · [指令判分](../if-verification.md) · [代码隔离与测试](../code-judge.md) · [实现](../../../experiments/posttraining/)

基于 `empirical_study` 的仓库根目录。示例使用 Bash。所有生成文件都写到 Git 之外。不要把未验证的模型回答、程序或序列化测试直接交给本机解释器执行。隔离判题仅支持具备相应内核能力和权限的 Linux 环境。运行前检查并确认隔离测试通过。

## 环境

- 底座为 [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1)，模型张量文件 SHA-256 为 `58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af`。`BASE_MODEL` 指向带 tokenizer 和模型代码的本地目录。
- 生成和训练使用单卡 A800 40 GiB、Python 3.11、PyTorch 2.10.0 CUDA 12.8、Triton 3.6.0、vLLM 0.18.0、Transformers 4.57.6、Tokenizers 0.22.2、Safetensors 0.7.0、PyArrow 23.0.1、NumPy 2.2.6、pytest 9.0.2、SymPy 1.14.0 和 antlr4-python3-runtime 4.9.3。独立的数据下载环境用 Python 3.13、PyArrow 24.0.0、Requests 2.32.5。
- 按[指令核验说明](../if-verification.md)准备 `$PS_DATA/if_sources`。代码评分使用系统 `/usr/bin/python3` 和 libseccomp。单独的 SwanLab 环境使用私有项目 `loora`。默认路径在 [env.sh](../../../experiments/posttraining/env.sh)。可在 source 之前设置 `DATA_PYTHON`、`TRAIN_PYTHON`、`TRACK_PYTHON`、`PS_ROOT`、`PS_DATA`、`BASE_MODEL`。复跑用独立且空的 `PS_ROOT`。
- 系统环境提前下载模型和依赖。以下命令使用本机模型文件，公开数据由固定版本 URL 获取。不同算子或硬件可以改变 BF16 舍入、采样和长程训练结果。

```bash
source experiments/posttraining/env.sh
"$vp" -m pip install --target "$PS_ROOT/metrics" --no-deps math-verify==0.8.0 latex2sympy2-extended==1.10.2
"$py" -m experiments.posttraining.public --fetch --workers 6
"$py" -m experiments.posttraining.public --verify
"$py" -m experiments.posttraining.sources
CUDA_VISIBLE_DEVICES="" "$vp" -m pytest -q experiments/posttraining
CUDA_VISIBLE_DEVICES="" "$vp" -m experiments.posttraining.external
CUDA_VISIBLE_DEVICES="" "$vp" -m experiments.posttraining.data
CUDA_VISIBLE_DEVICES="" "$vp" -m experiments.posttraining.audit data
for depth in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.preflight --depth "$depth"
done
```

预检对六个合成提示各采样两次。比较冷启动、合成扰动和恢复权重时的概率，核对原版 HF 前向，检查梯度重算的一致性。第一次尝试仅用加法题和标准差 0.04 的扰动，四轮平均扰动信号 0.035，未达 0.10 的检查线。改用多种题型和标准差 0.12 的合成扰动。未改变检查线，未使用正式训练题。每个深度的原始统计保存在 [preflight.json](preflight.json)。

`corpus/manifest.json` 包含来源、筛选损失、问题次序、token 和四份数据校验值。`audit data` 再次比较题面、分割和训练示范，重新判分后写出 `corpus/audit.json`。训练检查该文件。若数据准备中断，`data --resume` 可以复用之前完整的领域文件。修改预处理后请指定新工作目录。训练和评测阶段不会重新抽题。

## 训练与独立核验

以下为按依赖关系顺序执行的等价命令。实际可在共同起点完成后，使用 0–3 号卡并行跑四个独立进程。每条轨迹仍然是单 GPU。启动前完成独立审查。

```bash
CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.train warm
CUDA_VISIBLE_DEVICES="" "$vp" -m experiments.posttraining.audit warm
for arm in seq-sft mixed-sft seq-rl mixed-rl; do
    CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.train "$arm"
    CUDA_VISIBLE_DEVICES="" "$vp" -m experiments.posttraining.audit "$arm"
done
```

每步在 `runs/<arm>/steps` 记录实际问题 ID 和关键指标。RL 的 `replies` 对每个生成 token 保存 ID 与采样对数概率。`latest.pt` 是原子写入的最近一次优化器与 LoRA 状态。用相同命令可从该状态继续。`step-*.pt` 只保存适配器，正式四组都还需要 `runs/warm/step-096.pt`。`audit` 验证实际问题与预定次序、步数、检查点、即时奖励、停止符和所有采样回答的复判。

## 评测

所有轮数的训练权重相同，读出轮数在构造推理引擎时固定。`dev` 用贪心解码，`sample` 用 8 次独立抽样，`external` 用贪心与字母选择。只对共同起点和正式训练末端做外部评测。可按面板、检查点或任务拆分命令。`--phase draw` 与 `--phase score` 可以分别运行，默认依序执行。`--only` 可指定部分任务。所有任务的权重、提示哈希和生成内容摘要都写入 `eval/<point>/d<depth>/<mode>/<suite>`。

```bash
points=(start)
ends=(start)
for arm in seq-sft mixed-sft seq-rl mixed-rl; do
    points+=("$arm-064" "$arm-128" "$arm-192")
    ends+=("$arm-192")
done
for depth in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.evaluate --points start --depth "$depth" --modes sample
    CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.evaluate --points "${points[@]}" --depth "$depth" --modes dev
done
CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.evaluate --points "${ends[@]}" --depth 4 --modes external
```

开发面板中的 ARC 与外部选择题使用 vLLM 的 `allowed_token_ids`，将单步贪心选择限制在原题有效选项。代码与数学文本最多生成 1,024 token。外部代码套件使用完整函数或标准输入输出协议，评测时同训练阶段一样通过隔离判题器。保留的 32 道检查题不参与学习或报告均分。

### 原生读出的重复生成

SFT 四轮开发集的两个终点只差 1 题。取得这一结果后增加了重复生成检查。使用相同的提示与适配器，在不同于首次生成的本机 A800 上重启 vLLM，改变检查点加载次序，再做四轮贪心单答和 ARC 单步选择。覆盖共同起点及四条训练轨迹的第 64、128、192 步。此检查单列，不改变主成绩。比较逐题 token 序列、停止方式、通过状态与错误类型，另报开销。检查从原始训练权重重新生成，不涉及重新训练。独立输出目录为 `$PS_ROOT/native-redecode/eval`，其中不复制权重。

```bash
CUDA_VISIBLE_DEVICES=0 "$vp" -m experiments.posttraining.replication --points seq-sft-192 seq-sft-128 seq-sft-064
CUDA_VISIBLE_DEVICES=3 "$vp" -m experiments.posttraining.replication --points mixed-sft-192 mixed-sft-128 mixed-sft-064 start
```

其余 GRPO 检查点采用同样的命令并指定对应检查点和另外一张可用卡。`"$py" -m experiments.posttraining.replication` 按当前完成的面板比较。添加 `--complete` 后检查 52 个面板共 7,605 条回答，并生成重复生成表。

## 训练日志

每步原始记录先在本机封存。核验后，用已登录 SwanLab 的独立环境同步白名单中的数值并从服务端逐步回读。运行时使用 SwanLab 0.10.7，实验组为 `ouro-continual-posttraining-101`。凭证、程序、题面、回答、逐题奖励和模型权重不上传。

```bash
for arm in warm seq-sft mixed-sft seq-rl mixed-rl; do
    "$track" -m experiments.posttraining.tracking "$arm"
    "$track" -m experiments.posttraining.tracking "$arm" --verify
done
```

## 汇总与配对

在私有原始记录所在的机器上，`records` 读取已完成的步骤。`report` 从采样记录和逐题评分重建匿名汇总。全部面板完成后，加 `--complete` 检查 275 个指定面板、五份训练核验和五份 SwanLab 回执。开发集 13 个模型状态 × 4 个深度 × 4 个任务共 208 个面板，起点随机采样有 12 个，外部 5 个模型状态 × 11 个任务共 55 个。配对均按题目顺序和相同 ID 进行。置信区间对同题分差的经验分布做 10,000 次有放回抽样，保留 2.5% 和 97.5% 分位数。对于 8 次随机生成，先在题内汇总，再按题抽样。

`regrade` 重新加载标签、提示、保存的生成 token 和当时的计分结果，验证权重、生成上限、分组、停止符和逐题对应关系，再用固定的核验器在 CPU 上复判。原始得分文件不变。重用已有复判回执时检查代码、数据摘要、面板标识、题数、分数和各字段的一致性。`--points` 和 `--only` 可以分开处理已完成的部分，`--force` 可以强制重算。这项复核针对计分的一致性，无法校正同一个判分器的系统性偏差。

`report --complete` 要求复判回执与各面板对应，所有主分数和辅助字段相同。它还用原始逐步日志重建本地标量流，比较每份 SwanLab 回执的运行 ID、签名、项目、完成状态、步数、指标数、标量数和数据摘要。重新向服务端核验请用上节的 `tracking --verify`。复判和汇总保留原始评分，发现差异会停止并提示检查。

若严格复判发现差异，应先保存该轮回执。串行 SFT 的 LiveCodeBench 首轮复判中有一条辅助记录不同。保留回执后额外对完整面板执行一次 `regrade --force --points seq-sft-192 --only livecodebench_v6`，额外记录字段差异。此次结果逐字段一致。汇总使用追加的回执，两次结果单列在[差异记录](tables/replay-observations.csv)。该步骤不重新生成回答，也不适用于挑选分数更高的结果。

```bash
"$py" -m experiments.posttraining.records
CUDA_VISIBLE_DEVICES="" "$vp" -m experiments.posttraining.regrade --complete
"$py" -m experiments.posttraining.replication --complete
"$py" -m experiments.posttraining.report --complete
"$py" -m experiments.posttraining.publish --complete
```

阶段矩阵和图可直接用本分支公开的 CSV 重建。复现环境为 NumPy 2.4.4、Matplotlib 3.10.9。各图的输入表见 [数据表索引](tables/README.md)。

```bash
"$py" -m experiments.posttraining.figures depth time_depth improvements
```

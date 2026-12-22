# 长程训练的即时表现与净遗忘

[问题、指标与比较区间](../../docs/studies/long-training-retention/README.md) · [冻结权重与各阶段摘要](report/weights.jsonl) · [原始实验分支的固定版本](https://github.com/ivowang/LoopLoRA/tree/bcfc63a029d1437ba89c3d098034365983acb817)

## 输入与成本

从原始串行训练终点恢复每个任务完成后的模型。没有监督更新、标定、超参搜索或更换任务顺序。主实验种子 11 的测试集分数不参与分析。此处的动机实验使用种子 101、开发集、原生贪心生成。原机为 RTX 5090，补评在 A800 40 GiB 上进行。

- [catalog.py](catalog.py) 读取训练日志。首批 56 条已完成串行轨迹含 512 个任务边界。先核对最终权重文件，再逐阶段对照每个投影保存的 LoRA 因子。Fisher 的每项有独立的已冻结分支。InfLoRA 遇到零秩投影时不会追加更新，因此按每个投影在该阶段实际保存的因子数截取。
- [native.py](native.py) 每次从冻结底座加载对应前缀。Fisher 横向拼接各项输出因子、纵向拼接输入因子，一次 FP32 矩阵乘法得到增量。InfLoRA 按任务顺序逐个 FP32 累加。两者都一次性加回原始权重再转回底座精度，逐张量对比独立构造的 Q/V 权重。推理只读冻结模型。每次撤销适配器后检查底座权重的版本计数。
- [measure.py](measure.py) 用原生评分器逐题复算，核对开发题顺序、检查点、终止信息和已发布分数。两种训练预算按同一开发题配对。原机的串行和混合终点来自归档，补评的即时与终点来自同一设备类型下的原生生成。原始文本保留所有空白。
- 每条训练轨迹补齐 $2T-1$ 个单元。末任务的即时和最终分数复用同一批输出。TRACE 每条轨迹补 1,483 条旧任务即时回答，CRG 补 2,304 条。另在本机复测每条轨迹的 1,683 或 2,560 条终点回答。首批合计 109,320 条旧任务即时回答和 122,312 条本机终点回答。逐题核验与独立合并检查不计作第二次生成。

## 准备原版依赖

主分支保留这项研究的分析代码。把以下固定提交导出到单独目录，无需切换分支，也无需写入训练目录。下面示例中 `WORK` 是独立工作目录，`WEIGHTS` 是按清单保存的权重根目录。所有路径使用绝对路径。

```bash
repo="$PWD"
git fetch origin looplora/ouro-crg-e1-order
version=bcfc63a029d1437ba89c3d098034365983acb817
export SOURCE="$WORK/source"
mkdir -p "$SOURCE"
git archive "$version" experiments docs/studies looplora | tar -x -C "$SOURCE"
export PYTHONPATH="$SOURCE:$repo${PYTHONPATH:+:$PYTHONPATH}"
export REP_DATA="$WORK/inputs" E1_INPUT_ROOT="$WORK/inputs"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
study=experiments.long_training_retention
python -m "$study.catalog" --source "$SOURCE" > "$WORK/paths.txt"
python -m "$study.catalog" --source "$SOURCE" --verify "$WEIGHTS" > "$WORK/verified.jsonl"
cmp "$WORK/verified.jsonl" "$repo/experiments/long_training_retention/report/weights.jsonl"
```

权重由原训练数据盘提供，Git 仅保存每个预算的分支摘要。运行 `catalog` 无需加载底座。将 `$REP_DATA/extension/trace`、`$REP_DATA/crg` 分别指向原始已准备的数据根，文件摘要与开发题 ID 按原协议校验。构造开发集时使用原版去重叠规则，测试提示只做排除匹配。补评不生成测试集回答。

使用 Python 3.11、PyTorch 2.14.0+cu130。Ouro 使用 Transformers 4.57.6、原生 SDPA 和 `dynamic_full` 缓存，设置 `LOOPLORA_OURO_SNAPSHOT`。Inkling 使用 Transformers 5.25.1、Accelerate 1.13.0、原生 eager 注意力与 grouped_mm，设置 `INKLING_SNAPSHOT` 和 `REP_CACHE`。后者按[原版存储协议](../trace-native-ce-seed11/inkling-storage.md)准备，TRACE 沿用词表暂存。安装原生评分依赖 rouge、sacrebleu。原生生成命令在仓库以外的目录启动，让 Python 首先加载固定提交的底座和评测代码。

```bash
cd "$WORK"
python -m "$study.measure" --source "$SOURCE" --output "$WORK/items" --archive-only
CUDA_VISIBLE_DEVICES=0 python -m "$study.native" --source "$SOURCE" \
  --storage "$WEIGHTS" --output "$WORK/native" --tag ouro-trace \
  --jobs fisher/64000 fisher/256000
python -m "$study.measure" --source "$SOURCE" --native "$WORK/native" \
  --output "$WORK/items" --only fisher/ouro-trace/64000 fisher/ouro-trace/256000
```

每个进程选择一个底座和基准，按清单的 `method/budget` 列出该组待跑的全部预算。四个组名为 `ouro-trace`、`inkling-trace`、`ouro-crg` 和 `inkling-crg`。可按 `--part acquisition` 和 `--part final` 拆分非末项即时与完整终点评测。Inkling 额外按原生分批保存生成 token。重启时只复用完整且通过摘要校验的结果。评完全部单元后，去掉 `measure` 的 `--only` 即可逐套复算。

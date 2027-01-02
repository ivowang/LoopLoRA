# 循环位置与字母偏好

[科学问题与预先固定的估计量](../../docs/empirical_study/loop-readout/protocol.md) · [第一阶段改选下界](../../docs/empirical_study/loop-readout/label-bound.md) · [主评复现](../../docs/empirical_study/order-scale/runbook.md)

在仓库根目录按以下顺序执行。沿用第一阶段的全部原始记录和第二阶段环境。`pilot` 是发现集，`main` 包含新的三个种子以及用于起点对照的状态，已完成的计算会先核验后复用。`window` 对应第一阶段中间权重。指定单个权重时也可直接传 `211-rl-MCI@192` 等已封存的标识符。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES=''
"$vp" -m experiments.loop_readout.inputs
"$vp" -m experiments.loop_readout.pilot
"$vp" -m pytest -q experiments/loop_readout
order_scale_device 3
"$vp" -m experiments.loop_readout.probe shift pilot
"$vp" -m experiments.loop_readout.probe cross pilot
"$vp" -m experiments.loop_readout.probe shift main
export CUDA_VISIBLE_DEVICES=''
for group in pilot main; do
  "$vp" -m experiments.loop_readout.report "$group" --from-files --check
  "$py" -m experiments.loop_readout.report "$group"
  "$py" -m experiments.loop_readout.figures "$group" --check
done
```

- `inputs.py` 只缓存提示 token 与合法字母。`probe.py` 使用原始训练策略的四轮前向，在与最终归一化权重相同的四次调用上各保留最后一个提示位置，再经词表头取十个字母的分数。每份权重按短、中、长三个批次逐值比对单独执行指定循环次数的结果。`shift` 包含 20,480 次提示，`cross` 包含 12,800 次提示，其中 1,280 次与主移位面板相同。
- `measure.py` 用未看答案的 512 题估计与题目无关的字母偏好和内容尺度，然后在另外 1,536 题上测量。BF16 分数转双精度后先按原选项对齐累加，再中心化，避免舍入将本来并列的内容判为单一赢家。`levels` 中命中率、选 A 率和并列率为百分数，`scale` 为校准集内容分数均方根。`content_ms`、`position_ms` 与 `residual_ms` 是测试集中的均方，和等于逐提示中心化后的总均方。`canonical_hit` 是平均十个摆放后的内容命中率，`hit` 是逐次选答案再平均。`canonical_rank` 使用并列平均名次。
- `pairs` 中 `x` 是分块或逐步轮换，`y` 是混合，`xy` 表示把混合的偏好移到前者，`yx` 表示反向操作。`gap=offset+rest`。`zero` 是均减去自身偏好后的差，`warm` 是都加上起点偏好后的差，`unscaled` 是未缩放的对称偏好分量。`offset_half1/2` 分别用前、后半校准题估计。`4-3` 的区间用同一题上的差值变化直接抽样。`disagree` 是移位后两模型选项不同的次数，`exact` 是其中换偏好后准确复现供方字母的次数，`spoil` 是原来相同、换后不同的次数。`mean` 行的次数为三个种子计数之和，区间依然以题为单位。`item-effects` 给出条件于校准样本的逐题差值频数，支持独立复算主要对比和区间。
- `anchors` 比较各状态第四轮分数最大值与已核验的 vLLM 选择。`not_maximum` 表示 vLLM 所选字母在该次前向中严格低于最高分。`letter-slot` 只用于额外变动字母的诊断，`usual_` 指字母从 A 顺排的情况，`odd_` 指其他九种字母次序。`slot` 与 `letter` 分别计第一个物理位置和字母 A。`overlap_` 字段核对同一提示在两个不同批次布局中的选择和分数。

有完整原始输入和读出时，去掉 `--check` 重新写入汇总。仅用公开表格时，执行 `python -m experiments.loop_readout.report pilot` 或 `python -m experiments.loop_readout.report main` 可核验成对效应、频数和区间。公开表没有词表分数向量、原始题干或题目编号。

## 三个新排列

[新排列协议](../../docs/empirical_study/loop-readout/permutation-protocol.md)在 101 的原始循环移位读出后登记。原始提示与新排列分目录保存。输入检查分别重新分词并对比原始换位组及新排列的摘要。新排列的 GPU 探针需先核对本组所有对应的 `shift` 文件。每题 3 个新提示，总共 4,608 个。首次构造输入共 1,030,610 个 token，最长 846 个。十个旧版本与三个新版本在每个问题内部按 token 逐串核对互异。

```bash
source experiments/order_scale/env.sh
export CUDA_VISIBLE_DEVICES=''
"$vp" -m experiments.loop_readout.inputs
"$vp" -m experiments.loop_readout.permute_probe build
for group in pilot main; do
  order_scale_device 3
  "$vp" -m experiments.loop_readout.permute_probe "$group"
  export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
  "$vp" -m experiments.loop_readout.permute_report "$group" --from-files
  "$py" -m experiments.loop_readout.permute_report "$group"
done
```

按新标签优先级破并列时，内容聚合 `aligned` 使用新排列中字母最靠前的候选。`canonical_hit` 按原选项顺序。均分并列版本 `aligned_tied` 和 `canonical_tied` 应给出相同结果。三个新排列对每题正确选项未必位置均衡。`perm-hist` 发布按题平均后的主要对比频数，复算时保持重排提示与训练种子的题内配对。`mse_gain`、其余连续指标和次要并列结果的完整核验需另行访问原始预测并加 `--from-files --check`。

只使用公开表格时，可在带中文字体的环境运行 `python -m experiments.loop_readout.perm_visuals pilot` 或 `python -m experiments.loop_readout.perm_visuals main`。它会先验证按题频数、同种子分差和四项分解，再绘制绝对分、相对 MIX 的分差和分项图。加 `--check` 可比对同环境的图像。

对第 3 轮到第 4 轮逐题变化，先运行 `CUDA_VISIBLE_DEVICES='' "$vp" -m experiments.loop_readout.movement pilot --from-files` 和 `CUDA_VISIBLE_DEVICES='' "$vp" -m experiments.loop_readout.corrections pilot --from-files`。将 `pilot` 换成 `main` 即复核第二阶段。添加 `--check` 验证本地原始读数与表格。公开表格可去掉 `--from-files` 比较加和、分母、条件分差与总分差，再运行 `"$py" -m experiments.loop_readout.movement_figure pilot`。联合组按所有种子的题目与排列组合统计条件率，按题抽样，同一题的多个版本、轮次和种子保持在一起。

固定第 3 轮分组并检验字母与位置时，需要先完成十个移位、内容与编号交叉、三个新排列以及上面的逐题统计。运行 `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$vp" -m experiments.loop_readout.matched pilot --from-files` 生成 `held-strata` 和 `numbering` 表，加 `--check` 核对源文件。公开核验命令 `"$py" -m experiments.loop_readout.matched pilot` 检查四个互斥组与原始总分差的一致性。`"$py" -m experiments.loop_readout.matched_figure pilot` 重绘分组贡献图。三个命令中的 `pilot` 均可换为 `main`。

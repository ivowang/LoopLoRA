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

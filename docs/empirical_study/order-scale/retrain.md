# 同种子重训产生多大差别

2027-01-02。第二阶段训练期间补充，尚未生成新模型的终点评测。首批诊断发现，MCI 与 RR 在第 1 步用完全相同的 12 道数学题，三个 SFT 种子各自的首步损失相同，但更新后适配器摘要不同。GRPO 的 211 号种子首步也有这个现象，96 条回答按题、采样号、token、行为对数概率、停止原因与奖励逐字段核对一致。该检查不能确定差异来自哪一个算子。主协议固定初始状态、输入和随机流，没有要求反向传播在独立进程间逐位一致。共享首段分叉仍直接复制相同的权重与 AdamW 状态。

[补充分析](advantage.md)在相同种子重训上追踪首个不同的生成 token，并按奖励与组内优势是否改变分别计数。

## 对照

用相同的封存语料、独立进程、相同程序与物理卡重复 211、307、401 三个种子上的 SFT 分块 MCI、逐步轮换 RR 和同批混合 MIX，每条完整 192 步。全部在本机第 3 张编号卡（GPU 3）上训练。另在 GPU 0 对 211 号种子的在线 GRPO MCI 独立重训一次，重新生成在线回答。以预定的一个种子和一个次序限制在线生成成本，不据此估计所有 RL 训练的重复性。每条仅复测终点开发三域、ARC-Challenge 开发集和 MMLU-Pro 的原生四轮评测，不用于替换主结果或增加种子数。另存输出和 SwanLab 记录。

## 测量

- 每对训练核对配方、初始权重、数据指纹、全部逐批题目、学习率、训练步数与软件摘要。记录第一步损失、梯度范数和权重摘要是否相同，以及权重摘要首次不一致的步。SFT 全程监督 token 总量应相同。GRPO 逐步比对保存的回答，按采样号比较 token、停止原因、奖励，记录首次分化。
- 对每个面板报告终点评分差、同题由对到错和错到对的数量及二者之和。两次训练中单独算 MCI 减 MIX、RR 减 MIX、MCI 减 RR 的配对差。SFT 各种子分列，并比较两次重训差值的偏移和方向。给出同种子同调度重训之间、同种子不同调度之间和不同种子同调度之间的题目对错不同率。按三域各自题数计算后再等权汇总。MMLU-Pro、ARC 另列选择 A 与否的变化。
- 这是技术重复性诊断。两次训练的差包括训练中数值变化经后续更新的累积效应，在 GRPO 中还包含生成内容的变化。不能把它从调度效应中直接扣掉。另有[相同权重的重复解码](../ouro-pilot/fixed-decode.md)单独检查评测端。

## 复现

在[主实验环境](runbook.md)下执行。为避免覆盖主结果，令 `OS_ROOT` 指向原根目录下的 `technical-repeat`。物理 GPU 3 的 SFT 固定顺序为每个种子依次运行 MCI、MIX、RR，种子按 211、307、401 排列。GPU 0 单独运行 `211-rl-MCI`。各组从共同热身开始重训，不复用主实验中的正式更新。生成时取相应的 `@192`，评分和重判使用同一映射。训练标量的记录和远程验收在 `tracking` 命令上增加 `--replica`。

在物理卡空闲时，从仓库根目录分开执行。先获取主目录对应设备的锁。会话记录保存的是当前主机可见的设备序号，未保存设备的序列号。比较时也核对两组引擎的实际归约记录。评测采用同型号 GPU，可在允许的空闲设备间分配。

```bash
source experiments/order_scale/env.sh
(
  exec 8>"$OS_ROOT/cache/gpu-3.lock"
  flock -n 8 || exit 1
  export OS_ROOT="$OS_ROOT/technical-repeat"
  bash experiments/order_scale/batch.sh 3 {211,307,401}-sft-{MCI,MIX,RR}
)
(
  exec 8>"$OS_ROOT/cache/gpu-0.lock"
  flock -n 8 || exit 1
  export OS_ROOT="$OS_ROOT/technical-repeat"
  bash experiments/order_scale/batch.sh 0 211-rl-MCI
)
```

训练审查、远程标量核对、五项评测与重判都需在重复实验的根目录执行。最后回到主实验的根目录运行 `"$vp" -m experiments.order_scale.retrain_source`。从公开计数复算使用 `python -m experiments.order_scale.retrain --check`，同时核对主表的原训练和原评分摘要。`training` 的首次差异步为 0 表示这项统计量在 192 步都没有发生差异。`rollouts` 中 `logp` 是行为对数概率序列不一致的回答数，包含因 token 已不同而无法逐位对应的序列，`any` 为四项检查的并集。

`schedule-shift` 中 `same_direction` 和 `opposite_direction` 要求两次都有单侧正确，`both_zero` 指两次的调度差都为零，`one_zero` 指只有一次有单侧正确。`matched_pct` 计入同方向和两次差都为零的题。`sft-mismatches` 的三列分别在种子与调度相同的 9 对训练、相同调度不同种子的 18 对和相同种子不同调度的 18 对上平均。后两类比较各自在原训练和重训内部配对。

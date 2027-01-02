# 在循环 Transformer 上，串行学习何时接近混合训练

[论文数据](../../paper.md) · [全项目索引](../README.md) · [原始训练量实验](../motivation/README.md) · [三领域后训练](ouro-pilot/results.md)

## 把问题拆成四个可核验的比较

| 问题 | 实验 | 阅读入口 |
| --- | --- | --- |
| 训练量增加后，差距来自刚学完时还是后续训练？ | Ouro、Inkling，CRG 与 TRACE。串行即时减混合，加上串行从即时到最终的变化 | [两底座的 45 组分解](serial-vs-mixed.md) · [Ouro 在 CRG 上的逐题跟踪](exposure-dynamics/README.md) |
| 接近的均分下，两组答对的是同样的问题吗？ | Ouro。比较 SFT、在线 GRPO 在数学、代码、指令上的学习和迁移 | [第一阶段结果](ouro-pilot/results.md) · [训练各窗口](ouro-pilot/stages.md) · [11 项外部评测](ouro-pilot/external.md) |
| 串行与混合之间，学习顺序、间隔和训练量各自起什么作用？ | 两种目标、三个训练种子。完整预算覆盖六种分块顺序、逐步轮换、同批混合 | [第二阶段设计](order-scale/protocol.md) · [新种子首组](order-scale/review-211/README.md) · [题目间重现](order-scale/reproducibility.md) · [奖励与实际开销](order-scale/training-signals.md) · [外部验证](order-scale/transfer.md) |
| 变化与循环计算的哪一部分相关？ | 把不同训练阶段的投影放入不同轮次。另在选择题中逐轮读出，改变选项与字母的对应关系 | [逐轮换权重](recurrent-switch/README.md) · [实际生成与同题错误](recurrent-switch/generation.md) · [回答偏好和区分度](recurrent-switch/binary.md) · [字母偏好的解释边界](loop-readout/label-bound.md) · [逐轮纠错与保留](loop-readout/README.md) · [新排列对照](loop-readout/permutation-protocol.md) |

## 先看哪几张图

**三领域均分只差一道题，两个模型在其他评测上也接近吗。** 新种子 211 中，分块减混合的三领域合计在 SFT 为 +1 题，GRPO 为 −1 题。在 MMLU-Pro 上为 +165 和 −340 题。[原始计数与同题拆分](order-scale/review-211/README.md)

![三领域与选择题的双向得失](order-scale/review-211/figures/letter-parts.png)

**换一个混合对照，串行的相对名次会变吗。** Ouro × CRG 的 128k 档，第二项 InfLoRA 即时答对 105 题。两任务混合答对 174 题，十任务混合答对 91 题。[固定任务训练量的参照变化](exposure-dynamics/prefix-results.md)

![不同任务集合下，第二项在独立混合模型与串行轨迹上的正确数](exposure-dynamics/figures/prefix-control.png)

**差距的组成随训练量怎样变。** 在《原始训练量实验》的 Ouro × CRG 中，先排除最后一项，因为它没有后续训练。在混合终点独对的题中，普通串行 LoRA 刚学完该项时答对的比例从 4k 的 131/411 变为 256k 的 673/789。两档的分母分别选取，不能据此判断同一批题更容易遗忘。[两档都刚学会的同题比较](exposure-dynamics/README.md)单独报告。

![混合和串行独对的题由哪些部分组成](exposure-dynamics/figures/disagreements.png)

**同分和同题之间的区别。** 第一阶段一组 SFT 串行与混合模型在 MMLU-Pro 固定归约重测中相差 21 题，但有 519 题的对错不同。在线 GRPO 下，要同时核对净分差、与选 A 有关的变化、以及全局字母偏好改变不能复现的改选。[计算与限制](loop-readout/label-bound.md)

![字母改选方向和加性偏好的下界](loop-readout/figures/pilot-directions.png)

**第 4 轮为什么拉开差距。** 101 号种子的 GRPO 组中，原先两边都答对的 4,889 次，串行改错 464 次，混合改错 266 次。算入原先各自独对的作答，全部改错次数变成 560 和 564。[按第 3 轮作答分组](loop-readout/README.md)

![同题纠错与总改错的来源](loop-readout/figures/pilot-moves-MCI.png)

**一种能部分预测新排列的读出偏好。** 用每题十个旧排列估计位置偏好，再从三个新排列的分数中减去。101 号种子的 GRPO 串行相对混合从 −5.51 分变为 −1.09 分。两组绝对分都提高。这里只改读出并用了同题额外计算。[同领域错配与分解](loop-readout/README.md#用十个旧排列估计偏好在三个新排列上复验)

![同题位置偏好对三种新排列的预测能力](loop-readout/figures/pilot-perm-correction.png)

**同样的均分可以隐藏多大的学习与保留差距。** 256k 的第 2 → 3 项，在前两轮和后两轮之间移动同样的权重，二进制矩阵多答对 78 题，二进制交替少答对 83 题。两任务平均只差 0.98 分。[同一更新与同任务两种对照](recurrent-switch/roles.md) · [加性阈值能解释到哪一步](recurrent-switch/threshold.md)

![同样更换两轮，同一更新对学习和保留有不同影响](recurrent-switch/figures/new-and-old.png)

**替换同一更新的两轮，位置有影响吗。** 在 128k 串行 LoRA 的阶段 8 到 9，同一对 Q/V 在矩阵旋转与字符串同构上给出相反方向。[全掩码条件概率](recurrent-switch/README.md)

![对照替换次数和位置的十二组结果](recurrent-switch/figures/assignments-answer_logp.png)

## 对照口径

- 原始 CRG 与 TRACE 的 1k 表示 1,000 次监督样本暴露，同一训练题可重复出现。正式三领域实验每个训练组在热身后最多使用 2,304 个不同提示，每题只训练一次。在线 GRPO 每题采 8 次，8 次采样不能折成 8 道独立训练题。
- 阶段窗口、训练种子和循环深度分开。训练阶段对应同一条训练轨迹上的不同权重，训练种子改变正式训练的随机源。循环轮次对应一次前向内反复使用的共享层。
- 首评与固定归约的重测分列。第一阶段使用种子 101。第二阶段的 211、307、401 共同使用同一份热身增量，不与 101 混为四次独立实验。各项区间采用同题重采样，只反映固定训练后的题目不确定性。

## 复现

[原机权重与迁移核验](../studies/motivation-handoff/README.md) · [逐题暴露量](../../experiments/exposure_dynamics/README.md) · [共同热身与第一阶段](ouro-pilot/reproduction.md) · [第二阶段运行命令](order-scale/runbook.md) · [结果表复算](../../experiments/order_scale/README.md) · [训练信号](../../experiments/feedback_signal/README.md) · [读出诊断](../../experiments/loop_readout/README.md) · [权重替换](../../experiments/recurrent_switch/README.md)

以上各图按原机数据、第一阶段和第二阶段种子分开标记。单种子观察只用于形成假设，完整三种子比较单列。

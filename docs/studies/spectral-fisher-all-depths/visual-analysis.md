# TRACE 四读出实验的可视化分析

这组图追踪了两条官方顺序、种子 11 的所有训练阶段。Ours 是硬谱分段加 Fisher(1,2,3,4)，对照是原始静态 InfLoRA 重放。主图都使用同一批 7,794 条完整测试样本，TRACE 分数按八任务等权平均。图中的 pp 指 0–100 分数尺度上的差值。 [整套图的矢量 PDF](figures/trace-visual-analysis.pdf) · [方法与实验配方](method.md) · [全量数据与最终表](README.md)

## 差距在训练的哪一段出现

![两条顺序、四个推理深度的八任务宏平均训练轨迹](figures/training-trajectories.png)

顺序 1 的四轮推理在第 2 阶段就领先 12.23 点，到第 5 阶段只领先 1.45 点，最终领先 0.90 点。顺序 2 从第 1 阶段落后 9.82 点，到第 3 阶段缩小至 0.66 点，最终落后 1.88 点。这里每个阶段都评测八个任务，包括还未训练的任务。下面的分解可以把这段差距归到各任务学到之前、学习当时和学完之后。

## 额外的循环在哪些任务上有收益

![逐阶段相邻深度收益及第八阶段三轮到四轮的逐任务增益](figures/depth-gains.png)

终点从三轮加到四轮，Ours 在两条顺序分别升 **5.18** 和 **4.20** 点，InfLoRA 分别变化 **−0.41** 和 **+0.28** 点。两条顺序的 Ours 都主要从 FOMC 和 MeetingBank 获益。顺序 1 还包含明显的 C-STANCE 增益，三项合计贡献 83.6% 的宏平均增益。顺序 1 在训练中段还有几次从两轮加到三轮后分数下降，第四轮在同一阶段把分数拉回。这让中间读出和最终读出值得一起观察。

## 训练前已有的分数、当阶段学习、后续变化

![最终分差分解与 ScienceQA、MeetingBank 的阶段轨迹](figures/learning-and-retention.png)

令任务在阶段 $t$ 学习，$s_k$ 为该任务在阶段 $k$ 的分数。三个量分别为学前分数 $s_{t-1}$、自身阶段增益 $s_t-s_{t-1}$、之后的变化 $s_8-s_t$。对两种方法做差后再对八任务取均值，三项仍精确加成终点分差。第三项把最后一个任务的零变化也计入，因此等于报告中两种方法 BWT 差值的 $7/8$。

顺序 1、四轮推理下，Ours 的学前分数高 **10.95** 点，自身阶段增益低 **10.15** 点，之后的变化好 **0.09** 点。ScienceQA 的学前成绩已经是 **76.35 对 11.20**，学完该任务后是 **78.65 对 75.80**。MeetingBank 也有更高的学前分数。大幅领先的学前成绩意味着可继续提高的空间更小。顺序 2 的四轮学前差只有 −0.35 点，自身阶段增益低 1.93 点，之后的变化好 0.39 点。两条顺序的终点差来源不同。

## 逐任务差距是什么时候形成的

![顺序 1 的四深度阶段与任务差值热图](figures/task-gaps-order1.png)

![顺序 2 的四深度阶段与任务差值热图](figures/task-gaps-order2.png)

每格是 Ours 减 InfLoRA。框标出当阶段训练的任务，固定列顺序方便横比两条官方顺序。顺序 1、四轮的 ScienceQA 大幅领先发生在它自己的训练阶段之前，顺序 2 的一轮 Py150 差距在它自己的第 6 阶段明显扩大。这些格子可以与上面的分解对照，区分学前迁移、当阶段学习和后来的变化。

## 新加入的一轮 Fisher 改变了哪些得分

![相对 Fisher(2,3,4) 的宏平均轨迹和终点逐任务差值](figures/fisher-readout-comparison.png)

这里只比较硬分段的两种 Fisher 配方。顺序 2 的一轮终点下降 **3.34** 点，其中 Py150 和 NumGLUE-ds 分别下降 13.04 和 12.31 个任务分数，合计贡献 **−3.17** 个宏平均点。同一顺序三轮的 FOMC 升 16.53 个任务分数，带来明显的三轮收益。首阶段的适配器相同，图中第 1 阶段的细小差值来自同一权重的两次评测。这是对使用同一测试样本的历史运行的描述性比较。

## 四轮总分的顺序差有多少来自任务间抵消

![两条顺序的有符号宏平均差、逐任务绝对差与四轮终点逐任务差](figures/order-sensitivity.png)

从顺序 1 换到顺序 2，四轮终点宏平均在 Ours 上变动 **+0.56** 点，在 InfLoRA 上变动 **+3.34** 点。先对每个任务的顺序差取绝对值再平均，结果是 **2.53** 和 **3.34** 点。Ours 的 NumGLUE-cm 升了 12.35 个任务分数，其余七项小幅下降，部分抵消成较小的总体差。顺序 1 四轮终点的 Ours 优势在完整测试集是 +0.90 点，在其中固定的 1,817 条子集上是 −0.17 点。 [完整与子集分数](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/summary.json)

## pass@1 的结论怎样随任务权重变化

![四深度 pass@1 宏平均、微平均差值与四轮各任务正确数](figures/pass-at-one.png)

四轮两顺序合计，五任务等权的 pass@1 是 Ours **59.75%**、InfLoRA **60.65%**。按题数加权则是 **62.65%** 对 **61.76%**。顺序 1 的 C-STANCE 和 ScienceQA 各有 2,000 题，Ours 分别多答对 119 和 57 题，带动样本加权结果。图中同时保留任务等权的视角，能看到小任务的相对变化。 [各阶段、任务和深度的正确数](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/summary.md#pass1-on-the-five-trace-accuracy-tasks)

## Fisher 摘要和下一阶段更新实际改变了什么

![相同首阶段适配器上的 Fisher 块 trace 及新旧摘要对下一阶段更新的交叉评分](figures/fisher-geometry.png)

两种硬谱分段配方在首阶段结束时的 48 个 Q/V 适配器逐张量相同。用同一首阶段锚点观察保存的秩 24 Fisher 摘要，第一轮块的 trace 份额在 C-STANCE 上从 **37.15%** 升至 **40.12%**，在 NumGLUE-cm 上从 **60.08%** 升至 **71.74%**。由截断前的总 trace 反推，深度 1 读出本身的份额分别约为 4.29% 和 27.73%。各个更深的读出也会经过第一轮。四读出摘要的 trace 分别有 99.60% 和 98.57% 仍落在原三读出的摘要子空间内。

下排把实际第二阶段的两种更新都放回同一个首阶段锚点，分别用两份摘要计算历史惩罚。用四读出摘要评分时，四读出更新的惩罚值分别是三读出更新的 **0.91 倍**和 **0.30 倍**。第一轮权重位移的 Frobenius 范数接近，两条顺序分别是 4.60 到 4.63 和 3.94 到 3.93。这量化了首个任务切换时更新方向与保存曲率的对齐。 [摘要与交叉评分数据](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/fisher-geometry.json)

## 复现图片

从仓库根目录用装有 NumPy 与 Matplotlib 的 Python 运行下列命令。绘图读取已归档的评测报告和由检查点计算的 Fisher 诊断 JSON。 [绘图代码](../../../experiments/trace-spectral-fisher-all-depths-seed11/plot_results.py) · [Fisher 诊断代码](../../../experiments/trace-spectral-fisher-all-depths-seed11/fisher_geometry.py)

~~~bash
python experiments/trace-spectral-fisher-all-depths-seed11/plot_results.py
~~~

用装有 PyTorch 的 Python 可从数据盘检查点重新生成 Fisher 诊断 JSON。

~~~bash
CUDA_VISIBLE_DEVICES='' python experiments/trace-spectral-fisher-all-depths-seed11/fisher_geometry.py
~~~

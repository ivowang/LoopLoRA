# 哪一步改变了旧任务的表现

读图时先选方法，再沿一行从左往右看。列名是刚刚训练的任务，格子里的数值来自**此前学过的全部任务**。正数表示旧任务合计得分上升，负数表示下降。第一个阶段没有旧任务，所以从第 2 阶段画起。图中只收录已经通过全量核验的矩阵。 [完整矩阵索引](../../../docs/README.md#主结果与阶段矩阵) · [论文指标定义](../../../paper.md#43-指标与矩阵) 每个基准各有 22 条轨迹，包括两套底座的 18 条主表记录和 4 条额外标定对照。

## TRACE

![TRACE 各训练阶段对 BWT 的贡献，按方法和底座分组](trace-stage-transfer.svg)

在 Ouro 上，秩 8 Multi-depth Fisher 和 InfLoRA 逐项累计的正向变化都约为 +0.66 个百分点，负向变化分别为 −0.37 和 −0.69。两者最终 BWT 的差异主要来自秩 8 Multi-depth Fisher 在旧任务上的负向变化较小。秩 32 Multi-depth Fisher 的即时分数更高。最后训练 20Minuten 时，秩 32 Multi-depth Fisher 在前七项任务的均分下降 0.49 个百分点。

顺序 LoRA 在 Ouro 上学完 ScienceQA 后对 BWT 的贡献为 −17.98，紧随其后的 NumGLUE-cm 贡献 +10.32。在 Inkling 上，顺序 LoRA 的最大单阶段负向贡献出现在 20Minuten。该阶段恰好出现大量末尾换行。解读严格匹配的下降时，需同时看[去除首尾空白后的分数](trace-whitespace.md)。

## CRG Algorithmic

![CRG 各训练阶段对 BWT 的贡献，含两种底座及秩 8 读出对照](crg-stage-transfer.svg)

Ouro 的秩 8 Multi-depth Fisher 取得接近零的 BWT，分解后有 +1.67 和 −1.61 个百分点的变化。InfLoRA 对应为 +0.53 和 −0.89。此处 Multi-depth Fisher 的正向、负向变化幅度都比 InfLoRA 大。无 Fisher 消融在学完 string_manipulation 后对 BWT 的贡献为 −9.53，约占最终净下降的一半。 [CRG 逐题变化](crg-pairs.md)另行统计具体哪些题从对变错或从错变对。

## 计算与限制

令 $K$ 为任务数，$P_{k,i}$ 为学完第 $k$ 个任务后在第 $i$ 个任务上的分数，按 0–100 计。各阶段的贡献为

$$
C_k=\frac{1}{K-1}\sum_{i=1}^{k-1}(P_{k,i}-P_{k-1,i}),\qquad
\sum_{k=2}^{K} C_k=\operatorname{BWT}.
$$

固定分母使同一行可以相加。第 $k$ 阶段旧任务的平均分变化为 $C_k(K-1)/(k-1)$，只有最后一列的阶段贡献直接等于当时的旧任务平均分变化。每一步都排除正在训练的任务和未来任务。

Gains 与 Losses 在求和前先把每个旧任务每一阶段的变化按正负分开，两项也相加得到 BWT。同一任务在不同阶段可以分别贡献正数和负数。每个格子显示两位小数，颜色按绝对值的平方根着色，到 2 个百分点饱和，汇总始终使用原始分数。

这些数值描述单一顺序和种子下相邻检查点的变化。训练进度、任务身份及顺序相互关联，无法凭该分解确定任务间的因果干扰，或判断增加循环深度是否放大遗忘。

在仓库根目录运行以下命令，可检查 44 张矩阵的覆盖率并复算两张图。 [复算与作图代码](../stage_transfer.py)

~~~bash
python -m experiments.trace-native-ce-seed11.stage_transfer --require-complete
~~~

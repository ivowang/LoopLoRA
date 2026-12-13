# TRACE 四读出联合 Fisher 与静态 InfLoRA

Ours 在 Ouro-1.4B 上用硬谱分段和等权 Fisher(1,2,3,4) 从冻结底座训练。静态 InfLoRA 重放早期 TRACE 两顺序实验的检查点。两条官方顺序均使用种子 11，两组每任务每投影的总秩均为 8。每个阶段和推理深度用 vLLM 0.18.0 评测同一组 7,794 条完整测试样本。 [方法与训练配方](method.md) · [实验归档](../../../experiments/trace-spectral-fisher-all-depths-seed11/README.md)

逐阶段曲线、深度增益、学前分数与遗忘、顺序敏感性和 Fisher 摘要诊断可一起浏览。 [可视化分析](visual-analysis.md) · [矢量 PDF](figures/trace-visual-analysis.pdf)

## 终点 TRACE 宏平均

成绩是第八阶段的八任务宏平均，单位为百分比。差值是 Ours 减 InfLoRA，单位为百分点。

| 推理深度 | 顺序 1 Ours | 顺序 1 InfLoRA | 差值 | 顺序 2 Ours | 顺序 2 InfLoRA | 差值 | 两顺序平均差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.02 | 36.40 | −8.38 | 26.93 | 39.77 | −12.84 | −10.61 |
| 2 | 50.10 | 52.51 | −2.41 | 50.31 | 56.40 | −6.09 | −4.25 |
| 3 | 50.59 | 55.28 | −4.68 | 52.13 | 57.93 | −5.80 | −5.24 |
| 4 | 55.77 | 54.87 | +0.90 | 56.33 | 58.21 | −1.88 | −0.49 |

四轮推理时，Ours 的两顺序平均是 56.05，InfLoRA 为 56.54。两顺序终点的绝对差在 Ours 为 0.56 点，在 InfLoRA 为 3.34 点。一轮推理时，Ours 平均即时分数低 10.95 点，BWT 高 0.39 点，因此终点差主要来自各任务刚学完时的得分。即时分数按每个任务刚学完的成绩平均，BWT 按前七项任务的终点成绩减即时成绩平均。 [完整汇总与深度增益](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/summary.md#official-trace-scores)

## 四个深度的 pass@1

对五项原生准确率任务共 4,902 条样本各做一次贪心生成。下表按五项任务等权平均，单位为百分比。

| 推理深度 | 顺序 1 Ours | 顺序 1 InfLoRA | 差值 | 顺序 2 Ours | 顺序 2 InfLoRA | 差值 | 两顺序平均差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 28.66 | 35.51 | −6.85 | 31.07 | 43.31 | −12.24 | −9.55 |
| 2 | 52.12 | 55.57 | −3.46 | 52.52 | 61.53 | −9.01 | −6.23 |
| 3 | 53.88 | 58.83 | −4.95 | 56.13 | 62.87 | −6.74 | −5.84 |
| 4 | 59.18 | 58.40 | +0.78 | 60.32 | 62.90 | −2.59 | −0.90 |

四轮推理的两顺序 pass@1 宏平均为 59.75 和 60.65。按样本加权时，Ours 与 InfLoRA 分别答对 6,142 和 6,055 道题，分母均为 9,804。汇总保留逐阶段、逐任务的正确数及宏平均、微平均。 [pass@1 详细汇总](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/summary.md#pass1-on-the-five-trace-accuracy-tasks) · [逐阶段分数和计数](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/summary.json)

## 加入一轮读出后与 Fisher(2,3,4) 的差值

下表为四读出实验减去已归档的三读出实验。两版均使用总秩 8，表中使用相同的测试样本和推理深度。

| 推理深度 | 顺序 1 终点差 | 顺序 2 终点差 | 两顺序平均差 |
| --- | ---: | ---: | ---: |
| 1 | +0.56 | −3.34 | −1.39 |
| 2 | +0.06 | −0.05 | 约 0 |
| 3 | −1.16 | +1.40 | +0.12 |
| 4 | −0.75 | −0.52 | −0.63 |

新增一轮标定对两条顺序的一轮推理影响方向相反。顺序 2 的一轮降幅主要来自 Py150 和 NumGLUE-ds，两项成绩分别低 13.04 和 12.31 点，共解释八任务均分下降的 3.17 点。四轮终点在两条顺序都下降，两顺序均分从 56.68 降到 56.05。 [三读出归档](../spectral-fisher-depths/README.md) · [历史差值与即时、BWT](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/summary.md#difference-from-the-archived-fisher-2-3-4-run)

## 阶段矩阵与复现

每条顺序都有两种方法 × 四个深度的八份 8×8 矩阵，训练阶段为行，评测任务为列。固定测试子集、训练日志、原始分片、核验记录和检查点摘要均在实验归档。 [顺序 1 矩阵](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/order1-matrices.md) · [顺序 2 矩阵](../../../experiments/trace-spectral-fisher-all-depths-seed11/report/order2-matrices.md) · [核验记录](../../../experiments/trace-spectral-fisher-all-depths-seed11/review.md) · [归档索引](../../../experiments/trace-spectral-fisher-all-depths-seed11/artifacts.json)

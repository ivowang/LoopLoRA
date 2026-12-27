# 固定任务集合，增加每项数据量

[动机实验](../README.md) · [改看增加任务数](../task-count/README.md) · [配对方案](../protocol.md)

横轴是完整训练预算，1k 表示 1,000 次样本暴露，重复样本重复计数。批内混合 LoRA 沿同一条训练轨迹取九个检查点，串行方法在每档预算从底座独立训练。

方块是**混合终点**。空心菱形是**串行即时均分**，汇总同一档训练中各任务刚学完时的不同检查点。实心圆是**串行最终均分**，所有任务都用该档最后一个检查点。各任务等权。

均分图下两行分别是**最终 − 混合**和**最终 − 即时**，用未舍入值计算，单位为百分点（pp）。下方的分项图按训练顺序排列，沿用相同标记。各小图右上角标出 256k 档的三项得分。

| 基准 | 串行原始 LoRA | 串行 InfLoRA |
| ---: | ---: | ---: |
| CRG | [Ouro](#串行原始-lora) | [Ouro](#ouro-在-crg-上的表现) · [Inkling](#inkling-在-crg-上的表现) · [均分表](#crg-均分表) |
| TRACE | — | [Ouro](#ouro-在-trace-上的表现) · [Inkling](#inkling-在-trace-上的表现) · [均分表](#trace-均分表) |

## 串行原始 LoRA

仅在 Ouro × CRG 上比较同一套普通 LoRA 配方的两种数据顺序。[查看两种串行方法与混合组的合图](../figures/ouro-crg/means.png)

![Ouro-1.4B Base × CRG 的混合 LoRA 终点、串行原始 LoRA 即时与最终均分](../figures/ouro-crg/mean-plain.png)

![Ouro-1.4B Base × CRG 的 10 项任务各自的混合 LoRA 终点、串行原始 LoRA 即时与最终得分](../figures/ouro-crg/tasks-plain.png)

[九档均分与分差](ouro-crg/README.md#串行原始-lora) · [逐任务得分](ouro-crg/immediate.md) · [均分 PDF](../figures/ouro-crg/mean-plain.pdf) · [均分 SVG](../figures/ouro-crg/mean-plain.svg) · [分项 PDF](../figures/ouro-crg/tasks-plain.pdf) · [分项 SVG](../figures/ouro-crg/tasks-plain.svg)

## 串行 InfLoRA

[CRG](#crg) 和 [TRACE](#trace) 的串行组采用静态 InfLoRA。同一基准的两个模型使用相同纵轴范围。点击表中分数可查看该档的逐任务结果。

### CRG

十项任务均用开发集 pass@1，均分取十项的算术平均。

#### Ouro 在 CRG 上的表现

![Ouro-1.4B Base × CRG 的混合 LoRA 终点、串行 InfLoRA 即时与最终均分](../figures/ouro-crg/mean-inflora.png)

![Ouro-1.4B Base × CRG 的 10 项任务各自的混合 LoRA 终点、串行 InfLoRA 即时与最终得分](../figures/ouro-crg/tasks-inflora.png)

[九档均分与分差](ouro-crg/README.md#串行-inflora) · [逐任务得分](ouro-crg/immediate.md) · [均分 PDF](../figures/ouro-crg/mean-inflora.pdf) · [均分 SVG](../figures/ouro-crg/mean-inflora.svg) · [分项 PDF](../figures/ouro-crg/tasks-inflora.pdf) · [分项 SVG](../figures/ouro-crg/tasks-inflora.svg)

#### Inkling 在 CRG 上的表现

![Inkling 2 Mini Base × CRG 的混合 LoRA 终点、串行 InfLoRA 即时与最终均分](../figures/inkling-crg/mean-inflora.png)

![Inkling 2 Mini Base × CRG 的 10 项任务各自的混合 LoRA 终点、串行 InfLoRA 即时与最终得分](../figures/inkling-crg/tasks-inflora.png)

[九档均分与分差](inkling-crg/README.md#串行-inflora) · [逐任务得分](inkling-crg/immediate.md) · [均分 PDF](../figures/inkling-crg/mean-inflora.pdf) · [均分 SVG](../figures/inkling-crg/mean-inflora.svg) · [分项 PDF](../figures/inkling-crg/tasks-inflora.pdf) · [分项 SVG](../figures/inkling-crg/tasks-inflora.svg)

#### CRG 均分表

| 总暴露量 | [Ouro](ouro-crg/README.md#串行-inflora) 混合 | Ouro 即时 | Ouro 最终 | [Inkling](inkling-crg/README.md#串行-inflora) 混合 | Inkling 即时 | Inkling 最终 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | [18.44](ouro-crg/immediate.md#总暴露量-1k) | [15.31](ouro-crg/immediate.md#总暴露量-1k) | [15.27](ouro-crg/immediate.md#总暴露量-1k) | [20.39](inkling-crg/immediate.md#总暴露量-1k) | [14.41](inkling-crg/immediate.md#总暴露量-1k) | [14.22](inkling-crg/immediate.md#总暴露量-1k) |
| 2k | [20.98](ouro-crg/immediate.md#总暴露量-2k) | [15.12](ouro-crg/immediate.md#总暴露量-2k) | [15.16](ouro-crg/immediate.md#总暴露量-2k) | [22.89](inkling-crg/immediate.md#总暴露量-2k) | [22.03](inkling-crg/immediate.md#总暴露量-2k) | [21.91](inkling-crg/immediate.md#总暴露量-2k) |
| 4k | [26.99](ouro-crg/immediate.md#总暴露量-4k) | [25.82](ouro-crg/immediate.md#总暴露量-4k) | [25.86](ouro-crg/immediate.md#总暴露量-4k) | [32.27](inkling-crg/immediate.md#总暴露量-4k) | [30.78](inkling-crg/immediate.md#总暴露量-4k) | [31.48](inkling-crg/immediate.md#总暴露量-4k) |
| 8k | [32.27](ouro-crg/immediate.md#总暴露量-8k) | [34.18](ouro-crg/immediate.md#总暴露量-8k) | [34.14](ouro-crg/immediate.md#总暴露量-8k) | [36.17](inkling-crg/immediate.md#总暴露量-8k) | [37.27](inkling-crg/immediate.md#总暴露量-8k) | [36.60](inkling-crg/immediate.md#总暴露量-8k) |
| 16k | [42.54](ouro-crg/immediate.md#总暴露量-16k) | [41.25](ouro-crg/immediate.md#总暴露量-16k) | [41.29](ouro-crg/immediate.md#总暴露量-16k) | [45.08](inkling-crg/immediate.md#总暴露量-16k) | [43.95](inkling-crg/immediate.md#总暴露量-16k) | [44.45](inkling-crg/immediate.md#总暴露量-16k) |
| 32k | [46.52](ouro-crg/immediate.md#总暴露量-32k) | [45.00](ouro-crg/immediate.md#总暴露量-32k) | [45.31](ouro-crg/immediate.md#总暴露量-32k) | [47.27](inkling-crg/immediate.md#总暴露量-32k) | [48.48](inkling-crg/immediate.md#总暴露量-32k) | [48.20](inkling-crg/immediate.md#总暴露量-32k) |
| 64k | [49.06](ouro-crg/immediate.md#总暴露量-64k) | [47.19](ouro-crg/immediate.md#总暴露量-64k) | [47.27](ouro-crg/immediate.md#总暴露量-64k) | [51.09](inkling-crg/immediate.md#总暴露量-64k) | [48.83](inkling-crg/immediate.md#总暴露量-64k) | [49.22](inkling-crg/immediate.md#总暴露量-64k) |
| 128k | [50.98](ouro-crg/immediate.md#总暴露量-128k) | [50.47](ouro-crg/immediate.md#总暴露量-128k) | [50.23](ouro-crg/immediate.md#总暴露量-128k) | [52.03](inkling-crg/immediate.md#总暴露量-128k) | [50.27](inkling-crg/immediate.md#总暴露量-128k) | [50.59](inkling-crg/immediate.md#总暴露量-128k) |
| 256k | [55.20](ouro-crg/immediate.md#总暴露量-256k) | [55.00](ouro-crg/immediate.md#总暴露量-256k) | [54.88](ouro-crg/immediate.md#总暴露量-256k) | [52.89](inkling-crg/immediate.md#总暴露量-256k) | [50.16](inkling-crg/immediate.md#总暴露量-256k) | [49.88](inkling-crg/immediate.md#总暴露量-256k) |

### TRACE

MeetingBank 用 ROUGE-L，Py150 用编辑相似度，20Minuten 用 SARI，另外五项用准确率。均分 OP 取八项开发集原始得分的算术平均。

#### Ouro 在 TRACE 上的表现

![Ouro-1.4B Base × TRACE 的混合 LoRA 终点、串行 InfLoRA 即时与最终均分](../figures/ouro-trace/mean-inflora.png)

![Ouro-1.4B Base × TRACE 的 8 项任务各自的混合 LoRA 终点、串行 InfLoRA 即时与最终得分](../figures/ouro-trace/tasks-inflora.png)

[九档均分与分差](ouro-trace/README.md#串行-inflora) · [逐任务得分](ouro-trace/immediate.md) · [均分 PDF](../figures/ouro-trace/mean-inflora.pdf) · [均分 SVG](../figures/ouro-trace/mean-inflora.svg) · [分项 PDF](../figures/ouro-trace/tasks-inflora.pdf) · [分项 SVG](../figures/ouro-trace/tasks-inflora.svg)

#### Inkling 在 TRACE 上的表现

![Inkling 2 Mini Base × TRACE 的混合 LoRA 终点、串行 InfLoRA 即时与最终均分](../figures/inkling-trace/mean-inflora.png)

![Inkling 2 Mini Base × TRACE 的 8 项任务各自的混合 LoRA 终点、串行 InfLoRA 即时与最终得分](../figures/inkling-trace/tasks-inflora.png)

[九档均分与分差](inkling-trace/README.md#串行-inflora) · [逐任务得分](inkling-trace/immediate.md) · [均分 PDF](../figures/inkling-trace/mean-inflora.pdf) · [均分 SVG](../figures/inkling-trace/mean-inflora.svg) · [分项 PDF](../figures/inkling-trace/tasks-inflora.pdf) · [分项 SVG](../figures/inkling-trace/tasks-inflora.svg)

#### TRACE 均分表

| 总暴露量 | [Ouro](ouro-trace/README.md#串行-inflora) 混合 | Ouro 即时 | Ouro 最终 | [Inkling](inkling-trace/README.md#串行-inflora) 混合 | Inkling 即时 | Inkling 最终 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | [47.02](ouro-trace/immediate.md#总暴露量-1k) | [37.38](ouro-trace/immediate.md#总暴露量-1k) | [36.99](ouro-trace/immediate.md#总暴露量-1k) | [52.81](inkling-trace/immediate.md#总暴露量-1k) | [26.37](inkling-trace/immediate.md#总暴露量-1k) | [26.39](inkling-trace/immediate.md#总暴露量-1k) |
| 2k | [47.23](ouro-trace/immediate.md#总暴露量-2k) | [45.57](ouro-trace/immediate.md#总暴露量-2k) | [45.72](ouro-trace/immediate.md#总暴露量-2k) | [60.52](inkling-trace/immediate.md#总暴露量-2k) | [28.28](inkling-trace/immediate.md#总暴露量-2k) | [28.19](inkling-trace/immediate.md#总暴露量-2k) |
| 4k | [49.31](ouro-trace/immediate.md#总暴露量-4k) | [46.17](ouro-trace/immediate.md#总暴露量-4k) | [46.70](ouro-trace/immediate.md#总暴露量-4k) | [61.07](inkling-trace/immediate.md#总暴露量-4k) | [47.37](inkling-trace/immediate.md#总暴露量-4k) | [47.63](inkling-trace/immediate.md#总暴露量-4k) |
| 8k | [54.31](ouro-trace/immediate.md#总暴露量-8k) | [48.50](ouro-trace/immediate.md#总暴露量-8k) | [49.52](ouro-trace/immediate.md#总暴露量-8k) | [63.29](inkling-trace/immediate.md#总暴露量-8k) | [62.44](inkling-trace/immediate.md#总暴露量-8k) | [61.55](inkling-trace/immediate.md#总暴露量-8k) |
| 16k | [55.06](ouro-trace/immediate.md#总暴露量-16k) | [51.52](ouro-trace/immediate.md#总暴露量-16k) | [51.44](ouro-trace/immediate.md#总暴露量-16k) | [64.31](inkling-trace/immediate.md#总暴露量-16k) | [65.14](inkling-trace/immediate.md#总暴露量-16k) | [65.72](inkling-trace/immediate.md#总暴露量-16k) |
| 32k | [56.48](ouro-trace/immediate.md#总暴露量-32k) | [57.43](ouro-trace/immediate.md#总暴露量-32k) | [57.01](ouro-trace/immediate.md#总暴露量-32k) | [65.10](inkling-trace/immediate.md#总暴露量-32k) | [65.18](inkling-trace/immediate.md#总暴露量-32k) | [65.36](inkling-trace/immediate.md#总暴露量-32k) |
| 64k | [57.20](ouro-trace/immediate.md#总暴露量-64k) | [57.39](ouro-trace/immediate.md#总暴露量-64k) | [57.60](ouro-trace/immediate.md#总暴露量-64k) | [67.06](inkling-trace/immediate.md#总暴露量-64k) | [65.85](inkling-trace/immediate.md#总暴露量-64k) | [65.71](inkling-trace/immediate.md#总暴露量-64k) |
| 128k | [56.75](ouro-trace/immediate.md#总暴露量-128k) | [55.23](ouro-trace/immediate.md#总暴露量-128k) | [54.91](ouro-trace/immediate.md#总暴露量-128k) | [65.67](inkling-trace/immediate.md#总暴露量-128k) | [66.31](inkling-trace/immediate.md#总暴露量-128k) | [66.42](inkling-trace/immediate.md#总暴露量-128k) |
| 256k | [57.30](ouro-trace/immediate.md#总暴露量-256k) | [52.94](ouro-trace/immediate.md#总暴露量-256k) | [51.05](ouro-trace/immediate.md#总暴露量-256k) | [65.42](inkling-trace/immediate.md#总暴露量-256k) | [65.86](inkling-trace/immediate.md#总暴露量-256k) | [64.68](inkling-trace/immediate.md#总暴露量-256k) |

[全部未舍入均分](../tables/means.csv) · [数据说明与核验记录](../tables/README.md)

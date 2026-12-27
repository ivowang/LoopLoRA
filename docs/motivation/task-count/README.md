# 增加已训练任务数 · Ouro-1.4B Base × CRG

[动机实验](../README.md) · [固定十项，增加数据量](../exposure/ouro-crg/README.md) · [配对方案](../protocol.md)

选一档完整预算，沿曲线从 1 项读到 10 项。每增加一项，串行模型继续训练。混合 LoRA 对每个任务集合独立训练，只看过同样的前 k 项。纵轴是**当前阶段在前 k 项上的等权均分**。

例如 128k 档每项 12,800 次。到第 2 项时，三组都只学过前两项，各累计 25,600 次暴露。第 1 项的对照是单任务 LoRA，第 10 项与固定任务数实验共用终点。

| 十项预算 | 每项暴露 | 配对阶段 | 混合 vs 串行原始 LoRA | 混合 vs 串行 InfLoRA | 逐项得分 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [4k](ouro-crg/4k.md) | 400 | 10/10 | [普通 LoRA](ouro-crg/4k.md#串行原始-lora) | [InfLoRA](ouro-crg/4k.md#串行-inflora) | [阶段矩阵](ouro-crg/4k.md#逐任务矩阵) |
| [16k](ouro-crg/16k.md) | 1,600 | 10/10 | [普通 LoRA](ouro-crg/16k.md#串行原始-lora) | [InfLoRA](ouro-crg/16k.md#串行-inflora) | [阶段矩阵](ouro-crg/16k.md#逐任务矩阵) |
| [64k](ouro-crg/64k.md) | 6,400 | 10/10 | [普通 LoRA](ouro-crg/64k.md#串行原始-lora) | [InfLoRA](ouro-crg/64k.md#串行-inflora) | [阶段矩阵](ouro-crg/64k.md#逐任务矩阵) |
| [128k](ouro-crg/128k.md) | 12,800 | 10/10 | [普通 LoRA](ouro-crg/128k.md#串行原始-lora) | [InfLoRA](ouro-crg/128k.md#串行-inflora) | [阶段矩阵](ouro-crg/128k.md#逐任务矩阵) |
| [256k](ouro-crg/256k.md) | 25,600 | 10/10 | [普通 LoRA](ouro-crg/256k.md#串行原始-lora) | [InfLoRA](ouro-crg/256k.md#串行-inflora) | [阶段矩阵](ouro-crg/256k.md#逐任务矩阵) |

每档列出即时、当前和最终均分，以及逐任务阶段矩阵。[如何读前两项和最后两项](../notes/task-count.md)

## 4k、16k、64k

![4k、16k、64k 的已见任务均分](../figures/ouro-crg/prefix-extra.png)

[下载 PDF](../figures/ouro-crg/prefix-extra.pdf) · [下载 SVG](../figures/ouro-crg/prefix-extra.svg)

## 128k、256k

![128k、256k 的已见任务均分](../figures/ouro-crg/prefix.png)

[下载 PDF](../figures/ouro-crg/prefix.pdf) · [下载 SVG](../figures/ouro-crg/prefix.svg)

[配对均分与分解](../tables/ouro-crg/averages.csv) · [逐项分数](../tables/ouro-crg/tasks.csv) · [串行矩阵](../tables/ouro-crg/serial.csv) · [数据说明](../tables/README.md)

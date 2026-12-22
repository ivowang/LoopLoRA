# Inkling 2 Mini Base × CRG

原生 d=3，seed 101。按开发集逐任务等权计分。已核对 3/27 对不同终点。差值均为 InfLoRA 减混合 LoRA，单位为百分点，用原始分数相减后舍入。

[方案与任务顺序](../../../../docs/studies/inflora-scaling/README.md) · [原全任务混合对照](../../controls/inkling-crg.csv) · [均分和分解](averages.csv) · [逐项分数](tasks.csv) · [核验记录](../../evidence/inkling-crg/) · [完整轨迹的逐题回答](../../records/inkling-crg/)

## A　固定任务数

完整训练 10 项，已核对 3/9 档。横轴按样本暴露量翻倍。

| 暴露 | 步数 | 监督 token | 混合 LoRA | 串行 InfLoRA | 差值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1k | 60 | 17,384 | 20.39 | 14.22 | −6.17 |
| 2k | 120 | 34,943 | 22.89 | 21.91 | −0.98 |
| 4k | 250 | 70,547 | 32.27 | 31.48 | −0.78 |

![逐任务分数随总样本暴露量的变化](exposure.png)

[双图 PDF](exposure.pdf) · [混合 LoRA](mixed.png) · [串行 InfLoRA](inflora.png)

## B　增加已训练任务数

主比较采用前 k 项开发集的等权均分。每个 k 的混合模型只用这 k 项训练，完整序列预算与当前实际训练量分列。全部任务完成时的端点与 A 共用同一对模型。

### 完整序列 128k

已核对 0/10 个阶段。

### 完整序列 256k

已核对 0/10 个阶段。

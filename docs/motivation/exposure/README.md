# 固定任务集合，增加每项数据量

[动机实验](../README.md) · [改看增加任务数](../task-count/README.md) · [配对方案](../protocol.md)

每组的混合 LoRA 沿一条训练轨迹取九个检查点。每种串行方法在每档预算从同一底座独立训练，学完全部任务后与该档混合模型比较。

**即时**取各任务刚学完时的分数，**最终**取全部任务学完后在相同题目上的分数。混合 LoRA 取该档完整预算的全任务检查点。各任务等权，分数为百分制，分差用未舍入值计算，单位为百分点。

## 串行原始 LoRA

只在 **Ouro × CRG** 上比较同一套普通 LoRA 配方的两种数据顺序。[九档均分与分差](ouro-crg/README.md#串行原始-lora) · [即时与最终均分图](../figures/ouro-crg/means.png) · [逐任务得分](ouro-crg/immediate.md)

## 串行 InfLoRA

下表按基准分组。点击模型名查看分差与曲线，点击分数查看该档的逐项明细。

### CRG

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

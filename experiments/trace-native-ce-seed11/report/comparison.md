# TRACE and CRG with native-final supervision

TRACE reports OP and CRG reports macro pass@1. Changes are in percentage points.

Final Fisher uses only the native final readout. Multi-depth Fisher uses readouts 2–4 on Ouro and 2–3 on Inkling. Both differentiate through all calls up to each readout. Rank 32 is an additional capacity comparison. [Stage matrices](../../../docs/README.md#主结果与阶段矩阵)

## Final score

| Method | Ouro TRACE OP | Ouro CRG pass@1 | Inkling TRACE OP | Inkling CRG pass@1 |
| --- | --- | --- | --- | --- |
| LoRA | 42.09 | 26.775 | 22.89 | 30.625 |
| O-LoRA | 52.23 | 24.300 | 60.42 | 35.850 |
| SD-LoRA | 20.82 | 23.550 | 20.67 | 27.250 |
| InfLoRA | 56.03 | 43.600 | 64.24 | 47.925 |
| HiDe-Prompt | 49.99 | 25.950 | 52.63 | 33.800 |
| CODA-Prompt | 29.73 | 10.175 | 29.19 | 9.075 |
| Final Fisher（秩 8） | 56.85 | 44.725 | 65.88 | 47.800 |
| Multi-depth Fisher（秩 8） | 56.73 | 48.300 | 65.58 | 47.850 |
| Multi-depth Fisher（秩 32） | 57.91 | 50.000 | 66.50 | 48.575 |

## Immediate score

| Method | Ouro TRACE OP | Ouro CRG pass@1 | Inkling TRACE OP | Inkling CRG pass@1 |
| --- | --- | --- | --- | --- |
| LoRA | 57.80 | 45.500 | 65.32 | 48.275 |
| O-LoRA | 56.74 | 46.225 | 64.86 | 44.150 |
| SD-LoRA | 57.71 | 39.525 | 63.61 | 41.275 |
| InfLoRA | 56.06 | 43.925 | 64.00 | 48.050 |
| HiDe-Prompt | 50.72 | 26.850 | 57.57 | 34.950 |
| CODA-Prompt | 48.64 | 27.200 | 62.40 | 21.375 |
| Final Fisher（秩 8） | 57.86 | 45.875 | 66.14 | 47.850 |
| Multi-depth Fisher（秩 8） | 56.48 | 48.250 | 65.44 | 48.175 |
| Multi-depth Fisher（秩 32） | 58.30 | 50.250 | 66.34 | 48.325 |

## Acquisition

| Method | Ouro TRACE OP | Ouro CRG pass@1 | Inkling TRACE OP | Inkling CRG pass@1 |
| --- | --- | --- | --- | --- |
| LoRA | +34.27 | +39.400 | +39.19 | +37.900 |
| O-LoRA | +33.91 | +40.125 | +43.37 | +34.925 |
| SD-LoRA | +35.66 | +33.250 | +47.62 | +35.600 |
| InfLoRA | +40.28 | +35.975 | +47.22 | +39.275 |
| HiDe-Prompt | +29.57 | +26.850 | +30.15 | +27.225 |
| CODA-Prompt | +34.27 | +20.425 | +45.61 | +14.875 |
| Final Fisher（秩 8） | +33.55 | +37.450 | +48.50 | +38.850 |
| Multi-depth Fisher（秩 8） | +34.46 | +39.425 | +48.93 | +38.175 |
| Multi-depth Fisher（秩 32） | +36.20 | +41.825 | +49.13 | +38.500 |

## Backward transfer

| Method | Ouro TRACE OP | Ouro CRG pass@1 | Inkling TRACE OP | Inkling CRG pass@1 |
| --- | --- | --- | --- | --- |
| LoRA | -17.95 | -20.806 | -48.50 | -19.611 |
| O-LoRA | -5.15 | -24.361 | -5.08 | -9.222 |
| SD-LoRA | -42.16 | -17.750 | -49.08 | -15.583 |
| InfLoRA | -0.03 | -0.361 | +0.28 | -0.139 |
| HiDe-Prompt | -0.83 | -1.000 | -5.65 | -1.278 |
| CODA-Prompt | -21.62 | -18.917 | -37.96 | -13.667 |
| Final Fisher（秩 8） | -1.16 | -1.278 | -0.30 | -0.056 |
| Multi-depth Fisher（秩 8） | +0.29 | +0.056 | +0.16 | -0.361 |
| Multi-depth Fisher（秩 32） | -0.45 | -0.278 | +0.19 | +0.278 |

## Forward transfer

| Method | Ouro TRACE OP | Ouro CRG pass@1 | Inkling TRACE OP | Inkling CRG pass@1 |
| --- | --- | --- | --- | --- |
| LoRA | +15.61 | +6.778 | +17.92 | +11.528 |
| O-LoRA | +14.81 | +6.778 | +12.61 | +10.250 |
| SD-LoRA | +13.92 | +6.972 | +6.34 | +6.306 |
| InfLoRA | +6.76 | +8.833 | +7.23 | +9.750 |
| HiDe-Prompt | +12.89 | +0.000 | +19.39 | +8.583 |
| CODA-Prompt | +5.15 | +7.528 | +7.25 | +7.222 |
| Final Fisher（秩 8） | +16.51 | +9.361 | +8.22 | +10.000 |
| Multi-depth Fisher（秩 8） | +13.88 | +9.806 | +6.93 | +11.111 |
| Multi-depth Fisher（秩 32） | +13.98 | +9.361 | +7.71 | +10.917 |

## Effect of the Fisher readouts at rank 8

Each row subtracts the named configuration from Multi-depth Fisher at rank 8. The final gap equals the immediate gap plus (K − 1)/K times the BWT gap, where K is the number of tasks. Columns are rounded independently.

| Benchmark | Control | Final gap | Immediate gap | Later changes |
| --- | --- | --- | --- | --- |
| Ouro TRACE | No Fisher | +28.258 | -1.937 | +30.196 |
| Ouro TRACE | Final Fisher | -0.118 | -1.383 | +1.264 |
| Ouro TRACE | Fisher 2/4 | -1.545 | -1.622 | +0.076 |
| Ouro CRG | No Fisher | +19.125 | +1.700 | +17.425 |
| Ouro CRG | Final Fisher | +3.575 | +2.375 | +1.200 |
| Ouro CRG | Fisher 2/4 | -0.650 | -0.600 | -0.050 |
| Inkling TRACE | No Fisher | +28.082 | -0.692 | +28.774 |
| Inkling TRACE | Final Fisher | -0.304 | -0.699 | +0.396 |
| Inkling TRACE | Fisher 2 | +0.432 | -0.762 | +1.194 |
| Inkling CRG | No Fisher | +15.375 | +3.425 | +11.950 |
| Inkling CRG | Final Fisher | +0.050 | +0.325 | -0.275 |
| Inkling CRG | Fisher 2 | +0.925 | +0.850 | +0.075 |

## Peak trainable parameters

Maximum parameter count in the supervised optimizer across stages.

| Method | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | --- | --- | --- | --- |
| LoRA | 1,572,864 | 1,572,864 | 835,584 | 835,584 |
| O-LoRA | 1,572,864 | 1,572,864 | 835,584 | 835,584 |
| SD-LoRA | 1,572,872 | 1,572,874 | 835,592 | 835,594 |
| InfLoRA | 786,432 | 786,432 | 393,216 | 393,216 |
| HiDe-Prompt | 475,136 | 475,136 | 1,692,624 | 1,692,624 |
| CODA-Prompt | 835,584 | 696,320 | 940,032 | 783,360 |
| Final Fisher（秩 8） | 1,572,864 | 1,572,864 | 835,584 | 835,584 |
| Multi-depth Fisher（秩 8） | 1,572,864 | 1,572,864 | 835,584 | 835,584 |
| Multi-depth Fisher（秩 32） | 6,291,456 | 6,291,456 | 3,342,336 | 3,342,336 |

## Final adapter state in MiB

Tensor bytes for continued training after the last task, including retained history. The count excludes the backbone and file metadata. Each MiB is 2²⁰ bytes.

| Method | Ouro TRACE | Ouro CRG | Inkling TRACE | Inkling CRG |
| --- | --- | --- | --- | --- |
| LoRA | 6.00 | 6.00 | 3.19 | 3.19 |
| O-LoRA | 48.00 | 60.00 | 25.50 | 31.88 |
| SD-LoRA | 48.00 | 60.00 | 25.50 | 31.88 |
| InfLoRA | 108.38 | 233.06 | 55.10 | 106.42 |
| HiDe-Prompt | 43.28 | 10.98 | 59.28 | 17.73 |
| CODA-Prompt | 25.50 | 26.56 | 28.69 | 29.88 |
| Final Fisher（秩 8） | 120.00 | 150.00 | 66.00 | 82.50 |
| Multi-depth Fisher（秩 8） | 120.00 | 150.00 | 66.00 | 82.50 |
| Multi-depth Fisher（秩 32） | 264.00 | 330.00 | 142.50 | 178.12 |

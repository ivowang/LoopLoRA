# TRACE hard spectral LoopLoRA at rank 32

Ouro-1.4B, seed 11, both official eight-task orders, and vLLM 0.18.0. The fresh hard Fisher run allocates 32 descending singular components per task and projection, eight per round. This matches the rank-8 update that one static InfLoRA task contributes to one round. Rank-32 LoopLoRA has a larger trainable parameter budget. The hard rank-8 reference uses two components per round.

The two hard Fisher settings use the same CE weights, warm-up, ramp, amplitude learning rate, and Fisher calibration recipe. Final is the mean across all tasks at stage 8. Immediate is the mean at each task's training stage. Backward transfer (BWT) averages final minus immediate over the first seven tasks. Absolute scores are percentages and differences are percentage points.

Depth 2 and the depth-4 paired panel use the same sample IDs. The full depth-4 test uses all test examples. Frozen scores and gains over frozen use the reference recorded with each run.

[Order 1 score matrices](order1-matrices.md) · [Order 2 score matrices](order2-matrices.md)

## Adapter budget

| Order | Method | Trainable parameters per stage | Stage-8 adapter state bytes |
| --- | --- | ---: | ---: |
| 1 | Hard Fisher rank 32 | 6,292,992 | 503,402,496 |
| 1 | Hard Fisher rank 8 | 1,573,248 | 352,370,688 |
| 1 | Static InfLoRA | 786,432 | 116,916,224 |
| 2 | Hard Fisher rank 32 | 6,292,992 | 503,402,496 |
| 2 | Hard Fisher rank 8 | 1,573,248 | 352,370,688 |
| 2 | Static InfLoRA | 786,432 | 104,562,688 |

Adapter state includes each method's continual-learning tensors.

## Mean across both orders

| Evaluation | Method | Frozen | Final | Immediate | BWT |
| --- | --- | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | Hard Fisher rank 32 | 9.36 | 52.87 | 53.66 | -0.91 |
| Depth 2, paired panel | Hard Fisher rank 8 | 9.35 | 50.34 | 50.69 | -0.40 |
| Depth 2, paired panel | Static InfLoRA | 9.35 | 54.38 | 53.94 | 0.51 |
| Depth 4, full test | Hard Fisher rank 32 | 9.87 | 57.43 | 57.79 | -0.42 |
| Depth 4, full test | Hard Fisher rank 8 | 9.87 | 56.70 | 56.31 | 0.44 |
| Depth 4, full test | Static InfLoRA | 9.87 | 56.52 | 57.10 | -0.66 |
| Depth 4, paired panel | Hard Fisher rank 32 | 9.87 | 56.82 | 57.21 | -0.45 |
| Depth 4, paired panel | Hard Fisher rank 8 | 9.87 | 56.13 | 55.98 | 0.17 |
| Depth 4, paired panel | Static InfLoRA | 9.87 | 56.48 | 56.96 | -0.55 |

### Method differences

| Evaluation | Comparison | Δ final | Δ immediate | Δ BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Hard Fisher rank 32 − Hard Fisher rank 8 | +2.53 | +2.97 | -0.51 |
| Depth 2, paired panel | Hard Fisher rank 32 − Static InfLoRA | -1.51 | -0.27 | -1.41 |
| Depth 4, full test | Hard Fisher rank 32 − Hard Fisher rank 8 | +0.73 | +1.48 | -0.86 |
| Depth 4, full test | Hard Fisher rank 32 − Static InfLoRA | +0.91 | +0.69 | +0.24 |
| Depth 4, paired panel | Hard Fisher rank 32 − Hard Fisher rank 8 | +0.69 | +1.23 | -0.62 |
| Depth 4, paired panel | Hard Fisher rank 32 − Static InfLoRA | +0.34 | +0.25 | +0.10 |

### Depth 4 minus depth 2 on paired samples

| Method | Δ final | Δ immediate | Δ BWT | Δ final gain over frozen |
| --- | ---: | ---: | ---: | ---: |
| Hard Fisher rank 32 | +3.95 | +3.55 | +0.46 | +3.44 |
| Hard Fisher rank 8 | +5.78 | +5.29 | +0.57 | +5.26 |
| Static InfLoRA | +2.10 | +3.02 | -1.06 | +1.58 |

## Official order 1

| Evaluation | Method | Frozen | Final | Immediate | BWT |
| --- | --- | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | Hard Fisher rank 32 | 9.36 | 51.28 | 52.31 | -1.18 |
| Depth 2, paired panel | Hard Fisher rank 8 | 9.35 | 49.33 | 49.74 | -0.48 |
| Depth 2, paired panel | Static InfLoRA | 9.35 | 52.78 | 52.08 | 0.80 |
| Depth 4, full test | Hard Fisher rank 32 | 9.87 | 56.97 | 57.58 | -0.70 |
| Depth 4, full test | Hard Fisher rank 8 | 9.87 | 56.52 | 56.05 | 0.54 |
| Depth 4, full test | Static InfLoRA | 9.87 | 54.95 | 55.86 | -1.03 |
| Depth 4, paired panel | Hard Fisher rank 32 | 9.87 | 55.94 | 56.81 | -0.99 |
| Depth 4, paired panel | Hard Fisher rank 8 | 9.87 | 55.26 | 55.23 | 0.03 |
| Depth 4, paired panel | Static InfLoRA | 9.87 | 55.25 | 55.98 | -0.84 |

### Method differences

| Evaluation | Comparison | Δ final | Δ immediate | Δ BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Hard Fisher rank 32 − Hard Fisher rank 8 | +1.95 | +2.57 | -0.71 |
| Depth 2, paired panel | Hard Fisher rank 32 − Static InfLoRA | -1.50 | +0.24 | -1.98 |
| Depth 4, full test | Hard Fisher rank 32 − Hard Fisher rank 8 | +0.45 | +1.53 | -1.23 |
| Depth 4, full test | Hard Fisher rank 32 − Static InfLoRA | +2.02 | +1.72 | +0.34 |
| Depth 4, paired panel | Hard Fisher rank 32 − Hard Fisher rank 8 | +0.69 | +1.58 | -1.02 |
| Depth 4, paired panel | Hard Fisher rank 32 − Static InfLoRA | +0.70 | +0.83 | -0.16 |

### Depth 4 minus depth 2 on paired samples

| Method | Δ final | Δ immediate | Δ BWT | Δ final gain over frozen |
| --- | ---: | ---: | ---: | ---: |
| Hard Fisher rank 32 | +4.66 | +4.50 | +0.19 | +4.15 |
| Hard Fisher rank 8 | +5.93 | +5.49 | +0.50 | +5.41 |
| Static InfLoRA | +2.47 | +3.90 | -1.64 | +1.95 |

## Official order 2

| Evaluation | Method | Frozen | Final | Immediate | BWT |
| --- | --- | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | Hard Fisher rank 32 | 9.36 | 54.46 | 55.01 | -0.63 |
| Depth 2, paired panel | Hard Fisher rank 8 | 9.35 | 51.36 | 51.64 | -0.32 |
| Depth 2, paired panel | Static InfLoRA | 9.35 | 55.99 | 55.79 | 0.22 |
| Depth 4, full test | Hard Fisher rank 32 | 9.87 | 57.89 | 58.01 | -0.14 |
| Depth 4, full test | Hard Fisher rank 8 | 9.87 | 56.87 | 56.57 | 0.34 |
| Depth 4, full test | Static InfLoRA | 9.87 | 58.09 | 58.34 | -0.28 |
| Depth 4, paired panel | Hard Fisher rank 32 | 9.87 | 57.69 | 57.61 | 0.10 |
| Depth 4, paired panel | Hard Fisher rank 8 | 9.87 | 57.00 | 56.73 | 0.30 |
| Depth 4, paired panel | Static InfLoRA | 9.87 | 57.71 | 57.94 | -0.26 |

### Method differences

| Evaluation | Comparison | Δ final | Δ immediate | Δ BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Hard Fisher rank 32 − Hard Fisher rank 8 | +3.10 | +3.37 | -0.31 |
| Depth 2, paired panel | Hard Fisher rank 32 − Static InfLoRA | -1.52 | -0.78 | -0.85 |
| Depth 4, full test | Hard Fisher rank 32 − Hard Fisher rank 8 | +1.01 | +1.43 | -0.48 |
| Depth 4, full test | Hard Fisher rank 32 − Static InfLoRA | -0.21 | -0.33 | +0.14 |
| Depth 4, paired panel | Hard Fisher rank 32 − Hard Fisher rank 8 | +0.70 | +0.88 | -0.21 |
| Depth 4, paired panel | Hard Fisher rank 32 − Static InfLoRA | -0.02 | -0.33 | +0.35 |

### Depth 4 minus depth 2 on paired samples

| Method | Δ final | Δ immediate | Δ BWT | Δ final gain over frozen |
| --- | ---: | ---: | ---: | ---: |
| Hard Fisher rank 32 | +3.23 | +2.59 | +0.73 | +2.72 |
| Hard Fisher rank 8 | +5.64 | +5.09 | +0.63 | +5.11 |
| Static InfLoRA | +1.73 | +2.14 | -0.48 | +1.20 |

# TRACE joint-Fisher spectral routing

Ouro-1.4B, seed 11, both official eight-task orders, and vLLM 0.18.0. Learned component routing and scalar gain use rank 8, joint historical Fisher, the same training budget, and one frozen Ouro reference. At inference the hard Fisher reference uses two components per loop, while the two fresh arms can use all eight. The archived hard Fisher run uses a 5× amplitude learning-rate scale and a 10% ramp. The two fresh arms use a 2.5× scale and zero ramp. The static InfLoRA scores come from the archived vLLM replay.

Final is the eight-task mean at stage 8. Immediate is the mean after each task's own training stage. Backward transfer (BWT) averages final minus immediate scores over the first seven tasks. Scores are percentages and differences are percentage points. The paired panels use the same sample IDs at both depths.

## Mean across both orders

| Evaluation | Method | Final | Immediate | BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Learned component routing | 47.90 | 47.36 | 0.62 |
| Depth 2, paired panel | Scalar gain | 48.21 | 47.50 | 0.81 |
| Depth 2, paired panel | Archived hard Fisher | 50.34 | 50.69 | -0.40 |
| Depth 2, paired panel | Archived static InfLoRA | 54.38 | 53.94 | 0.51 |
| Depth 4, full test | Learned component routing | 55.41 | 56.18 | -0.87 |
| Depth 4, full test | Scalar gain | 55.63 | 55.92 | -0.33 |
| Depth 4, full test | Archived hard Fisher | 56.70 | 56.31 | 0.44 |
| Depth 4, full test | Archived static InfLoRA | 56.52 | 57.10 | -0.66 |
| Depth 4, paired panel | Learned component routing | 55.22 | 55.89 | -0.76 |
| Depth 4, paired panel | Scalar gain | 55.45 | 55.78 | -0.37 |
| Depth 4, paired panel | Archived hard Fisher | 56.13 | 55.98 | 0.17 |
| Depth 4, paired panel | Archived static InfLoRA | 56.48 | 56.96 | -0.55 |

### Depth 4 minus depth 2 on paired samples

| Method | Δ final | Δ immediate | Δ BWT | Δ final gain over frozen |
| --- | ---: | ---: | ---: | ---: |
| Learned component routing | +7.32 | +8.53 | -1.38 | +6.81 |
| Scalar gain | +7.24 | +8.28 | -1.19 | +6.73 |
| Archived hard Fisher | +5.78 | +5.29 | +0.57 | +5.26 |
| Archived static InfLoRA | +2.10 | +3.02 | -1.06 | +1.58 |

### Method differences

| Evaluation | Comparison | Δ final | Δ immediate | Δ BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Learned component routing − Scalar gain | -0.31 | -0.14 | -0.19 |
| Depth 2, paired panel | Learned component routing − Archived hard Fisher | -2.44 | -3.34 | +1.02 |
| Depth 2, paired panel | Scalar gain − Archived hard Fisher | -2.14 | -3.20 | +1.21 |
| Depth 2, paired panel | Learned component routing − Archived static InfLoRA | -6.48 | -6.58 | +0.11 |
| Depth 2, paired panel | Scalar gain − Archived static InfLoRA | -6.17 | -6.44 | +0.30 |
| Depth 4, full test | Learned component routing − Scalar gain | -0.21 | +0.26 | -0.54 |
| Depth 4, full test | Learned component routing − Archived hard Fisher | -1.28 | -0.13 | -1.31 |
| Depth 4, full test | Scalar gain − Archived hard Fisher | -1.07 | -0.39 | -0.77 |
| Depth 4, full test | Learned component routing − Archived static InfLoRA | -1.11 | -0.92 | -0.21 |
| Depth 4, full test | Scalar gain − Archived static InfLoRA | -0.89 | -1.18 | +0.33 |
| Depth 4, paired panel | Learned component routing − Scalar gain | -0.23 | +0.11 | -0.39 |
| Depth 4, paired panel | Learned component routing − Archived hard Fisher | -0.91 | -0.10 | -0.93 |
| Depth 4, paired panel | Scalar gain − Archived hard Fisher | -0.68 | -0.21 | -0.54 |
| Depth 4, paired panel | Learned component routing − Archived static InfLoRA | -1.26 | -1.07 | -0.22 |
| Depth 4, paired panel | Scalar gain − Archived static InfLoRA | -1.03 | -1.18 | +0.17 |

## Official order 1

| Evaluation | Method | Final | Immediate | BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Learned component routing | 46.70 | 46.86 | -0.19 |
| Depth 2, paired panel | Scalar gain | 47.08 | 46.04 | 1.20 |
| Depth 2, paired panel | Archived hard Fisher | 49.33 | 49.74 | -0.48 |
| Depth 2, paired panel | Archived static InfLoRA | 52.78 | 52.08 | 0.80 |
| Depth 4, full test | Learned component routing | 55.16 | 56.05 | -1.01 |
| Depth 4, full test | Scalar gain | 55.37 | 55.49 | -0.13 |
| Depth 4, full test | Archived hard Fisher | 56.52 | 56.05 | 0.54 |
| Depth 4, full test | Archived static InfLoRA | 54.95 | 55.86 | -1.03 |
| Depth 4, paired panel | Learned component routing | 55.10 | 55.85 | -0.85 |
| Depth 4, paired panel | Scalar gain | 55.04 | 55.10 | -0.06 |
| Depth 4, paired panel | Archived hard Fisher | 55.26 | 55.23 | 0.03 |
| Depth 4, paired panel | Archived static InfLoRA | 55.25 | 55.98 | -0.84 |

### Depth 4 minus depth 2 on paired samples

| Method | Δ final | Δ immediate | Δ BWT | Δ final gain over frozen |
| --- | ---: | ---: | ---: | ---: |
| Learned component routing | +8.40 | +8.99 | -0.67 | +7.89 |
| Scalar gain | +7.96 | +9.06 | -1.26 | +7.45 |
| Archived hard Fisher | +5.93 | +5.49 | +0.50 | +5.41 |
| Archived static InfLoRA | +2.47 | +3.90 | -1.64 | +1.95 |

### Method differences

| Evaluation | Comparison | Δ final | Δ immediate | Δ BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Learned component routing − Scalar gain | -0.39 | +0.82 | -1.38 |
| Depth 2, paired panel | Learned component routing − Archived hard Fisher | -2.63 | -2.88 | +0.29 |
| Depth 2, paired panel | Scalar gain − Archived hard Fisher | -2.24 | -3.71 | +1.67 |
| Depth 2, paired panel | Learned component routing − Archived static InfLoRA | -6.08 | -5.22 | -0.99 |
| Depth 2, paired panel | Scalar gain − Archived static InfLoRA | -5.69 | -6.04 | +0.40 |
| Depth 4, full test | Learned component routing − Scalar gain | -0.21 | +0.56 | -0.88 |
| Depth 4, full test | Learned component routing − Archived hard Fisher | -1.35 | -0.00 | -1.55 |
| Depth 4, full test | Scalar gain − Archived hard Fisher | -1.15 | -0.56 | -0.67 |
| Depth 4, full test | Learned component routing − Archived static InfLoRA | +0.21 | +0.19 | +0.03 |
| Depth 4, full test | Scalar gain − Archived static InfLoRA | +0.42 | -0.37 | +0.90 |
| Depth 4, paired panel | Learned component routing − Scalar gain | +0.06 | +0.75 | -0.79 |
| Depth 4, paired panel | Learned component routing − Archived hard Fisher | -0.16 | +0.61 | -0.88 |
| Depth 4, paired panel | Scalar gain − Archived hard Fisher | -0.22 | -0.14 | -0.09 |
| Depth 4, paired panel | Learned component routing − Archived static InfLoRA | -0.15 | -0.14 | -0.02 |
| Depth 4, paired panel | Scalar gain − Archived static InfLoRA | -0.21 | -0.89 | +0.78 |

## Official order 2

| Evaluation | Method | Final | Immediate | BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Learned component routing | 49.10 | 47.86 | 1.42 |
| Depth 2, paired panel | Scalar gain | 49.33 | 48.96 | 0.43 |
| Depth 2, paired panel | Archived hard Fisher | 51.36 | 51.64 | -0.32 |
| Depth 2, paired panel | Archived static InfLoRA | 55.99 | 55.79 | 0.22 |
| Depth 4, full test | Learned component routing | 55.67 | 56.31 | -0.74 |
| Depth 4, full test | Scalar gain | 55.89 | 56.35 | -0.53 |
| Depth 4, full test | Archived hard Fisher | 56.87 | 56.57 | 0.34 |
| Depth 4, full test | Archived static InfLoRA | 58.09 | 58.34 | -0.28 |
| Depth 4, paired panel | Learned component routing | 55.34 | 55.93 | -0.67 |
| Depth 4, paired panel | Scalar gain | 55.85 | 56.46 | -0.69 |
| Depth 4, paired panel | Archived hard Fisher | 57.00 | 56.73 | 0.30 |
| Depth 4, paired panel | Archived static InfLoRA | 57.71 | 57.94 | -0.26 |

### Depth 4 minus depth 2 on paired samples

| Method | Δ final | Δ immediate | Δ BWT | Δ final gain over frozen |
| --- | ---: | ---: | ---: | ---: |
| Learned component routing | +6.24 | +8.07 | -2.10 | +5.73 |
| Scalar gain | +6.52 | +7.50 | -1.12 | +6.02 |
| Archived hard Fisher | +5.64 | +5.09 | +0.63 | +5.11 |
| Archived static InfLoRA | +1.73 | +2.14 | -0.48 | +1.20 |

### Method differences

| Evaluation | Comparison | Δ final | Δ immediate | Δ BWT |
| --- | --- | ---: | ---: | ---: |
| Depth 2, paired panel | Learned component routing − Scalar gain | -0.23 | -1.10 | +1.00 |
| Depth 2, paired panel | Learned component routing − Archived hard Fisher | -2.26 | -3.79 | +1.75 |
| Depth 2, paired panel | Scalar gain − Archived hard Fisher | -2.03 | -2.69 | +0.75 |
| Depth 2, paired panel | Learned component routing − Archived static InfLoRA | -6.88 | -7.94 | +1.21 |
| Depth 2, paired panel | Scalar gain − Archived static InfLoRA | -6.65 | -6.84 | +0.21 |
| Depth 4, full test | Learned component routing − Scalar gain | -0.22 | -0.04 | -0.21 |
| Depth 4, full test | Learned component routing − Archived hard Fisher | -1.21 | -0.26 | -1.08 |
| Depth 4, full test | Scalar gain − Archived hard Fisher | -0.99 | -0.23 | -0.87 |
| Depth 4, full test | Learned component routing − Archived static InfLoRA | -2.43 | -2.03 | -0.45 |
| Depth 4, full test | Scalar gain − Archived static InfLoRA | -2.21 | -1.99 | -0.24 |
| Depth 4, paired panel | Learned component routing − Scalar gain | -0.52 | -0.53 | +0.01 |
| Depth 4, paired panel | Learned component routing − Archived hard Fisher | -1.66 | -0.80 | -0.98 |
| Depth 4, paired panel | Scalar gain − Archived hard Fisher | -1.14 | -0.27 | -0.99 |
| Depth 4, paired panel | Learned component routing − Archived static InfLoRA | -2.38 | -2.01 | -0.42 |
| Depth 4, paired panel | Scalar gain − Archived static InfLoRA | -1.86 | -1.48 | -0.43 |

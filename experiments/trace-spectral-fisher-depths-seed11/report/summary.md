# TRACE hard spectral Fisher readout depths

Frozen Ouro-1.4B, seed 11, both official eight-task orders, and one vLLM 0.18.0 protocol. Both trajectories use nominal rank 8, two components per band, and 1,573,248 trainable adapter parameters per stage. The treatment fits joint historical Fisher at readout depths 2, 3, and 4. The control replays the archived hard spectral checkpoints fit with Fisher at depths 2 and 4.

Every checkpoint is scored at depths 2, 3, and 4 on the same 7,794 held-out examples per depth. The JSON also provides scores on the locked 1,817-example panel.

Final is the task macro-average at stage 8. Immediate averages scores after each task's own training stage. Backward transfer (BWT) averages final minus immediate scores over the first seven tasks. Scores use percentages. Differences use percentage points.

## Mean across both orders

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 2 | Fisher (2, 3, 4) | 50.20 | 50.72 | -0.60 |
| 2 | Fisher (2, 4) replay | 50.32 | 50.73 | -0.47 |
| 3 | Fisher (2, 3, 4) | 51.24 | 49.71 | 1.75 |
| 3 | Fisher (2, 4) replay | 51.80 | 51.58 | 0.25 |
| 4 | Fisher (2, 3, 4) | 56.68 | 56.13 | 0.63 |
| 4 | Fisher (2, 4) replay | 56.63 | 56.15 | 0.54 |

### Fisher (2, 3, 4) minus Fisher (2, 4) replay

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 2 | -0.12 | -0.01 | -0.12 |
| 3 | -0.56 | -1.88 | +1.50 |
| 4 | +0.06 | -0.02 | +0.09 |

### Inference depth increments on the same full test samples

| Inference depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 3 − 2 | Fisher (2, 3, 4) | +1.04 | -1.02 | +2.35 | +0.57 |
| 3 − 2 | Fisher (2, 4) replay | +1.48 | +0.85 | +0.73 | +1.01 |
| 4 − 3 | Fisher (2, 3, 4) | +5.44 | +6.42 | -1.12 | +5.34 |
| 4 − 3 | Fisher (2, 4) replay | +4.82 | +4.57 | +0.29 | +4.72 |
| 4 − 2 | Fisher (2, 3, 4) | +6.48 | +5.41 | +1.23 | +5.91 |
| 4 − 2 | Fisher (2, 4) replay | +6.31 | +5.42 | +1.02 | +5.73 |

## Official order 1

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 2 | Fisher (2, 3, 4) | 50.04 | 51.04 | -1.13 |
| 2 | Fisher (2, 4) replay | 49.60 | 50.22 | -0.71 |
| 3 | Fisher (2, 3, 4) | 51.75 | 48.98 | 3.17 |
| 3 | Fisher (2, 4) replay | 50.42 | 50.60 | -0.21 |
| 4 | Fisher (2, 3, 4) | 56.52 | 56.13 | 0.45 |
| 4 | Fisher (2, 4) replay | 56.46 | 55.94 | 0.60 |

### Fisher (2, 3, 4) minus Fisher (2, 4) replay

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 2 | +0.44 | +0.81 | -0.42 |
| 3 | +1.34 | -1.62 | +3.37 |
| 4 | +0.06 | +0.19 | -0.15 |

### Inference depth increments on the same full test samples

| Inference depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 3 − 2 | Fisher (2, 3, 4) | +1.71 | -2.06 | +4.30 | +1.24 |
| 3 − 2 | Fisher (2, 4) replay | +0.82 | +0.37 | +0.51 | +0.34 |
| 4 − 3 | Fisher (2, 3, 4) | +4.77 | +7.15 | -2.72 | +4.67 |
| 4 − 3 | Fisher (2, 4) replay | +6.04 | +5.34 | +0.80 | +5.94 |
| 4 − 2 | Fisher (2, 3, 4) | +6.48 | +5.09 | +1.59 | +5.90 |
| 4 − 2 | Fisher (2, 4) replay | +6.86 | +5.71 | +1.31 | +6.28 |

## Official order 2

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 2 | Fisher (2, 3, 4) | 50.36 | 50.41 | -0.06 |
| 2 | Fisher (2, 4) replay | 51.04 | 51.25 | -0.24 |
| 3 | Fisher (2, 3, 4) | 50.73 | 50.43 | 0.34 |
| 3 | Fisher (2, 4) replay | 53.19 | 52.57 | 0.71 |
| 4 | Fisher (2, 3, 4) | 56.84 | 56.13 | 0.82 |
| 4 | Fisher (2, 4) replay | 56.79 | 56.36 | 0.49 |

### Fisher (2, 3, 4) minus Fisher (2, 4) replay

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 2 | -0.68 | -0.84 | +0.18 |
| 3 | -2.46 | -2.14 | -0.37 |
| 4 | +0.05 | -0.24 | +0.33 |

### Inference depth increments on the same full test samples

| Inference depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 3 − 2 | Fisher (2, 3, 4) | +0.37 | +0.02 | +0.40 | -0.10 |
| 3 − 2 | Fisher (2, 4) replay | +2.15 | +1.32 | +0.94 | +1.68 |
| 4 − 3 | Fisher (2, 3, 4) | +6.12 | +5.70 | +0.48 | +6.01 |
| 4 − 3 | Fisher (2, 4) replay | +3.60 | +3.79 | -0.22 | +3.50 |
| 4 − 2 | Fisher (2, 3, 4) | +6.48 | +5.72 | +0.87 | +5.91 |
| 4 − 2 | Fisher (2, 4) replay | +5.76 | +5.12 | +0.73 | +5.18 |

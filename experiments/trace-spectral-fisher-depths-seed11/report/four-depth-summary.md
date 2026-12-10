# TRACE hard spectral Fisher at inference depths 1–4

Frozen Ouro-1.4B, seed 11, both official TRACE task orders, and vLLM 0.18.0. The treatment fits Fisher jointly at depths 2, 3, and 4. The control replays the archived checkpoints fit at depths 2 and 4. Both use nominal rank 8. Inference depth 1 replays the same 32 stage checkpoints with the same evaluator and test samples.

Each stage and the frozen model use all 7,794 test examples at every inference depth. Final is the eight-task macro-average at stage 8. Immediate averages each task’s score just after its training stage. Backward transfer (BWT) averages final minus immediate scores for the first seven tasks. Scores are percentages and differences are percentage points.

## Official TRACE scores

### Mean across both orders

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 1 | Fisher (2, 3, 4) | 28.87 | 28.28 | 0.67 |
| 1 | Fisher (2, 4) replay | 28.63 | 27.65 | 1.12 |
| 2 | Fisher (2, 3, 4) | 50.20 | 50.72 | -0.60 |
| 2 | Fisher (2, 4) replay | 50.32 | 50.73 | -0.47 |
| 3 | Fisher (2, 3, 4) | 51.24 | 49.71 | 1.75 |
| 3 | Fisher (2, 4) replay | 51.80 | 51.58 | 0.25 |
| 4 | Fisher (2, 3, 4) | 56.68 | 56.13 | 0.63 |
| 4 | Fisher (2, 4) replay | 56.63 | 56.15 | 0.54 |

#### Fisher (2, 3, 4) minus Fisher (2, 4) replay

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 1 | +0.23 | +0.62 | -0.45 |
| 2 | -0.12 | -0.01 | -0.12 |
| 3 | -0.56 | -1.88 | +1.50 |
| 4 | +0.06 | -0.02 | +0.09 |

#### Inference depth increments

| Depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 2 − 1 | Fisher (2, 3, 4) | +21.33 | +22.44 | -1.27 | +20.29 |
| 2 − 1 | Fisher (2, 4) replay | +21.69 | +23.08 | -1.60 | +20.64 |
| 3 − 2 | Fisher (2, 3, 4) | +1.04 | -1.02 | +2.35 | +0.57 |
| 3 − 2 | Fisher (2, 4) replay | +1.48 | +0.85 | +0.73 | +1.01 |
| 4 − 3 | Fisher (2, 3, 4) | +5.44 | +6.42 | -1.12 | +5.34 |
| 4 − 3 | Fisher (2, 4) replay | +4.82 | +4.57 | +0.29 | +4.72 |
| 3 − 1 | Fisher (2, 3, 4) | +22.37 | +21.43 | +1.08 | +20.85 |
| 3 − 1 | Fisher (2, 4) replay | +23.17 | +23.93 | -0.87 | +21.65 |
| 4 − 2 | Fisher (2, 3, 4) | +6.48 | +5.41 | +1.23 | +5.91 |
| 4 − 2 | Fisher (2, 4) replay | +6.31 | +5.42 | +1.02 | +5.73 |
| 4 − 1 | Fisher (2, 3, 4) | +27.82 | +27.85 | -0.04 | +26.19 |
| 4 − 1 | Fisher (2, 4) replay | +27.99 | +28.50 | -0.58 | +26.37 |

### Official order 1

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 1 | Fisher (2, 3, 4) | 27.46 | 26.97 | 0.56 |
| 1 | Fisher (2, 4) replay | 28.43 | 26.61 | 2.08 |
| 2 | Fisher (2, 3, 4) | 50.04 | 51.04 | -1.13 |
| 2 | Fisher (2, 4) replay | 49.60 | 50.22 | -0.71 |
| 3 | Fisher (2, 3, 4) | 51.75 | 48.98 | 3.17 |
| 3 | Fisher (2, 4) replay | 50.42 | 50.60 | -0.21 |
| 4 | Fisher (2, 3, 4) | 56.52 | 56.13 | 0.45 |
| 4 | Fisher (2, 4) replay | 56.46 | 55.94 | 0.60 |

#### Fisher (2, 3, 4) minus Fisher (2, 4) replay

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 1 | -0.97 | +0.36 | -1.52 |
| 2 | +0.44 | +0.81 | -0.42 |
| 3 | +1.34 | -1.62 | +3.37 |
| 4 | +0.06 | +0.19 | -0.15 |

#### Inference depth increments

| Depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 2 − 1 | Fisher (2, 3, 4) | +22.58 | +24.07 | -1.70 | +21.53 |
| 2 − 1 | Fisher (2, 4) replay | +21.17 | +23.61 | -2.79 | +20.12 |
| 3 − 2 | Fisher (2, 3, 4) | +1.71 | -2.06 | +4.30 | +1.24 |
| 3 − 2 | Fisher (2, 4) replay | +0.82 | +0.37 | +0.51 | +0.34 |
| 4 − 3 | Fisher (2, 3, 4) | +4.77 | +7.15 | -2.72 | +4.67 |
| 4 − 3 | Fisher (2, 4) replay | +6.04 | +5.34 | +0.80 | +5.94 |
| 3 − 1 | Fisher (2, 3, 4) | +24.29 | +22.01 | +2.61 | +22.77 |
| 3 − 1 | Fisher (2, 4) replay | +21.99 | +23.99 | -2.28 | +20.47 |
| 4 − 2 | Fisher (2, 3, 4) | +6.48 | +5.09 | +1.59 | +5.90 |
| 4 − 2 | Fisher (2, 4) replay | +6.86 | +5.71 | +1.31 | +6.28 |
| 4 − 1 | Fisher (2, 3, 4) | +29.06 | +29.16 | -0.11 | +27.44 |
| 4 − 1 | Fisher (2, 4) replay | +28.03 | +29.33 | -1.48 | +26.41 |

### Official order 2

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 1 | Fisher (2, 3, 4) | 30.27 | 29.58 | 0.79 |
| 1 | Fisher (2, 4) replay | 28.84 | 28.70 | 0.16 |
| 2 | Fisher (2, 3, 4) | 50.36 | 50.41 | -0.06 |
| 2 | Fisher (2, 4) replay | 51.04 | 51.25 | -0.24 |
| 3 | Fisher (2, 3, 4) | 50.73 | 50.43 | 0.34 |
| 3 | Fisher (2, 4) replay | 53.19 | 52.57 | 0.71 |
| 4 | Fisher (2, 3, 4) | 56.84 | 56.13 | 0.82 |
| 4 | Fisher (2, 4) replay | 56.79 | 56.36 | 0.49 |

#### Fisher (2, 3, 4) minus Fisher (2, 4) replay

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 1 | +1.43 | +0.89 | +0.62 |
| 2 | -0.68 | -0.84 | +0.18 |
| 3 | -2.46 | -2.14 | -0.37 |
| 4 | +0.05 | -0.24 | +0.33 |

#### Inference depth increments

| Depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 2 − 1 | Fisher (2, 3, 4) | +20.09 | +20.82 | -0.84 | +19.04 |
| 2 − 1 | Fisher (2, 4) replay | +22.20 | +22.55 | -0.40 | +21.15 |
| 3 − 2 | Fisher (2, 3, 4) | +0.37 | +0.02 | +0.40 | -0.10 |
| 3 − 2 | Fisher (2, 4) replay | +2.15 | +1.32 | +0.94 | +1.68 |
| 4 − 3 | Fisher (2, 3, 4) | +6.12 | +5.70 | +0.48 | +6.01 |
| 4 − 3 | Fisher (2, 4) replay | +3.60 | +3.79 | -0.22 | +3.50 |
| 3 − 1 | Fisher (2, 3, 4) | +20.45 | +20.85 | -0.45 | +18.93 |
| 3 − 1 | Fisher (2, 4) replay | +24.35 | +23.87 | +0.54 | +22.83 |
| 4 − 2 | Fisher (2, 3, 4) | +6.48 | +5.72 | +0.87 | +5.91 |
| 4 − 2 | Fisher (2, 4) replay | +5.76 | +5.12 | +0.73 | +5.18 |
| 4 − 1 | Fisher (2, 3, 4) | +26.57 | +26.54 | +0.03 | +24.95 |
| 4 − 1 | Fisher (2, 4) replay | +27.95 | +27.67 | +0.33 | +26.33 |

## Pass@1 on the five TRACE accuracy tasks

The pinned evaluator greedily generates one answer per example. Each task’s pass@1 is the fraction of its examples whose answer satisfies the task’s accuracy rule. The five tasks contain 4,902 examples per depth. ScienceQA compares the first answer character. The other four accuracy tasks compare the scored answer string. Macro weights tasks equally and micro weights examples equally. MeetingBank uses ROUGE-L, Py150 uses edit similarity, and 20Minuten uses SARI in the official eight-task score. [TRACE Table 4](https://arxiv.org/pdf/2310.06762#page=16)

The JSON includes exact correct counts, denominators, and sample ID digests for every stage and depth.

### Frozen model

| Inference depth | C-STANCE | FOMC | ScienceQA | NumGLUE-cm | NumGLUE-ds | Macro | Micro | Official eight-task score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 8.28 |
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 9.32 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 9.80 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 9.90 |

### After stage 8

| Official order | Method | Inference depth | C-STANCE | FOMC | ScienceQA | NumGLUE-cm | NumGLUE-ds | Macro | Micro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Fisher (2, 3, 4) | 1 | 36.60 | 25.81 | 46.90 | 13.58 | 13.85 | 27.35 | 37.82 |
| 1 | Fisher (2, 3, 4) | 2 | 44.50 | 64.11 | 65.75 | 35.80 | 51.38 | 52.31 | 55.47 |
| 1 | Fisher (2, 3, 4) | 3 | 40.90 | 57.06 | 75.10 | 46.91 | 56.00 | 55.19 | 57.59 |
| 1 | Fisher (2, 3, 4) | 4 | 50.05 | 69.76 | 76.35 | 50.62 | 56.00 | 60.56 | 63.18 |
| 1 | Fisher (2, 4) replay | 1 | 35.50 | 30.04 | 52.20 | 13.58 | 22.77 | 30.82 | 40.55 |
| 1 | Fisher (2, 4) replay | 2 | 45.40 | 63.10 | 65.60 | 34.57 | 48.62 | 51.46 | 55.47 |
| 1 | Fisher (2, 4) replay | 3 | 40.80 | 53.23 | 76.00 | 43.21 | 55.08 | 53.66 | 57.41 |
| 1 | Fisher (2, 4) replay | 4 | 50.35 | 68.35 | 77.80 | 50.62 | 55.08 | 60.44 | 63.69 |
| 2 | Fisher (2, 3, 4) | 1 | 33.25 | 49.40 | 47.90 | 16.05 | 23.38 | 34.00 | 39.92 |
| 2 | Fisher (2, 3, 4) | 2 | 43.75 | 60.69 | 68.60 | 40.74 | 49.54 | 52.66 | 55.94 |
| 2 | Fisher (2, 3, 4) | 3 | 45.10 | 39.72 | 76.25 | 56.79 | 52.62 | 54.09 | 57.96 |
| 2 | Fisher (2, 3, 4) | 4 | 47.75 | 65.93 | 77.85 | 59.26 | 53.85 | 60.93 | 62.46 |
| 2 | Fisher (2, 4) replay | 1 | 33.25 | 49.40 | 49.80 | 14.81 | 18.15 | 33.08 | 40.33 |
| 2 | Fisher (2, 4) replay | 2 | 47.15 | 62.90 | 68.50 | 40.74 | 48.31 | 53.52 | 57.43 |
| 2 | Fisher (2, 4) replay | 3 | 47.10 | 58.27 | 75.95 | 55.56 | 53.54 | 58.08 | 60.57 |
| 2 | Fisher (2, 4) replay | 4 | 48.00 | 67.74 | 76.70 | 56.79 | 54.46 | 60.74 | 62.28 |

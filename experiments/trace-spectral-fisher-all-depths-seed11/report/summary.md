# TRACE hard spectral Fisher and static InfLoRA at inference depths 1–4

Both official TRACE task orders use frozen Ouro-1.4B, seed 11, and vLLM 0.18.0. Hard spectral Fisher trains from the frozen model and jointly calibrates Fisher at depths 1 through 4. Static InfLoRA replays the original archived checkpoints. Each uses rank 8 per task and projection. The Spectral Fisher and InfLoRA stages use 1,573,248 and 786,432 trainable parameters, respectively.

Every checkpoint and the frozen model use the same 7,794 test examples at each depth. The JSON retains the 1,817-example nested panel.

Final averages the eight task scores at stage 8. Immediate averages each task’s score just after its own training stage. Backward transfer (BWT) averages final minus immediate scores for the first seven tasks. Scores use percentages. Differences use percentage points.

## Official TRACE scores

### Mean across both orders

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 27.48 | 27.20 | 0.32 |
| 1 | Static InfLoRA (replay) | 38.08 | 38.14 | -0.07 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 50.20 | 50.54 | -0.38 |
| 2 | Static InfLoRA (replay) | 54.45 | 54.39 | 0.08 |
| 3 | Hard spectral Fisher (1, 2, 3, 4) | 51.36 | 50.71 | 0.74 |
| 3 | Static InfLoRA (replay) | 56.60 | 56.77 | -0.19 |
| 4 | Hard spectral Fisher (1, 2, 3, 4) | 56.05 | 56.34 | -0.33 |
| 4 | Static InfLoRA (replay) | 56.54 | 57.07 | -0.61 |

#### Hard spectral Fisher minus static InfLoRA

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 1 | -10.61 | -10.95 | +0.39 |
| 2 | -4.25 | -3.85 | -0.46 |
| 3 | -5.24 | -6.06 | +0.93 |
| 4 | -0.49 | -0.73 | +0.28 |

#### Inference depth increments on the same test samples

| Depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 2 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +22.73 | +23.34 | -0.70 | +21.63 |
| 2 − 1 | Static InfLoRA (replay) | +16.37 | +16.24 | +0.15 | +15.27 |
| 3 − 2 | Hard spectral Fisher (1, 2, 3, 4) | +1.16 | +0.17 | +1.13 | +0.68 |
| 3 − 2 | Static InfLoRA (replay) | +2.15 | +2.38 | -0.27 | +1.67 |
| 4 − 3 | Hard spectral Fisher (1, 2, 3, 4) | +4.69 | +5.63 | -1.07 | +4.63 |
| 4 − 3 | Static InfLoRA (replay) | -0.07 | +0.30 | -0.42 | -0.12 |
| 3 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +23.89 | +23.51 | +0.43 | +22.31 |
| 3 − 1 | Static InfLoRA (replay) | +18.52 | +18.63 | -0.12 | +16.94 |
| 4 − 2 | Hard spectral Fisher (1, 2, 3, 4) | +5.85 | +5.80 | +0.05 | +5.30 |
| 4 − 2 | Static InfLoRA (replay) | +2.08 | +2.69 | -0.69 | +1.54 |
| 4 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +28.57 | +29.14 | -0.65 | +26.93 |
| 4 − 1 | Static InfLoRA (replay) | +18.46 | +18.93 | -0.54 | +16.82 |

### Official order 1

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 28.02 | 27.66 | 0.41 |
| 1 | Static InfLoRA (replay) | 36.40 | 36.48 | -0.09 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 50.10 | 50.39 | -0.34 |
| 2 | Static InfLoRA (replay) | 52.51 | 52.26 | 0.29 |
| 3 | Hard spectral Fisher (1, 2, 3, 4) | 50.59 | 48.93 | 1.90 |
| 3 | Static InfLoRA (replay) | 55.28 | 55.75 | -0.54 |
| 4 | Hard spectral Fisher (1, 2, 3, 4) | 55.77 | 56.43 | -0.75 |
| 4 | Static InfLoRA (replay) | 54.87 | 55.62 | -0.86 |

#### Hard spectral Fisher minus static InfLoRA

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 1 | -8.38 | -8.82 | +0.50 |
| 2 | -2.41 | -1.86 | -0.63 |
| 3 | -4.68 | -6.81 | +2.43 |
| 4 | +0.90 | +0.81 | +0.11 |

#### Inference depth increments on the same test samples

| Depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 2 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +22.08 | +22.73 | -0.74 | +20.98 |
| 2 − 1 | Static InfLoRA (replay) | +16.11 | +15.78 | +0.38 | +15.01 |
| 3 − 2 | Hard spectral Fisher (1, 2, 3, 4) | +0.50 | -1.46 | +2.23 | +0.01 |
| 3 − 2 | Static InfLoRA (replay) | +2.77 | +3.49 | -0.83 | +2.28 |
| 4 − 3 | Hard spectral Fisher (1, 2, 3, 4) | +5.18 | +7.50 | -2.65 | +5.12 |
| 4 − 3 | Static InfLoRA (replay) | -0.41 | -0.12 | -0.32 | -0.47 |
| 3 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +22.57 | +21.27 | +1.49 | +20.99 |
| 3 − 1 | Static InfLoRA (replay) | +18.88 | +19.27 | -0.45 | +17.30 |
| 4 − 2 | Hard spectral Fisher (1, 2, 3, 4) | +5.67 | +6.04 | -0.42 | +5.13 |
| 4 − 2 | Static InfLoRA (replay) | +2.36 | +3.37 | -1.15 | +1.82 |
| 4 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +27.75 | +28.77 | -1.16 | +26.11 |
| 4 − 1 | Static InfLoRA (replay) | +18.47 | +19.14 | -0.77 | +16.83 |

### Official order 2

| Inference depth | Method | Final | Immediate | BWT |
| --- | --- | --- | --- | --- |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 26.93 | 26.73 | 0.23 |
| 1 | Static InfLoRA (replay) | 39.77 | 39.81 | -0.05 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 50.31 | 50.68 | -0.43 |
| 2 | Static InfLoRA (replay) | 56.40 | 56.52 | -0.14 |
| 3 | Hard spectral Fisher (1, 2, 3, 4) | 52.13 | 52.49 | -0.41 |
| 3 | Static InfLoRA (replay) | 57.93 | 57.79 | 0.16 |
| 4 | Hard spectral Fisher (1, 2, 3, 4) | 56.33 | 56.25 | 0.09 |
| 4 | Static InfLoRA (replay) | 58.21 | 58.52 | -0.36 |

#### Hard spectral Fisher minus static InfLoRA

| Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- |
| 1 | -12.84 | -13.08 | +0.28 |
| 2 | -6.09 | -5.84 | -0.29 |
| 3 | -5.80 | -5.30 | -0.57 |
| 4 | -1.88 | -2.27 | +0.45 |

#### Inference depth increments on the same test samples

| Depth change | Method | Δ Final | Δ Immediate | Δ BWT | Δ final gain over frozen |
| --- | --- | --- | --- | --- | --- |
| 2 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +23.37 | +23.95 | -0.66 | +22.28 |
| 2 − 1 | Static InfLoRA (replay) | +16.63 | +16.71 | -0.09 | +15.53 |
| 3 − 2 | Hard spectral Fisher (1, 2, 3, 4) | +1.82 | +1.81 | +0.02 | +1.34 |
| 3 − 2 | Static InfLoRA (replay) | +1.53 | +1.27 | +0.30 | +1.05 |
| 4 − 3 | Hard spectral Fisher (1, 2, 3, 4) | +4.20 | +3.76 | +0.50 | +4.14 |
| 4 − 3 | Static InfLoRA (replay) | +0.28 | +0.73 | -0.52 | +0.22 |
| 3 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +25.20 | +25.76 | -0.64 | +23.62 |
| 3 − 1 | Static InfLoRA (replay) | +18.17 | +17.98 | +0.21 | +16.58 |
| 4 − 2 | Hard spectral Fisher (1, 2, 3, 4) | +6.02 | +5.57 | +0.52 | +5.48 |
| 4 − 2 | Static InfLoRA (replay) | +1.81 | +2.00 | -0.22 | +1.27 |
| 4 − 1 | Hard spectral Fisher (1, 2, 3, 4) | +29.40 | +29.52 | -0.14 | +27.76 |
| 4 − 1 | Static InfLoRA (replay) | +18.44 | +18.71 | -0.31 | +16.80 |

## Pass@1 on the five TRACE accuracy tasks

The evaluator greedily generates one answer for each of the 4,902 examples. ScienceQA compares the first answer character. The other four accuracy tasks compare the scored answer string. Macro weights tasks equally and micro weights examples equally. The official eight-task score also includes ROUGE-L for MeetingBank, edit similarity for Py150, and SARI for 20Minuten.

The JSON includes correct counts, denominators, and sample ID digests for every stage and depth.

### Frozen model

| Inference depth | C-STANCE | FOMC | ScienceQA | NumGLUE-cm | NumGLUE-ds | Macro | Micro | Correct / total | Official eight-task score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 4,902 | 8.23 |
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 4,902 | 9.33 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 4,902 | 9.81 |
| 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 / 4,902 | 9.87 |

### After stage 8

| Official order | Method | Inference depth | C-STANCE | FOMC | ScienceQA | NumGLUE-cm | NumGLUE-ds | Macro | Micro | Correct / total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 1 | 34.40 | 32.06 | 50.65 | 9.88 | 16.31 | 28.66 | 39.19 | 1,921 / 4,902 |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 2 | 45.40 | 63.51 | 66.65 | 35.80 | 49.23 | 52.12 | 56.00 | 2,745 / 4,902 |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 3 | 40.40 | 53.23 | 76.55 | 44.44 | 54.77 | 53.88 | 57.47 | 2,817 / 4,902 |
| 1 | Hard spectral Fisher (1, 2, 3, 4) | 4 | 49.50 | 68.15 | 78.10 | 44.44 | 55.69 | 59.18 | 63.38 | 3,107 / 4,902 |
| 1 | Static InfLoRA (replay) | 1 | 39.50 | 49.40 | 53.25 | 7.41 | 28.00 | 35.51 | 44.82 | 2,197 / 4,902 |
| 1 | Static InfLoRA (replay) | 2 | 41.90 | 68.15 | 70.15 | 44.44 | 53.23 | 55.57 | 56.87 | 2,788 / 4,902 |
| 1 | Static InfLoRA (replay) | 3 | 43.35 | 66.33 | 75.05 | 54.32 | 55.08 | 58.83 | 59.57 | 2,920 / 4,902 |
| 1 | Static InfLoRA (replay) | 4 | 43.55 | 65.32 | 75.25 | 53.09 | 54.77 | 58.40 | 59.59 | 2,921 / 4,902 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 1 | 33.25 | 49.40 | 46.80 | 14.81 | 11.08 | 31.07 | 38.64 | 1,894 / 4,902 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 2 | 47.75 | 62.30 | 67.80 | 38.27 | 46.46 | 52.52 | 57.16 | 2,802 / 4,902 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 3 | 43.35 | 56.25 | 75.65 | 53.09 | 52.31 | 56.13 | 58.59 | 2,872 / 4,902 |
| 2 | Hard spectral Fisher (1, 2, 3, 4) | 4 | 47.30 | 66.13 | 76.90 | 56.79 | 54.46 | 60.32 | 61.91 | 3,035 / 4,902 |
| 2 | Static InfLoRA (replay) | 1 | 34.70 | 47.38 | 58.65 | 34.57 | 41.23 | 43.31 | 46.19 | 2,264 / 4,902 |
| 2 | Static InfLoRA (replay) | 2 | 47.95 | 69.56 | 75.80 | 58.02 | 56.31 | 61.53 | 62.22 | 3,050 / 4,902 |
| 2 | Static InfLoRA (replay) | 3 | 50.05 | 68.75 | 77.80 | 61.73 | 56.00 | 62.87 | 63.85 | 3,130 / 4,902 |
| 2 | Static InfLoRA (replay) | 4 | 49.25 | 69.96 | 78.50 | 60.49 | 56.31 | 62.90 | 63.93 | 3,134 / 4,902 |

## Difference from the archived Fisher (2, 3, 4) run

These descriptive differences compare the new Fisher run against the completed three-calibration-depth run at matched inference depths and on the same test examples.

| Official order | Inference depth | Δ Final | Δ Immediate | Δ BWT |
| --- | --- | --- | --- | --- |
| 1 | 1 | +0.56 | +0.69 | -0.15 |
| 1 | 2 | +0.06 | -0.64 | +0.80 |
| 1 | 3 | -1.16 | -0.05 | -1.27 |
| 1 | 4 | -0.75 | +0.30 | -1.20 |
| 2 | 1 | -3.34 | -2.86 | -0.55 |
| 2 | 2 | -0.05 | +0.27 | -0.37 |
| 2 | 3 | +1.40 | +2.06 | -0.75 |
| 2 | 4 | -0.52 | +0.12 | -0.73 |

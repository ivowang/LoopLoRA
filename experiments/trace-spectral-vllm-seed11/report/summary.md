# TRACE main reproduction on vLLM

Ouro-1.4B, seed 11, both official eight-task orders, and a shared frozen reference on vLLM 0.18.0. The main comparison uses freshly trained hard-spectral LoopLoRA with joint historical Fisher and replays the archived InfLoRA, LoRA, O-LoRA, and SD-LoRA checkpoints.

Final, frozen, and immediate scores are percentages. Acquisition, backward transfer (BWT), forward transfer (FWT), and all differences are in percentage points. The paired views use identical prompts at depths 2 and 4.

The replay and historical Transformers runs evaluate the same archived checkpoints on matched sample IDs. These score differences reflect the change in evaluation environment. Changed-cell counts and maximum absolute differences cover the trained stages available in both runs.

## Official order 1

### Main comparison on vLLM

| Evaluation | Method | Final | Frozen | Immediate | Acquisition | BWT | FWT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | LoopLoRA (fresh) | 49.33 | 9.35 | 49.74 | 29.70 | -0.48 | 12.22 |
| Depth 2, paired panel | InfLoRA | 52.78 | 9.35 | 52.08 | 39.24 | 0.80 | 3.99 |
| Depth 2, paired panel | LoRA | 38.16 | 9.35 | 54.04 | 34.00 | -18.15 | 12.22 |
| Depth 2, paired panel | O-LoRA | 47.17 | 9.35 | 52.56 | 35.54 | -6.17 | 8.77 |
| Depth 2, paired panel | SD-LoRA | 19.87 | 9.35 | 48.54 | 34.08 | -32.76 | 5.84 |
| Depth 4, full test | LoopLoRA (fresh) | 56.52 | 9.87 | 56.05 | 31.79 | 0.54 | 16.45 |
| Depth 4, full test | InfLoRA | 54.95 | 9.87 | 55.86 | 42.34 | -1.03 | 4.17 |
| Depth 4, full test | LoRA | 38.82 | 9.87 | 57.93 | 37.32 | -21.83 | 12.28 |
| Depth 4, full test | O-LoRA | 51.17 | 9.87 | 56.51 | 36.30 | -6.10 | 11.82 |
| Depth 4, full test | SD-LoRA | 22.50 | 9.87 | 56.71 | 36.46 | -39.09 | 11.86 |
| Depth 4, paired panel | LoopLoRA (fresh) | 55.26 | 9.87 | 55.23 | 31.23 | 0.03 | 16.16 |
| Depth 4, paired panel | InfLoRA | 55.25 | 9.87 | 55.98 | 42.62 | -0.84 | 3.99 |
| Depth 4, paired panel | LoRA | 38.48 | 9.87 | 57.94 | 37.66 | -22.24 | 11.90 |
| Depth 4, paired panel | O-LoRA | 50.89 | 9.87 | 56.43 | 36.44 | -6.34 | 11.57 |
| Depth 4, paired panel | SD-LoRA | 21.63 | 9.87 | 56.65 | 36.64 | -40.02 | 11.59 |

### Fresh LoopLoRA minus archived LoopLoRA on vLLM

| Evaluation | Replay final | Δ final | Δ frozen | Δ immediate | Δ acquisition | Δ bwt | Δ fwt | Changed cells | Max absolute Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | 49.78 | -0.46 | +0.00 | -0.58 | -0.20 | +0.15 | -0.44 | 53 / 64 | 3.12 |
| Depth 4, full test | 56.32 | +0.19 | +0.00 | -0.30 | -0.08 | +0.56 | -0.24 | 50 / 64 | 3.70 |
| Depth 4, paired panel | 55.93 | -0.67 | +0.00 | -0.99 | -1.02 | +0.36 | +0.04 | 48 / 64 | 5.08 |

### Archived checkpoint replay on vLLM minus historical Transformers

| Evaluation | Method | Historical final | Δ final | Δ frozen | Δ immediate | Δ acquisition | Δ bwt | Δ fwt | Changed cells | Max absolute Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | LoopLoRA | 49.96 | -0.18 | +0.02 | +0.26 | +0.31 | -0.49 | -0.08 | 36 / 43 | 2.47 |
| Depth 2, paired panel | InfLoRA | 52.65 | +0.13 | +0.02 | -0.07 | -0.00 | +0.22 | -0.10 | 35 / 43 | 1.56 |
| Depth 2, paired panel | LoRA | 38.53 | -0.38 | +0.02 | -0.00 | -0.04 | -0.43 | +0.02 | 33 / 43 | 2.34 |
| Depth 2, paired panel | O-LoRA | 47.16 | +0.01 | +0.02 | +0.08 | +0.25 | -0.09 | -0.21 | 36 / 43 | 1.95 |
| Depth 2, paired panel | SD-LoRA | 19.83 | +0.04 | +0.02 | +0.33 | +0.28 | -0.33 | +0.03 | 30 / 43 | 2.47 |
| Depth 4, full test | LoopLoRA | 56.26 | +0.07 | -0.02 | -0.16 | -0.19 | +0.26 | +0.05 | 17 / 22 | 1.23 |
| Depth 4, full test | InfLoRA | 55.10 | -0.15 | -0.02 | +0.05 | +0.00 | -0.22 | +0.08 | 19 / 22 | 1.23 |
| Depth 4, full test | LoRA | 39.05 | -0.23 | -0.02 | +0.16 | +0.17 | -0.44 | +0.00 | 19 / 22 | 1.61 |
| Depth 4, full test | O-LoRA | 51.23 | -0.06 | -0.02 | -0.12 | +0.00 | +0.06 | -0.11 | 19 / 22 | 1.23 |
| Depth 4, full test | SD-LoRA | 22.72 | -0.22 | -0.02 | +0.11 | -0.00 | -0.37 | +0.15 | 15 / 22 | 1.80 |
| Depth 4, paired panel | LoopLoRA | 55.69 | +0.24 | +0.03 | -0.39 | -0.44 | +0.72 | +0.02 | 18 / 22 | 1.56 |
| Depth 4, paired panel | InfLoRA | 55.16 | +0.09 | +0.03 | +0.12 | +0.04 | -0.04 | +0.06 | 16 / 22 | 1.23 |
| Depth 4, paired panel | LoRA | 38.61 | -0.13 | +0.03 | +0.32 | +0.25 | -0.51 | +0.03 | 17 / 22 | 1.56 |
| Depth 4, paired panel | O-LoRA | 50.94 | -0.06 | +0.03 | -0.13 | -0.12 | +0.08 | -0.04 | 18 / 22 | 1.17 |
| Depth 4, paired panel | SD-LoRA | 21.89 | -0.26 | +0.03 | +0.16 | +0.12 | -0.48 | +0.01 | 14 / 22 | 1.95 |

## Official order 2

### Main comparison on vLLM

| Evaluation | Method | Final | Frozen | Immediate | Acquisition | BWT | FWT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | LoopLoRA (fresh) | 51.36 | 9.35 | 51.64 | 25.11 | -0.32 | 19.64 |
| Depth 2, paired panel | InfLoRA | 55.99 | 9.35 | 55.79 | 30.16 | 0.22 | 18.61 |
| Depth 2, paired panel | LoRA | 28.93 | 9.35 | 55.61 | 28.35 | -30.50 | 20.47 |
| Depth 2, paired panel | O-LoRA | 35.03 | 9.35 | 53.98 | 26.63 | -21.65 | 20.57 |
| Depth 2, paired panel | SD-LoRA | 20.78 | 9.35 | 53.25 | 31.13 | -37.10 | 14.59 |
| Depth 4, full test | LoopLoRA (fresh) | 56.87 | 9.87 | 56.57 | 26.54 | 0.34 | 23.05 |
| Depth 4, full test | InfLoRA | 58.09 | 9.87 | 58.34 | 27.95 | -0.28 | 23.45 |
| Depth 4, full test | LoRA | 31.83 | 9.87 | 59.23 | 24.72 | -31.32 | 28.16 |
| Depth 4, full test | O-LoRA | 36.14 | 9.87 | 58.70 | 25.96 | -25.78 | 26.14 |
| Depth 4, full test | SD-LoRA | 22.47 | 9.87 | 57.55 | 28.24 | -40.10 | 22.22 |
| Depth 4, paired panel | LoopLoRA (fresh) | 57.00 | 9.87 | 56.73 | 27.47 | 0.30 | 22.16 |
| Depth 4, paired panel | InfLoRA | 57.71 | 9.87 | 57.94 | 28.32 | -0.26 | 22.57 |
| Depth 4, paired panel | LoRA | 32.05 | 9.87 | 59.42 | 25.18 | -31.28 | 27.85 |
| Depth 4, paired panel | O-LoRA | 35.80 | 9.87 | 58.63 | 26.20 | -26.08 | 25.77 |
| Depth 4, paired panel | SD-LoRA | 22.09 | 9.87 | 57.28 | 28.04 | -40.23 | 22.14 |

### Fresh LoopLoRA minus archived LoopLoRA on vLLM

| Evaluation | Replay final | Δ final | Δ frozen | Δ immediate | Δ acquisition | Δ bwt | Δ fwt | Changed cells | Max absolute Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | 51.54 | -0.18 | +0.00 | +0.17 | +0.02 | -0.40 | +0.16 | 51 / 64 | 3.91 |
| Depth 4, full test | 56.80 | +0.08 | +0.00 | +0.31 | +0.11 | -0.27 | +0.23 | 53 / 64 | 2.47 |
| Depth 4, paired panel | 56.98 | +0.01 | +0.00 | +0.41 | +0.34 | -0.45 | +0.08 | 53 / 64 | 2.47 |

### Archived checkpoint replay on vLLM minus historical Transformers

| Evaluation | Method | Historical final | Δ final | Δ frozen | Δ immediate | Δ acquisition | Δ bwt | Δ fwt | Changed cells | Max absolute Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 2, paired panel | LoopLoRA | 51.68 | -0.14 | +0.02 | +0.15 | +0.41 | -0.33 | -0.32 | 33 / 43 | 1.56 |
| Depth 2, paired panel | InfLoRA | 55.79 | +0.19 | +0.02 | -0.05 | -0.05 | +0.28 | -0.03 | 30 / 43 | 1.23 |
| Depth 2, paired panel | LoRA | 29.41 | -0.48 | +0.02 | +0.01 | +0.22 | -0.56 | -0.27 | 36 / 43 | 2.73 |
| Depth 2, paired panel | O-LoRA | 34.85 | +0.19 | +0.02 | -0.10 | +0.04 | +0.32 | -0.18 | 30 / 43 | 2.47 |
| Depth 2, paired panel | SD-LoRA | 20.70 | +0.08 | +0.02 | -0.04 | +0.04 | +0.14 | -0.12 | 30 / 43 | 4.94 |
| Depth 4, full test | LoopLoRA | 56.75 | +0.05 | -0.02 | -0.07 | -0.09 | +0.13 | +0.05 | 17 / 22 | 0.62 |
| Depth 4, full test | InfLoRA | 58.13 | -0.04 | -0.02 | +0.20 | +0.19 | -0.27 | +0.04 | 21 / 22 | 1.23 |
| Depth 4, full test | LoRA | 31.93 | -0.10 | -0.02 | +0.18 | +0.19 | -0.32 | +0.01 | 17 / 22 | 0.62 |
| Depth 4, full test | O-LoRA | 36.15 | -0.01 | -0.02 | +0.01 | +0.04 | -0.02 | -0.01 | 15 / 22 | 0.81 |
| Depth 4, full test | SD-LoRA | 22.41 | +0.05 | -0.02 | +0.03 | -0.01 | +0.03 | +0.07 | 14 / 22 | 0.75 |
| Depth 4, paired panel | LoopLoRA | 57.05 | -0.07 | +0.03 | -0.22 | -0.35 | +0.18 | +0.11 | 16 / 22 | 1.95 |
| Depth 4, paired panel | InfLoRA | 57.63 | +0.09 | +0.03 | +0.25 | +0.21 | -0.19 | +0.01 | 19 / 22 | 1.23 |
| Depth 4, paired panel | LoRA | 32.07 | -0.02 | +0.03 | +0.24 | +0.39 | -0.30 | -0.20 | 16 / 22 | 1.17 |
| Depth 4, paired panel | O-LoRA | 35.91 | -0.11 | +0.03 | +0.01 | -0.01 | -0.14 | -0.01 | 14 / 22 | 1.17 |
| Depth 4, paired panel | SD-LoRA | 21.96 | +0.13 | +0.03 | +0.22 | +0.08 | -0.10 | +0.12 | 14 / 22 | 1.56 |

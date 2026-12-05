# TRACE 上的谱分段与 InfLoRA，种子 11

**Held-out benchmark**

Data uses the trace manifest `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531`.

Scores are on a 0–100 scale. Differences are in points. Brackets show paired 95% Student t intervals across seeds when at least two pairs are available.

## ouro · order1 · training depth 4 · evaluation depth 2

Panel evaluation on the test split uses 81–256 records per task. Frozen macro score 9.32.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 52.65 | 52.15 | 0.58 | 0.50 | 39.24 | -2.00 | 1.37 |
| `looplora_spectral` | 11 | 49.96 | 50.07 | -0.13 | -0.11 | 29.59 | -5.22 | 0.92 |
| `spectral_inflora` | 11 | 47.76 | 47.23 | 0.60 | 0.52 | 27.18 | -5.97 | 0.64 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora` − `inflora` | 11 | — | -4.89 | +0.02 | -12.06 | -3.97 |
| `spectral_inflora` − `looplora_spectral` | 11 | — | -2.20 | +0.73 | -2.41 | -0.75 |

## ouro · order1 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 55.10 | 55.81 | -0.81 | -0.71 | 42.34 | 0.00 | 0.00 |
| `looplora_spectral` | 11 | 56.26 | 56.51 | -0.28 | -0.25 | 32.06 | 0.00 | 0.00 |
| `spectral_inflora` | 11 | 54.05 | 54.23 | -0.20 | -0.18 | 29.69 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora` − `inflora` | 11 | — | -1.05 | +0.61 | -12.65 | +0.00 |
| `spectral_inflora` − `looplora_spectral` | 11 | — | -2.21 | +0.08 | -2.37 | +0.00 |

## ouro · order2 · training depth 4 · evaluation depth 2

Panel evaluation on the test split uses 81–256 records per task. Frozen macro score 9.32.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 55.79 | 55.85 | -0.06 | -0.05 | 30.22 | -1.32 | 0.01 |
| `looplora_spectral` | 11 | 51.68 | 51.32 | 0.41 | 0.36 | 24.68 | -4.86 | -0.17 |
| `spectral_inflora` | 11 | 52.52 | 52.53 | -0.01 | -0.01 | 28.47 | -3.96 | 0.68 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora` − `inflora` | 11 | — | -3.27 | +0.05 | -1.75 | -2.64 |
| `spectral_inflora` − `looplora_spectral` | 11 | — | +0.84 | -0.42 | +3.79 | +0.90 |

## ouro · order2 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 58.13 | 58.14 | -0.01 | -0.01 | 27.77 | 0.00 | 0.00 |
| `looplora_spectral` | 11 | 56.75 | 56.33 | 0.48 | 0.42 | 26.51 | 0.00 | 0.00 |
| `spectral_inflora` | 11 | 57.43 | 57.57 | -0.16 | -0.14 | 28.27 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora` − `inflora` | 11 | — | -0.69 | -0.14 | +0.51 | +0.00 |
| `spectral_inflora` − `looplora_spectral` | 11 | — | +0.69 | -0.64 | +1.76 | +0.00 |

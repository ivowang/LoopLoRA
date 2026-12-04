# Ouro-1.4B · TRACE order 1 · seed 11

**Held-out benchmark**

Data uses the trace manifest `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531`.

Scores are on a 0–100 scale. Differences are in points. Brackets show paired 95% Student t intervals across seeds when at least two pairs are available.

## ouro · order1 · training depth 4 · evaluation depth 2

Panel evaluation on the test split uses 81–256 records per task. Frozen macro score 9.32.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 52.65 | 52.15 | 0.58 | 0.50 | 39.24 | -2.00 | 1.37 |
| `looplora_spectral` | 11 | 49.96 | 50.07 | -0.13 | -0.11 | 29.59 | -5.22 | 0.92 |
| `lora` | 11 | 38.53 | 54.04 | -17.72 | -15.50 | 34.04 | 0.44 | 4.01 |
| `o_lora` | 11 | 47.16 | 52.48 | -6.08 | -5.32 | 35.30 | -3.27 | 0.34 |
| `sd_lora` | 11 | 19.83 | 48.21 | -32.43 | -28.37 | 33.79 | -1.54 | 7.11 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` − `lora` | 11 | — | +11.42 | +17.59 | -4.45 | -5.66 |
| `looplora_spectral` − `o_lora` | 11 | — | +2.80 | +5.95 | -5.70 | -1.95 |
| `looplora_spectral` − `inflora` | 11 | — | -2.69 | -0.71 | -9.65 | -3.22 |
| `looplora_spectral` − `sd_lora` | 11 | — | +30.12 | +32.30 | -4.20 | -3.68 |

## ouro · order1 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 55.10 | 55.81 | -0.81 | -0.71 | 42.34 | 0.00 | 0.00 |
| `looplora_spectral` | 11 | 56.26 | 56.51 | -0.28 | -0.25 | 32.06 | 0.00 | 0.00 |
| `lora` | 11 | 39.05 | 57.77 | -21.40 | -18.72 | 37.14 | 0.00 | 0.00 |
| `o_lora` | 11 | 51.23 | 56.63 | -6.17 | -5.40 | 36.30 | 0.00 | 0.00 |
| `sd_lora` | 11 | 22.72 | 56.60 | -38.72 | -33.88 | 36.46 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` − `lora` | 11 | — | +17.21 | +21.11 | -5.08 | +0.00 |
| `looplora_spectral` − `o_lora` | 11 | — | +5.03 | +5.88 | -4.24 | +0.00 |
| `looplora_spectral` − `inflora` | 11 | — | +1.16 | +0.53 | -10.28 | +0.00 |
| `looplora_spectral` − `sd_lora` | 11 | — | +33.54 | +38.44 | -4.40 | +0.00 |

# Ouro-1.4B · TRACE order 2 · seed 11

**Held-out benchmark**

Data uses the trace manifest `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531`.

Scores are on a 0–100 scale. Differences are in points. Brackets show paired 95% Student t intervals across seeds when at least two pairs are available.

## ouro · order2 · training depth 4 · evaluation depth 2

Panel evaluation on the test split uses 81–256 records per task. Frozen macro score 9.32.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 55.79 | 55.85 | -0.06 | -0.05 | 30.22 | -1.32 | 0.01 |
| `looplora_spectral` | 11 | 51.68 | 51.32 | 0.41 | 0.36 | 24.68 | -4.86 | -0.17 |
| `lora` | 11 | 29.41 | 55.60 | -29.94 | -26.19 | 28.13 | -2.15 | 1.05 |
| `o_lora` | 11 | 34.85 | 54.07 | -21.97 | -19.23 | 26.59 | -0.55 | 3.97 |
| `sd_lora` | 11 | 20.70 | 53.29 | -37.24 | -32.59 | 31.09 | -0.74 | 2.88 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` − `lora` | 11 | — | +22.27 | +30.34 | -3.45 | -2.71 |
| `looplora_spectral` − `o_lora` | 11 | — | +16.83 | +22.38 | -1.91 | -4.30 |
| `looplora_spectral` − `inflora` | 11 | — | -4.12 | +0.47 | -5.54 | -3.54 |
| `looplora_spectral` − `sd_lora` | 11 | — | +30.98 | +37.65 | -6.42 | -4.11 |

## ouro · order2 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 58.13 | 58.14 | -0.01 | -0.01 | 27.77 | 0.00 | 0.00 |
| `looplora_spectral` | 11 | 56.75 | 56.33 | 0.48 | 0.42 | 26.51 | 0.00 | 0.00 |
| `lora` | 11 | 31.93 | 59.05 | -31.00 | -27.13 | 24.53 | 0.00 | 0.00 |
| `o_lora` | 11 | 36.15 | 58.69 | -25.76 | -22.54 | 25.92 | 0.00 | 0.00 |
| `sd_lora` | 11 | 22.41 | 57.52 | -40.12 | -35.11 | 28.25 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` − `lora` | 11 | — | +24.82 | +31.48 | +1.98 | +0.00 |
| `looplora_spectral` − `o_lora` | 11 | — | +20.59 | +26.24 | +0.59 | +0.00 |
| `looplora_spectral` − `inflora` | 11 | — | -1.38 | +0.49 | -1.25 | +0.00 |
| `looplora_spectral` − `sd_lora` | 11 | — | +34.33 | +40.60 | -1.74 | +0.00 |

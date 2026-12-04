# Spectral LoopLoRA and SD-LoRA on TRACE

**Held-out benchmark**

Data uses the trace manifest `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531`.

Scores are on a 0–100 scale. Differences are in points. Brackets show paired 95% Student t intervals across seeds when at least two pairs are available.

## ouro · order1 · training depth 4 · evaluation depth 2

Panel evaluation on the test split uses 81–256 records per task. Frozen macro score 9.32.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` | 11 | 49.96 | 50.07 | -0.13 | -0.11 | 29.59 | -5.22 | 0.92 |
| `sd_lora` | 11 | 19.83 | 48.21 | -32.43 | -28.37 | 33.79 | -1.54 | 7.11 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` − `sd_lora` | 11 | — | +30.12 | +32.30 | -4.20 | -3.68 |

## ouro · order1 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` | 11 | 56.26 | 56.51 | -0.28 | -0.25 | 32.06 | 0.00 | 0.00 |
| `sd_lora` | 11 | 22.72 | 56.60 | -38.72 | -33.88 | 36.46 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora_spectral` − `sd_lora` | 11 | — | +33.54 | +38.44 | -4.40 | +0.00 |

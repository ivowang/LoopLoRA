# LoopLoRA pilot development results

**Pilot development**

Data uses the pilot manifest `3c00b99db7ca11ad363abfca65abac6e0a922e7c2a9db3b436f58bdcc31b8720`.

Scores are on a 0–100 scale. Differences are in points. Brackets show paired 95% Student t intervals across seeds when at least two pairs are available.

## ouro · forward · training depth 4 · evaluation depth 2

Primary evaluation on the dev split uses 256 records per task. Frozen macro score 0.00.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `looplora` | 11 | 6.25 | 6.25 | 0.00 | 0.00 | 6.25 | -64.65 | -0.39 |
| `seq_dropout` | 11 | 30.27 | 8.98 | 42.58 | 21.29 | 8.98 | -41.99 | 39.84 |
| `static_fisher` | 11 | 6.05 | 6.05 | 0.00 | 0.00 | 6.05 | -64.45 | 0.00 |
| `uniform` | 11 | 7.03 | 7.03 | 0.00 | 0.00 | 7.03 | -64.45 | -0.39 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora` − `seq_dropout` | 11 | — | -24.02 | -42.58 | -2.73 | -22.66 |
| `looplora` − `static_fisher` | 11 | — | +0.20 | +0.00 | +0.20 | -0.20 |
| `looplora` − `uniform` | 11 | — | -0.78 | +0.00 | -0.78 | -0.20 |

## ouro · forward · training depth 4 · evaluation depth 4

Primary evaluation on the dev split uses 256 records per task. Frozen macro score 0.00.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `looplora` | 11 | 70.90 | 70.70 | 0.39 | 0.20 | 69.92 | 0.00 | 0.00 |
| `seq_dropout` | 11 | 72.27 | 70.90 | 2.73 | 1.37 | 70.90 | 0.00 | 0.00 |
| `static_fisher` | 11 | 70.51 | 70.51 | 0.00 | 0.00 | 69.73 | 0.00 | 0.00 |
| `uniform` | 11 | 71.48 | 71.29 | 0.39 | 0.20 | 70.51 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `looplora` − `seq_dropout` | 11 | — | -1.37 | -2.34 | -0.98 | +0.00 |
| `looplora` − `static_fisher` | 11 | — | +0.39 | +0.39 | +0.20 | +0.00 |
| `looplora` − `uniform` | 11 | — | -0.59 | +0.00 | -0.59 | +0.00 |

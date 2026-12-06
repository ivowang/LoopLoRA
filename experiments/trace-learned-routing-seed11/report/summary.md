# Learned spectral routing on TRACE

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
| `spectral_inflora_gain` | 11 | 48.52 | 48.25 | 0.31 | 0.27 | 29.93 | -5.72 | -0.09 |
| `spectral_inflora_learned` | 11 | 48.43 | 47.97 | 0.53 | 0.46 | 29.34 | -6.05 | 0.49 |
| `spectral_inflora_shared` | 11 | 48.18 | 47.94 | 0.28 | 0.25 | 28.88 | -6.17 | 0.71 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora_learned` − `spectral_inflora_shared` | 11 | — | +0.25 | +0.25 | +0.45 | +0.11 |
| `spectral_inflora_learned` − `spectral_inflora_gain` | 11 | — | -0.09 | +0.22 | -0.59 | -0.33 |
| `spectral_inflora_learned` − `inflora` | 11 | — | -4.22 | -0.05 | -9.91 | -4.06 |

## ouro · order1 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 55.10 | 55.81 | -0.81 | -0.71 | 42.34 | 0.00 | 0.00 |
| `looplora_spectral` | 11 | 56.26 | 56.51 | -0.28 | -0.25 | 32.06 | 0.00 | 0.00 |
| `spectral_inflora` | 11 | 54.05 | 54.23 | -0.20 | -0.18 | 29.69 | 0.00 | 0.00 |
| `spectral_inflora_gain` | 11 | 55.17 | 54.66 | 0.59 | 0.51 | 34.49 | 0.00 | 0.00 |
| `spectral_inflora_learned` | 11 | 55.53 | 55.39 | 0.15 | 0.13 | 34.15 | 0.00 | 0.00 |
| `spectral_inflora_shared` | 11 | 54.88 | 55.21 | -0.38 | -0.33 | 33.28 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora_learned` − `spectral_inflora_shared` | 11 | — | +0.64 | +0.53 | +0.87 | +0.00 |
| `spectral_inflora_learned` − `spectral_inflora_gain` | 11 | — | +0.36 | -0.44 | -0.35 | +0.00 |
| `spectral_inflora_learned` − `inflora` | 11 | — | +0.43 | +0.96 | -8.19 | +0.00 |

## ouro · order2 · training depth 4 · evaluation depth 2

Panel evaluation on the test split uses 81–256 records per task. Frozen macro score 9.32.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 55.79 | 55.85 | -0.06 | -0.05 | 30.22 | -1.32 | 0.01 |
| `looplora_spectral` | 11 | 51.68 | 51.32 | 0.41 | 0.36 | 24.68 | -4.86 | -0.17 |
| `spectral_inflora` | 11 | 52.52 | 52.53 | -0.01 | -0.01 | 28.47 | -3.96 | 0.68 |
| `spectral_inflora_gain` | 11 | 53.75 | 53.37 | 0.44 | 0.39 | 26.36 | -3.21 | 0.53 |
| `spectral_inflora_learned` | 11 | 53.33 | 52.74 | 0.68 | 0.60 | 25.57 | -3.55 | 0.64 |
| `spectral_inflora_shared` | 11 | 52.09 | 52.13 | -0.04 | -0.04 | 25.00 | -4.20 | 0.20 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora_learned` − `spectral_inflora_shared` | 11 | — | +1.24 | +0.72 | +0.57 | +0.65 |
| `spectral_inflora_learned` − `spectral_inflora_gain` | 11 | — | -0.42 | +0.24 | -0.79 | -0.34 |
| `spectral_inflora_learned` − `inflora` | 11 | — | -2.46 | +0.74 | -4.64 | -2.24 |

## ouro · order2 · training depth 4 · evaluation depth 4

Primary evaluation on the test split uses 81–2000 records per task. Frozen macro score 9.89.

| Method | Seeds | Final | Immediate | BWT | TRACE BWT | Acquisition | Depth gain | BWT shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `inflora` | 11 | 58.13 | 58.14 | -0.01 | -0.01 | 27.77 | 0.00 | 0.00 |
| `looplora_spectral` | 11 | 56.75 | 56.33 | 0.48 | 0.42 | 26.51 | 0.00 | 0.00 |
| `spectral_inflora` | 11 | 57.43 | 57.57 | -0.16 | -0.14 | 28.27 | 0.00 | 0.00 |
| `spectral_inflora_gain` | 11 | 58.02 | 58.12 | -0.12 | -0.11 | 24.73 | 0.00 | 0.00 |
| `spectral_inflora_learned` | 11 | 57.69 | 57.70 | -0.02 | -0.02 | 24.25 | 0.00 | 0.00 |
| `spectral_inflora_shared` | 11 | 57.26 | 57.67 | -0.48 | -0.42 | 24.09 | 0.00 | 0.00 |

| Comparison | Paired seeds | Missing by method | Δ final | Δ BWT | Δ acquisition | Δ depth gain |
| --- | --- | --- | --- | --- | --- | --- |
| `spectral_inflora_learned` − `spectral_inflora_shared` | 11 | — | +0.43 | +0.46 | +0.16 | +0.00 |
| `spectral_inflora_learned` − `spectral_inflora_gain` | 11 | — | -0.33 | +0.10 | -0.48 | +0.00 |
| `spectral_inflora_learned` − `inflora` | 11 | — | -0.44 | -0.01 | -3.51 | +0.00 |

## Final four-loop minus two-loop score on paired samples

| Order | Routing | Task | Difference in points |
| --- | --- | --- | ---: |
| order1 | shared | C-STANCE | +4.30 |
| order1 | shared | FOMC | -0.39 |
| order1 | shared | MeetingBank | +5.18 |
| order1 | shared | Py150 | +0.97 |
| order1 | shared | ScienceQA | +0.39 |
| order1 | shared | NumGLUE-cm | +32.10 |
| order1 | shared | NumGLUE-ds | +10.16 |
| order1 | shared | 20Minuten | +0.75 |
| order1 | gain | C-STANCE | -2.73 |
| order1 | gain | FOMC | -2.34 |
| order1 | gain | MeetingBank | +6.06 |
| order1 | gain | Py150 | +2.78 |
| order1 | gain | ScienceQA | +5.08 |
| order1 | gain | NumGLUE-cm | +30.86 |
| order1 | gain | NumGLUE-ds | +9.38 |
| order1 | gain | 20Minuten | +0.80 |
| order1 | learned | C-STANCE | +0.39 |
| order1 | learned | FOMC | +1.95 |
| order1 | learned | MeetingBank | +4.52 |
| order1 | learned | Py150 | +2.95 |
| order1 | learned | ScienceQA | +1.56 |
| order1 | learned | NumGLUE-cm | +30.86 |
| order1 | learned | NumGLUE-ds | +9.38 |
| order1 | learned | 20Minuten | +0.92 |
| order2 | shared | NumGLUE-cm | +17.28 |
| order2 | shared | NumGLUE-ds | +0.78 |
| order2 | shared | FOMC | -0.78 |
| order2 | shared | 20Minuten | +0.81 |
| order2 | shared | C-STANCE | +3.91 |
| order2 | shared | Py150 | +2.45 |
| order2 | shared | MeetingBank | +5.07 |
| order2 | shared | ScienceQA | +8.20 |
| order2 | gain | NumGLUE-cm | +18.52 |
| order2 | gain | NumGLUE-ds | +0.39 |
| order2 | gain | FOMC | -3.91 |
| order2 | gain | 20Minuten | +0.19 |
| order2 | gain | C-STANCE | +2.73 |
| order2 | gain | Py150 | +2.75 |
| order2 | gain | MeetingBank | +5.62 |
| order2 | gain | ScienceQA | +3.52 |
| order2 | learned | NumGLUE-cm | +18.52 |
| order2 | learned | NumGLUE-ds | +1.56 |
| order2 | learned | FOMC | -5.08 |
| order2 | learned | 20Minuten | +0.29 |
| order2 | learned | C-STANCE | +1.17 |
| order2 | learned | Py150 | +2.71 |
| order2 | learned | MeetingBank | +5.57 |
| order2 | learned | ScienceQA | +7.81 |

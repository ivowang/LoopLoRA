# Seven continual learning methods on Ouro-1.4B

Every stage was evaluated on every held-out task with four recurrent passes and greedy vLLM 0.18.0. Each comparison uses the same task stream, frozen base, training examples, update count and supervised target-token count. The model seed is 11.

Final and immediate scores are equal-weight task averages in percent. Immediate uses each task’s first post-training score. Acquisition is the mean change from immediately before to after training each task. BWT averages the final minus immediate score over the first T−1 tasks. FWT averages the gap between the score just before learning each task and its frozen score over tasks 2 through T. Changes are in percentage points.

## TRACE official order 1

7,794 test examples per stage. [Seven complete stage matrices](trace-matrices.md)

| Method | Final OP | Immediate | Acquisition | BWT | FWT | Score provenance |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA | 38.82 | 57.93 | +37.32 | -21.83 | +12.28 | archived vLLM scores |
| O-LoRA | 51.17 | 56.51 | +36.30 | -6.10 | +11.82 | archived vLLM scores |
| SD-LoRA | 22.50 | 56.71 | +36.46 | -39.09 | +11.86 | archived vLLM scores |
| InfLoRA | 54.95 | 55.86 | +42.34 | -1.03 | +4.17 | archived vLLM scores |
| HiDe-Prompt | 51.53 | 52.17 | +37.79 | -0.74 | +5.15 | new predictions rescored |
| CODA-Prompt | 33.58 | 49.84 | +32.71 | -18.58 | +8.30 | new predictions rescored |
| Ours | 56.97 | 57.58 | +30.79 | -0.70 | +19.33 | archived vLLM scores |

Ours minus the strongest baseline, InfLoRA, is +2.02 points at the final stage. The immediate gap is +1.72 points and the difference in subsequent score change is +0.30 points.

| Method | Peak trainable parameters | Final retained tensor state (MiB) |
| --- | --- | --- |
| LoRA | 1,572,864 | 6.00 |
| O-LoRA | 1,572,864 | 48.00 |
| SD-LoRA | 1,572,872 | 48.00 |
| InfLoRA | 786,432 | 111.50 |
| HiDe-Prompt | 475,136 | 43.28 |
| CODA-Prompt | 835,584 | 25.50 |
| Ours | 6,292,992 | 480.08 |

## CRG Algorithmic

4,000 test examples per stage. [Seven complete stage matrices](crg-matrices.md)

| Method | Final pass@1 | Immediate | Acquisition | BWT | FWT | Score provenance |
| --- | --- | --- | --- | --- | --- | --- |
| LoRA | 26.78 | 45.50 | +39.40 | -20.81 | +6.78 | new predictions rescored |
| O-LoRA | 24.30 | 46.23 | +40.13 | -24.36 | +6.78 | archived predictions rescored |
| SD-LoRA | 23.55 | 39.53 | +33.25 | -17.75 | +6.97 | archived predictions rescored |
| InfLoRA | 43.60 | 43.93 | +35.98 | -0.36 | +8.83 | archived predictions rescored |
| HiDe-Prompt | 25.95 | 26.85 | +26.85 | -1.00 | +0.00 | new predictions rescored |
| CODA-Prompt | 10.18 | 27.20 | +20.43 | -18.92 | +7.53 | new predictions rescored |
| Ours | 35.68 | 38.00 | +36.85 | -2.58 | +1.28 | archived predictions rescored |

Ours minus the strongest baseline, InfLoRA, is -7.93 points at the final stage. The immediate gap is -5.93 points and the difference in subsequent score change is -2.00 points.

| Method | Peak trainable parameters | Final retained tensor state (MiB) |
| --- | --- | --- |
| LoRA | 1,572,864 | 6.00 |
| O-LoRA | 1,572,864 | 60.00 |
| SD-LoRA | 1,572,874 | 60.00 |
| InfLoRA | 786,432 | 233.06 |
| HiDe-Prompt | 475,136 | 10.98 |
| CODA-Prompt | 696,320 | 26.56 |
| Ours | 6,292,992 | 600.10 |

## Evaluation provenance

TRACE uses stored vLLM scores for the four LoRA baselines and rank-32 Ours. Their archived prediction artifacts consist of aggregate scores and ordered test ID digests. The two historical evaluator source digests differ by two added spectral routing registry entries. Both runs have identical frozen depth-four scores and evaluator package identities. [Baseline replay](../../trace-spectral-vllm-seed11/README.md) · [Rank 32](../../trace-spectral-rank32-seed11/README.md)

CRG reuse includes per-example generated answers. All retained predictions were checked against their test IDs and rescored. The study uses the archived shared stage-zero CRG scores. The fresh CRG LoRA evaluator’s stage-zero score differs on 0 of ten tasks, with a macro change of +0.00 points and a maximum absolute task change of 0.00 points. Prediction files match on 10 tasks. [CRG archive](../../crg-algorithmic-seed11/README.md)

Prompt methods submit length-sorted embedding requests in bounded batches. Their 32 soft prefix positions extend the model input window to 2,080 positions while preserving the 2,048-token text budget and each task’s generation cap. [Prompt protocols](../README.md)

[Machine-readable scores and provenance](summary.json) · [Historical reuse audit](reuse-audit.json)

# Historical rank-32 comparison and verified TRACE/CRG baselines

This experiment archives sequential LoRA, O-LoRA, SD-LoRA, InfLoRA, HiDe-Prompt, CODA-Prompt, and the earlier rank-32 LoopLoRA with Fisher(2,4). Each row evaluates the checkpoint after training one task, and each column uses a fixed task test split. The [historical spectral comparison](../trace-crg-fisher234-seed11/report/main-summary.md) reused these six baselines. For the current results under native-final supervision, see the [baseline tables](../../docs/README.md#主结果与阶段矩阵).

| Result | Coverage |
| --- | --- |
| [TRACE official order 1](report/trace-matrices.md) | Seven 8 × 8 matrices with 448 scores |
| [CRG Algorithmic](report/crg-matrices.md) | Seven 10 × 10 matrices with 700 scores |

The summary gives final scores, immediate scores, acquisition, BWT, FWT, and resource counts. The JSON contains exact scores and the hashes that identify the 126 checkpoints, saved predictions, and data splits. Checkpoints, frozen query caches, and raw generations are on the data disk. [Summary](report/summary.md) · [Exact scores and provenance](report/summary.json) · [Locked configurations](configurations/) · [Run logs](logs/) · [SwanLab runs](swanlab-runs.json) · [Independent reviews](review.md)

## Evaluation protocol

| Benchmark | Stream | Supervised training | Depth loss | Test |
|---|---|---|---|---|
| TRACE | Official order 1, eight tasks | Up to 1,000 examples per task, five epochs | CE at depth 4 + 0.2 CE at depth 2 | Full official test split, task-specific TRACE score |
| CRG Algorithmic | Ten tasks in the audited stream | 1,600 examples per task, three epochs | CE at depth 4 | 400 fixed examples per task, exact pass@1 |

The CRG comparison uses supervised fine-tuning on the released Algorithmic task order. It uses the archived regenerated Reasoning Gym splits and the repository's exact format and correctness validators. [CRG data and scoring protocol](../crg-algorithmic-seed11/README.md)

All methods use the same frozen Ouro-1.4B revision, seed 11, an effective batch size of 16, and four recurrent passes for training and greedy vLLM 0.18.0 generation. Ours uses rank 32 per task and adapted projection, with up to eight spectral directions per loop after hard partitioning and joint Fisher calibrated at readouts 2 and 4. Prompt arms preserve the 2,048-token text budget and per-task generation limits. Their 32 learned input positions extend the model window to 2,080 positions. [Rank-32 recipe](../../docs/studies/spectral-rank32/method.md) · [Evaluator identity](evaluator-identity.json)

The supervised epoch budgets apply to the train split. A method that uses calibration also gets the same current-task calibration split of up to 128 examples. TRACE's calibration examples are held out from that task's WTP and LoRA updates. CRG's calibration examples are drawn from the current training split. The short development runs retain the standard calibration split with their reduced WTP budget.

## Prompt methods on Ouro

Both ports learn 32 continuous input prefix positions before the original beginning-of-sequence token. Their frozen query encoder is the same four-loop Ouro applied to instruction tokens, with the final valid position as the query. The response, held-out task identity and benchmark label do not enter that encoder. Training uses current-task examples and the shared target-only causal loss. vLLM receives the input embeddings and generates a single continuation with the benchmark's usual stopping rules. This is a modality adaptation of the original ViT attention-prefix placement and classification setting.

**CODA-Prompt (Ouro port).** With learned components \(P_i\), keys \(K_i\), and attention vectors \(A_i\), use \(P(q)=\sum_i \operatorname{cos}(q\odot A_i,K_i)P_i\). All introduced components contribute to this signed sum. On each new task, add 12 components on TRACE or 10 on CRG, initialize the new components orthogonally to the corresponding old spans, and update only the new block. The old components still contribute to the forward pass. Parameter orthogonality is regularized during training. Query extraction is frozen and the scores do not depend on a test task selector. [Paper](https://arxiv.org/abs/2211.13218) · [Authors' code](https://github.com/GT-RIPL/CODA-Prompt)

**HiDe-Prompt (Ouro port).** Within-task prediction uses the new task prompt, initialized from the previous prompt and ensembled with the frozen historical mean. The current prompt and a rank-8 residual on the frozen vocabulary head learn by next-token cross-entropy. An instructed-feature contrastive term discourages overlap with historical task means. Task-identity inference fits a linear router using balanced synthetic draws from diagonal Gaussians of frozen queries. Task-adaptive prediction calibrates the shared output residual with balanced per-task draws from target-token-conditioned diagonal Gaussians of instructed causal states. The method stores sufficient statistics drawn from the current task's calibration examples. At test time it selects one learned prompt using the router and decodes with the same shared vocabulary head for every task. Feature space, tokenization, and the extra output-head parameters are part of this language-model port. [Paper](https://arxiv.org/abs/2310.07234) · [Authors' code](https://github.com/thu-ml/HiDe-Prompt)

The frozen query uses a shared 1,856-token instruction budget across tasks, leaving room for the longest configured decode budget. Dev and test caches are separate. HiDe calibration uses up to 128 current-task calibration rows and a seeded selection of at most 8,192 causal target positions. TII uses 1,024 virtual samples per learned task after the first stage. TAP uses 512 virtual positions per learned task and retains empirical token frequencies. Repeated tokens have shrinkage diagonal Gaussians. Singleton tokens share task-level moments. The WTP output residual learning rate is 0.0003. CODA uses cosine decay and a 0.1 coefficient on the sum of Gram-matrix mean squared errors, combining the paper's weight with stage-wise initialization from the updated release. Prompt components initialize at the Ouro embedding scale and their reference norm is removed inside the Gram penalty. [HiDe-Prompt source](https://github.com/thu-ml/HiDe-Prompt/tree/0ed433334ff2cfb206c5e2899651c3044ec85f92) · [CODA-Prompt source](https://github.com/GT-RIPL/CODA-Prompt/tree/6417d4f68754be68b697c7ca2323ee61e791e1a3)

HiDe's TII summarizes each task as one Gaussian, and TAP balances tasks while retaining their token frequencies. The contrastive term applies the paper's similarity objective to normalized source states within each microbatch. Ouro's frozen vocabulary projection and the same FP32 low-rank logit residual are used in training and in vLLM.

## Training and verification

The two prompt methods were trained on both complete streams, and sequential LoRA was trained on the complete CRG stream. Nine trajectories came from matched archives. The five archived TRACE trajectories include checkpoint, aggregate-score, and ordered sample-ID digests. The four archived CRG trajectories retain per-example predictions. The audit rescored every retained prediction and verified the complete matrix for each method. [Reuse audit](report/reuse-audit.json) · [Source and score verification](review.md)

Prompt learning rates were chosen on the development split from two candidates, using the mean score on seen tasks over the first two stages and the lower rate to break ties. Formal training started from fresh prompts at the selected rates. The rank-32 LoopLoRA recipe was chosen in earlier work using TRACE test results. The GPU preflight checked prompt embeddings and HiDe's FP32 logit residual against the training readout before the experiments. [TRACE development selection](configurations/trace/selection.json) · [CRG development selection](configurations/crg/selection.json) · [GPU preflight](prompt-vllm-preflight.json)

## Reproduction

The local command uses Python 3.11 with PyTorch 2.10.0+cu128 and vLLM 0.18.0. Preparation and auditing use the following source paths. [Evaluator identity](evaluator-identity.json)

| Source | Path on the experiment host |
| --- | --- |
| Pinned Ouro model cache | `/root/.cache/looplora/hf/hub` |
| TRACE test and training manifest | `/root/.cache/looplora/data/trace-seed11/manifest.json` |
| [TRACE order-1 original baseline checkpoints](../trace-order1-seed11/README.md) | `/data0/ziyi/looplora/spectral-20261203/formal` |
| [TRACE baseline vLLM replay](../trace-spectral-vllm-seed11/README.md) | `/data0/ziyi/looplora/trace-spectral-vllm-seed11-20261208` |
| [TRACE rank-32 Ours archive](../trace-spectral-rank32-seed11/README.md) | `/data0/ziyi/looplora/trace-spectral-rank32-seed11-20261209-math-preflight` |
| [CRG data, reference, and four trajectories](../crg-algorithmic-seed11/README.md) | `/data0/ziyi/looplora/crg-algorithmic-seed11-20261212-v2` |

```bash
python_bin=/root/miniconda3/envs/sea/bin/python
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
output=/data0/ziyi/looplora/trace-crg-seven-methods-seed11
"$python_bin" -m experiments.trace-crg-seven-methods-seed11.runner prepare --output "$output"
"$python_bin" -m experiments.trace-crg-seven-methods-seed11.report --root "$output" --audit-history
"$python_bin" -m experiments.trace-crg-seven-methods-seed11.runner run --output "$output" --limit 4
"$python_bin" -m experiments.trace-crg-seven-methods-seed11.report --root "$output"
```

Pass `--gpus 0 1 2 3` to restrict the idle GPU pool. Run `runner status --output "$output"` to see committed checkpoints and evaluation cells. The learning-rate check uses 256 training examples per task for two epochs and up to 64 dev examples per task for the first two stages. Formal training starts from new prompt parameters with the selected rate and the full budgets.

The JSON reports store local artifact paths alongside their hashes. Use the hashes and scores to compare reports generated from different checkouts of the repository.

Use `experiments.swanlab_tracking` with the study output and `--trajectory trace/hide-prompt` after the trajectory's formal config exists. The tracker uses the existing SwanLab login and project `loora`. The other new trajectories are `trace/coda-prompt`, `crg/hide-prompt`, `crg/coda-prompt` and `crg/lora`.

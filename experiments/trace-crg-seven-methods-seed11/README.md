# Seven continual learning methods on Ouro

This study compares sequential LoRA, O-LoRA, SD-LoRA, InfLoRA, HiDe-Prompt, CODA-Prompt, and spectral LoopLoRA with joint Fisher. We use the same frozen Ouro-1.4B revision and four recurrent passes at test time. After every task, we evaluate the checkpoint on every test task, including tasks later in the stream. The report contains seven 8 × 8 TRACE matrices and seven 10 × 10 CRG matrices. The stage-zero Ouro reference is shared within each benchmark.

All 14 matrices cover 126 trained checkpoints and 1,148 stage-by-task scores. Measured results, locked configurations, launch checks, optimization logs, and scorer provenance are available with the study. Checkpoints, frozen query caches, and raw generations are indexed on the data disk. [Summary](report/summary.md) · [TRACE matrices](report/trace-matrices.md) · [CRG matrices](report/crg-matrices.md) · [Configurations](configurations/) · [Logs](logs/) · [SwanLab run links](swanlab-runs.json) · [Reviews](review.md)

| Benchmark | Stream | Supervised training | Depth loss | Test |
|---|---|---|---|---|
| TRACE | Official order 1, eight tasks | Up to 1,000 examples per task, five epochs | CE at depth 4 + 0.2 CE at depth 2 | Full official test split, task-specific TRACE score |
| CRG Algorithmic | Ten tasks in the audited stream | 1,600 examples per task, three epochs | CE at depth 4 | 400 fixed examples per task, exact pass@1 |

The CRG comparison uses supervised fine-tuning on the released Algorithmic task order. It uses the archived regenerated Reasoning Gym splits and the repository's exact format and correctness validators. [CRG data and scoring protocol](../crg-algorithmic-seed11/README.md)

Seed 11, batch size 16, greedy vLLM 0.18.0, and the archived 2,048-token text and per-task decode budgets apply throughout. Method-specific prompt positions follow the same text tokenization and truncation, so a 32-position soft prefix increases the prompt arms' maximum model length to 2,080 positions. Prompt costs and retained state are reported separately from LoRA rank. The two suites have different task scores and training budgets, so each comparison uses its own benchmark protocol.

The supervised epoch budgets apply to the train split. A method that uses calibration also gets the same current-task calibration split of up to 128 examples. TRACE's calibration examples are held out from that task's WTP and LoRA updates. CRG's calibration examples are drawn from the current training split. The short development runs retain the standard calibration split with their reduced WTP budget.

## Prompt methods on Ouro

Both ports learn 32 continuous input prefix positions before the original beginning-of-sequence token. Their frozen query encoder is the same four-loop Ouro applied to instruction tokens, with the final valid position as the query. The response, held-out task identity and benchmark label do not enter that encoder. Training uses current-task examples and the shared target-only causal loss. vLLM receives the input embeddings and generates a single continuation with the benchmark's usual stopping rules. This is a modality adaptation of the original ViT attention-prefix placement and classification setting.

**CODA-Prompt (Ouro port).** With learned components \(P_i\), keys \(K_i\), and attention vectors \(A_i\), use \(P(q)=\sum_i \operatorname{cos}(q\odot A_i,K_i)P_i\). All introduced components contribute to this signed sum. On each new task, add 12 components on TRACE or 10 on CRG, initialize the new components orthogonally to the corresponding old spans, and update only the new block. The old components still contribute to the forward pass. Parameter orthogonality is regularized during training. Query extraction is frozen and the scores do not depend on a test task selector. [Paper](https://arxiv.org/abs/2211.13218) · [Authors' code](https://github.com/GT-RIPL/CODA-Prompt)

**HiDe-Prompt (Ouro port).** Within-task prediction uses the new task prompt, initialized from the previous prompt and ensembled with the frozen historical mean. The current prompt and a rank-8 residual on the frozen vocabulary head learn by next-token cross-entropy. An instructed-feature contrastive term discourages overlap with historical task means. Task-identity inference fits a linear router using balanced synthetic draws from diagonal Gaussians of frozen queries. Task-adaptive prediction calibrates the shared output residual with balanced per-task draws from target-token-conditioned diagonal Gaussians of instructed causal states. The method stores sufficient statistics drawn from the current task's calibration examples. At test time it selects one learned prompt using the router and decodes with the same shared vocabulary head for every task. Feature space, tokenization, and the extra output-head parameters are part of this language-model port. [Paper](https://arxiv.org/abs/2310.07234) · [Authors' code](https://github.com/thu-ml/HiDe-Prompt)

The frozen query uses a shared 1,856-token instruction budget across tasks, leaving room for the longest configured decode budget. Dev and test caches are separate. HiDe calibration uses up to 128 current-task calibration rows and a seeded selection of at most 8,192 causal target positions. TII uses 1,024 virtual samples per learned task after the first stage. TAP uses 512 virtual positions per learned task and retains empirical token frequencies. Repeated tokens have shrinkage diagonal Gaussians. Singleton tokens share task-level moments. The WTP output residual learning rate is 0.0003. CODA uses cosine decay and a 0.1 coefficient on the sum of Gram-matrix mean squared errors, combining the paper's weight with stage-wise initialization from the updated release. Prompt components initialize at the Ouro embedding scale and their reference norm is removed inside the Gram penalty. [HiDe-Prompt source](https://github.com/thu-ml/HiDe-Prompt/tree/0ed433334ff2cfb206c5e2899651c3044ec85f92) · [CODA-Prompt source](https://github.com/GT-RIPL/CODA-Prompt/tree/6417d4f68754be68b697c7ca2323ee61e791e1a3)

HiDe's TII summarizes each task as one Gaussian, and TAP balances tasks while retaining their token frequencies. The contrastive term applies the paper's similarity objective to normalized source states within each microbatch. Ouro's frozen vocabulary projection and the same FP32 low-rank logit residual are used in training and in vLLM.

## Training and verification plan

1. Audit archived training settings, checkpoints, depth-4 stage journals and sample identities. Reuse only complete trajectories compatible with the declared recipe. Record checkpoint and evaluation provenance for every reused matrix. The archived TRACE evaluator saved aggregate scores and sample identity digests. CRG also saved per-example predictions.
2. Verify prefix teacher-forcing alignment, the frozen query path and the two port mechanisms with CPU tests. Independently review code, configurations and this document before launching GPU experiments. Verify native Ouro vLLM prompt embeddings and the FP32 HiDe output residual against the training readout on GPU before formal evaluation.
3. Compare two prompt learning rates using the development split in a short two-stage check for each benchmark and each prompt method. Select the highest dev macro over seen-task cells, with the lower rate breaking ties. Use the same formal training budget for both candidates' selected recipes and keep the test split out of selection.
4. Train the missing methods for the full streams. Save all checkpoints and measure a complete stage-by-task test grid in vLLM. Use at most four idle GPUs, and record sampled optimizer updates, stage losses and evaluations in SwanLab project `loora`.
5. Validate all sample identities and raw prediction scores wherever the predictions are retained. Write all 14 matrices from checked artifacts, with final average score, immediate performance and backward transfer. Index the matrices, provenance and logs in the repository. Keep checkpoints and raw generations on the data disk.

## Reproduction

Use the pinned Ouro cache, TRACE order-1 data and CRG Algorithmic archive on the data disk. The local command uses the archived Python 3.11 environment with PyTorch 2.10.0+cu128 and vLLM 0.18.0. [TRACE data preparation](../trace-spectral-vllm-seed11/README.md) · [CRG data preparation](../crg-algorithmic-seed11/README.md) · [Evaluator identity](evaluator-identity.json)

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

Use `experiments.swanlab_tracking` with the study output and `--trajectory trace/hide-prompt` after the trajectory's formal config exists. The tracker uses the existing SwanLab login and project `loora`. The other new trajectories are `trace/coda-prompt`, `crg/hide-prompt`, `crg/coda-prompt` and `crg/lora`.

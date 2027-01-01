# Ouro Continual Post-Training Implementation Plan

> **For agentic workers** Use superpowers:subagent-driven-development for isolated units and review changes before launching training. Keep all work on the existing empirical_study checkout.

**Goal** Measure the effect of task ordering under SFT and on-policy RLVR in one three-domain pilot.

**Architecture** Freeze an ordered, validated corpus and a common warm-up adapter. Train four independently reset copies, evaluate the same checkpoints on disjoint problems, verify the results from saved responses and publish aggregate evidence.

**Tech stack** Python, PyArrow, PyTorch, Ouro, a validated decoding backend and private SwanLab logs.

## Work packages

Root for production modules is `experiments/posttraining/`. Tests live in the same package. Private outputs use `PS_ROOT` and source data use `PS_DATA`. Never execute model code outside the isolated judge.

- [x] Data. Test that identical sample IDs occur exactly once in both schedules and never in evaluation. In `data.py` freeze Dolci candidates, independently check demonstrations, decontaminate against `external.py` and fix a disjoint warm-up. Record inclusion and exclusion counts. Check three sets of 768 with `len(set(train_ids)) == 2304`.
- [x] Verifiers. Test false positives, malformed responses and resource failures before implementing `code_judge.py`, `instructions.py` and `math_judge.py`. Require full passes, hard timeouts, no network or host writes. Test each official data adapter on gold and perturbed responses.
- [x] Training. Test schedule and token masks, stopped samples and all-equal reward groups. In `policy.py` and `train.py` use one rank-8 Q/V adapter, common initialization, continuous AdamW, terminal CE or on-policy GRPO. Serial batches have 12 examples from the active domain, mixed batches 4 from each. Check `len(updates) == 192` and 8 independent samples per RL prompt.
- [x] Inference. In `decode.py` compare same-weight token log probabilities with differentiable teacher forcing, verify generation, causal masking and weight reload. Benchmark the correct path before committing a run. Log generated tokens and elapsed time.
- [x] Independent review. Verify data isolation, experimental equivalence, execution isolation, learning math and run documentation. Run `python -m pytest -q experiments/posttraining` in the documented environments. Resolve major findings before warm-up and the main run.
- [ ] Run. Use GPUs 0–3 at most. Verify common warm-up and initial depth 1–4 measurements. Launch all four runs and evaluate at 0, 64, 128, 192 updates. Check per-arm optimizer continuity, immutable schedule hashes, non-finite values and completed journals.
- [ ] Reporting. In `report.py` recompute all aggregate scores from saved outputs. Publish stage matrices, task-specific results, paired effects, cost, private log receipts and caveats under `docs/empirical_study/` and `paper.md`. Push only empirical_study.

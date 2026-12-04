# TRACE order 1, seed 11

This bundle records the completed spectral LoopLoRA and SD-LoRA comparison on Ouro-1.4B. The formal runs used source commit `2bbd3e204aa75672f38082f806bbe16cef6d32c3`.

- The formal configs and queue provenance preserve the original JSON bytes, including paths from the training host. [Configs](configs/)
- The formal artifacts include training summaries, run metadata, results, raw process logs, and all 32 evaluation journals for stages 1–8 at depths 2 and 4. [Formal artifacts](reference/)
- The paired report summarizes the formal scores. [Report](report/trace-pair.md) · [Report data](report/trace-pair.json) · [Original audit](report/audit.json)
- The development evidence includes the two-task reference, audit, selection, and eight candidates. Candidate directory names identify the method, epoch count, and varied direction learning rate (`lr`) or singular-value learning-rate multiplier (`sigma`). [Development artifacts](development/)
- The logs also cover the schedulers, long-batch checks, and final SD-LoRA folding check. [Scheduler and validation logs](logs/)
- The repository reorganization verified the reconstructed training budgets and regenerated all trained-stage scores from the original checkpoints. Retraining C-STANCE also reproduced both original first-stage adapter states. [Training-budget check](logs/validation/reproduction-training-budget.log) · [Replay proof](logs/validation/reproduction-checkpoint-replay.json) · [First-stage training check](logs/validation/reproduction-stage1-retrain.log) · [Reproduction guide](../../docs/reproduction.md)

The artifact index pins the Ouro model revision and weight digest, the TRACE manifest, the frozen reference, the formal configs and results, and all 16 trained stage checkpoints. To locate the original checkpoints in external storage, use each method's `archive_dir` and each stage's `file` entry. Each checkpoint digest was checked against both depth journals. Use the TRACE manifest to verify the prepared dataset files. [Artifact index](artifacts.json) · [TRACE manifest](trace-manifest.json)

The frozen reference combines the audited depth-2 panel and depth-4 full-test shards from the earlier frozen Ouro evaluation. Its `meta.source_shards` records the original paths and digests. Those workers recorded Git HEAD `b86eec963882f4c30a6854f52fce0dc55d98344e` and used an uncommitted evaluator revision whose source digest was unavailable. Frozen-relative metrics inherit that provenance. Both trained methods recorded the same evaluator fingerprint in their journals. [Frozen reference](frozen-reference.json)

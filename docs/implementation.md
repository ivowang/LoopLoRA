# LoopLoRA Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans for implementation and review. Keep implementation, data, and evaluation changes testable at each milestone.

**Goal** — Train and evaluate task-ID-free continual adapters on Ouro using the protocol in [paper.md](../paper.md).

**Architecture** — The recurrent backend owns model loading, the loop step and terminal readout. The adapter owns the low-rank dictionary, folded weights, model Fisher probes and history moments. The runner consumes immutable split manifests, keeps each task's training and calibration local to its stage, and writes evaluation artefacts separately.

**Tech stack** — Python, PyTorch BF16 CUDA, Transformers, Hugging Face Hub and pytest. GPU 0–3 run independent seed/method jobs. The shared model cache is outside Git.

## 1. Data and scoring

- [ ] Implement `looplora/data.py` and `looplora/scoring.py`. The preparation CLI writes `manifest.json` and `{task}/{train,calibration,dev,test}.jsonl`. A record has `id`, `prompt` and `target` strings and can include metric metadata. The manifest maps `orders` to lists of task IDs, and `tasks` to source, metric and split counts/hashes. Use official public sources and a deterministic training split. Calibration is disjoint from SFT and task-internal development data.
- [ ] Verify a fixed seed reproduces identical IDs and hashes. Verify labels for TS classification run through accuracy, and each generative TRACE task through its benchmark scorer. Run `python -m pytest -q tests/test_data.py tests/test_scoring.py`.

## 2. Recurrent backends and adapter primitives

- [ ] In `looplora/backends.py`, expose `load_backend(model, device, dtype, cache_dir)` with `backend.model`, `.tokenizer`, `.step`, `.targets()`, `.hidden(input_ids, attention_mask, depth)` and `.project(hidden)`. A target specifies the module attribute and optional output slices. `hidden` returns the terminal states just before the LM head. Validate explicit depth and fused Q/V offsets against pinned source.
- [ ] In `looplora/adapters.py`, implement the low-rank dictionary per projection, frozen old directions, zero initialization, branch normalization, endpoint-folded inference, non-replayed score probes and accumulating history statistics. Keep the time-dependent adapter context valid per loop invocation. Match the constant and temporal controls in the paper.
- [ ] Verify zero updates leave logits unchanged, stage additions preserve the previous function, folded inference matches low-rank inference at untrained depths, calibration estimates the model Fisher, and old-reference moments match direct quadratics. Run `python -m pytest -q tests/test_adapters.py tests/test_backends.py`. Request a review of the implementation and deployed shapes before the pilot.

## 3. Training, evaluation, and queued experiments

- [ ] Build `looplora/run.py` and `looplora/sweep.py`. A stage trains only its own split with explicit terminal CE, estimates statistics only from its own calibration split, and writes an atomic resumable adapter checkpoint. Evaluate fixed depths on common deterministic examples, store stage/depth/task scores, and derive acquisition, BWT and frozen-base-adjusted curves.
- [ ] Validate on CPU test fixtures, then use GPU 0–3 for real Ouro runs. Check terminal step and nonzero per-loop gradients on a small actual batch. Record rank, train/eval depth, seed, sample budget, data hashes, calibration, throughput and actual VRAM. Use the pilot to choose resource settings before expanding to TRACE.
- [x] Verify SD-LoRA's task-global amplitudes and exact direction normalization, O-LoRA's released input-factor L1 loss, and InfLoRA's projected input directions and DualGPM state. Check folding, stage checkpoints, and restoration at the two-task boundary on the pinned weights. [Experiment record](experiments.md)
- [ ] Compare LoopLoRA, SD-LoRA, O-LoRA and InfLoRA on TRACE order 1 with seed 11. Use the same Ouro, shared Q/V targets, frozen reference and evaluation samples.

## 4. Reproducibility and sync

- [ ] Document setup and run commands in `README.md`. Version source, configs and compact result summaries. Keep downloaded datasets, model weights, large logs and checkpoints in ignored locations. Push tested milestones to the working branch and verify the branch is up to date.

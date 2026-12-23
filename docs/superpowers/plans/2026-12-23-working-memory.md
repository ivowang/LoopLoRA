# Working Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the three [working memory treatments](../../studies/working-memory/README.md) on both models and benchmarks.

**Architecture:** Keep the controller, the constrained update and the per-token recurrence separate from the Q/V adapters. Reuse archived native-depth configurations and scorers, then verify each matrix against the original test identifiers.

**Tech Stack:** PyTorch, Transformers, vLLM, SwanLab, pytest.

- [x] Specify causal masking, first-step gradients and exact projection with failing tests in `tests/test_working_memory.py`. Implement `looplora/memory/controller.py`, compare direct risk and sufficient statistics, verify KKT stationarity, null directions and restore.
- [x] Check HF loop sites, frozen keys, trainable parameter counts and stage seeds under `experiments/working_memory/`. Test split identity, prompt truncation, no cross-token carry, continuing LoRA and InfLoRA calibration. Run focused pytest after implementation.
- [x] Specify mixed prefill and decode ordering in a runner test, add the two vLLM bindings and validate against the same recurrence. Implement the four-device queue and immutable handoff from training to evaluation.
- [x] Obtain independent reviews of training, inference and protocol. Resolve findings, test pinned models with development prompts, then run complete trajectories. Preserve stage artifacts, telemetry and retry evidence.
- [x] Recompute scores from item predictions, check 12 matrices, compare with published controls, refresh the writing index and paper, run regression checks and sync main.

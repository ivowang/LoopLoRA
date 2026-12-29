# Depth-conditional subspace reuse implementation plan

[Method](../../studies/depth-reuse/method.md) · [Protocol and commands](../../../experiments/depth_reuse/README.md) · [Forecast](../../../experiments/depth_reuse/report/forecast/README.md) · [Audited scores](../../../experiments/depth_reuse/report/README.md)

**Goal** Test if gradients in protected directions can improve acquisition without losing retention in Ouro at 256k.

**Architecture** Use the frozen training protocol in commit 56da0881bb3b1119746452cff5ddea658d1acd22, the current Ouro model wrapper and the existing native vLLM decoder. Keep depth-specific updates in input factors of shape [4,rank,width] with one output factor [out,rank]. A static branch may have a 2D input factor. Each checkpoint is a map of Q/V names to the usual updates and no historical covariance. The active moment files, checkpoints and restart states are kept outside Git.

**Tech stack** Python 3.11, PyTorch, vLLM, SwanLab, CPU verification from compressed records.

- [x] Lock the mathematical objective and protocols in `docs/studies/depth-reuse/method.md` and `experiments/depth_reuse/README.md`. Check static controls and calibration costs against the frozen protocol.
- [x] Write CPU tests before implementing the protected basis and solver in `looplora/depth_reuse.py`. Test the projection against an explicit diagonal problem, empty history, both DualGPM modes and tied optimum. For G=[0,1], K=[100,1] the two unit-cost gains are 1 and 1/sqrt(101).
- [x] Implement `experiments/depth_reuse/calibration.py`. Check a toy repeated operator against independently untied backward calls and mask padding. Measure depth-wise uncentered input moments at task exit and gradients before each new task.
- [x] Implement `experiments/depth_reuse/train.py` and `run.sh`. Reuse original batches and audited native steps. Test depth indexing, zero initialization, restart, rank, and all four folded projections. Verify steps, exposure, optimizer clock, target count, calibration IDs and frozen backbone at every boundary.
- [x] Implement `experiments/depth_reuse/forecast.py`. Compare proposal magnitudes and actual old/new loss changes on held-out rows at each baseline checkpoint. Test the budget and prohibit training on the held-out panel.
- [x] Implement `experiments/depth_reuse/evaluate.py`. Compare depth-specific folded weights against dense sums, check the reference decoder, verify every item, and report complete matrices via `experiments/depth_reuse/report.py`. Retain matched task-level cells, training costs and receipt hashes.
- [x] Run `python -m pytest -q tests/test_depth_reuse*.py`, review spec and implementation independently. Run forecast and complete trajectories, check resume/determinism and queue additional controls without changing the primary analysis. Sync tracked results and objective findings to main after validation.

## Main protocols

The primary comparisons use native CRG and packed TRACE. The original padded TRACE path has a separate replication. Use a clean data root and start the observers and logging processes described in the [experiment protocol](../../../experiments/depth_reuse/README.md). The following commands illustrate independent runs. Forecast requires the corresponding complete static trajectory.

```bash
run=experiments/depth_reuse/run.sh
base=${LOOPLORA_DATA:-/data0/ziyi/looplora}
unset DEPTH_REUSE_ROOT
bash "$run" 1 train ouro-crg ours
bash "$run" 2 forecast ouro-crg

export DEPTH_REUSE_ROOT="$base/depth-reuse-ouro-packed-101"
bash "$run" 0 packed ouro-trace inflora
bash "$run" 0 forecast ouro-trace
bash "$run" 3 packed ouro-trace ours
```

The complete 256k arms use 10 CRG or 8 TRACE stages. A complete sequential run has 100 or 64 scored cells respectively. The mixed reference uses only the final 10 or 8 cells. Extra controls and replications are labeled separately. Never rank a partial trajectory against a completed run.

# Depth-conditional subspace reuse implementation plan

> **For agentic workers** Use superpowers:subagent-driven-development for independent pieces and independent review before publication. The author requested execution on main.

**Goal** Test if gradients in protected directions can improve acquisition without losing retention in Ouro at 256k.

**Architecture** Use the frozen training protocol in commit 56da0881bb3b1119746452cff5ddea658d1acd22, the current Ouro model wrapper and the existing native vLLM decoder. Keep depth-specific updates in input factors of shape [4,rank,width] with one output factor [out,rank]. A static branch may have a 2D input factor. Each checkpoint is a map of Q/V names to the usual updates and no historical covariance. Historical moments and optimizer state remain on the data disk.

**Tech stack** Python 3.11, PyTorch, vLLM, SwanLab, CPU verification from compressed records.

- [ ] Lock the mathematical objective and protocols in `docs/studies/depth-reuse/method.md` and `experiments/depth_reuse/README.md`. Check static controls and calibration costs against the frozen protocol.
- [ ] Write CPU tests before implementing the protected basis and solver in `looplora/depth_reuse.py`. Test the projection against an explicit diagonal problem, empty history, both DualGPM modes and tied optimum. For G=[0,1], K=[100,1] the two unit-cost gains are 1 and 1/sqrt(101).
- [ ] Implement `experiments/depth_reuse/calibration.py`. Check a toy repeated operator against independently untied backward calls and mask padding. Measure depth-wise uncentered input moments at task exit and gradients before each new task.
- [ ] Implement `experiments/depth_reuse/train.py` and `run.sh`. Reuse original batches and audited native steps. Test depth indexing, zero initialization, restart, rank, and all four folded projections. Verify steps, exposure, optimizer clock, target count, calibration IDs and frozen backbone at every boundary.
- [ ] Implement `experiments/depth_reuse/forecast.py`. Compare proposal magnitudes and actual old/new loss changes on held-out rows at each baseline checkpoint. Test the budget and prohibit training on the held-out panel.
- [ ] Implement `experiments/depth_reuse/evaluate.py`. Compare depth-specific folded weights against dense sums, check the reference decoder, verify every item, and report complete matrices via `experiments/depth_reuse/report.py`. Retain matched task-level cells, training costs and receipt hashes.
- [ ] Run `python -m pytest -q tests/test_depth_reuse*.py`, review spec and implementation independently. Run forecast and complete trajectories, check resume/determinism and queue additional controls without changing the primary analysis. Sync tracked results and objective findings to main after validation.

```bash
bash experiments/depth_reuse/run.sh 0 train ouro-trace inflora
bash experiments/depth_reuse/run.sh 1 train ouro-crg ours
bash experiments/depth_reuse/run.sh 2 forecast ouro-crg
bash experiments/depth_reuse/run.sh 3 train ouro-trace ours
```

The complete 256k arms use 10 CRG or 8 TRACE stages. A completed run must have 100 or 64 scored cells respectively. Extra controls and replications are labeled separately. Never rank a partial trajectory against a completed run.

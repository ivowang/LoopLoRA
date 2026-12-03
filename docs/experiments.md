# Experiment records

## 2026-12-03

- Hardware is four NVIDIA A800-SXM4-40GB GPUs with physical indices 0–3. Software for the local runs is PyTorch 2.10.0+cu128 and Transformers 4.57.6 in the existing `sea` environment.
- Seed 11 data manifests were prepared from pinned sources. Pilot SHA-256 is `3c00b99db7ca11ad363abfca65abac6e0a922e7c2a9db3b436f58bdcc31b8720`. TRACE is `dc7b6f9002898510a68ff990957d3cc79d914a3667448c23b205813102be0531`. Long Sequence 15-task is `dfb44e29ecedcb93c93771c37735edf9115068b39e4dc7c0b88e32977e34926b`. TRACE's released FOMC evaluation and test records overlap, so its development data are taken from the training source. The accepted training, calibration, development and test prompts are disjoint. NumGLUE-cm and NumGLUE-ds have fewer than 1,000 training rows after these checks.
- The first four GPU smoke jobs used a tiny random backbone and capped Pilot rows to exercise training, accumulation, Fisher calibration, generation, checkpoints and reporting. Real-model measurements are recorded below as jobs finish.
- Review reproduced a left-padding bug in Ouro's default cached generation. With a fresh growable Transformers cache, padded and single-example results matched in a reduced exact-source fixture. A second review checked endpoint folding, dynamic initialization, per-step probe gradients, FP64 history accumulation and the model API's full-BPTT paths.

# LoopLoRA

谱分段 LoopLoRA 在冻结的 Ouro 循环核上学习每个任务的低秩更新，按奇异值顺序将分量分配到四轮，用联合 Fisher 摘要约束后续任务的跨轮累计位移。主表比较 Ouro-1.4B 上的 LoopLoRA、顺序 LoRA、O-LoRA、InfLoRA 和 SD-LoRA，使用 TRACE 作者的两条任务顺序以及种子 11。 [论文主稿](paper.md)

## 深度 4，完整测试

| 方法 | 顺序 1 最终 | 顺序 1 即时 | 顺序 1 BWT | 顺序 2 最终 | 顺序 2 即时 | 顺序 2 BWT |
| --- | --- | --- | --- | --- | --- | --- |
| 顺序 LoRA | 39.05 | 57.77 | −21.40 | 31.93 | 59.05 | −31.00 |
| O-LoRA | 51.23 | 56.63 | −6.17 | 36.15 | 58.69 | −25.76 |
| InfLoRA | 55.10 | 55.81 | −0.81 | 58.13 | 58.14 | −0.01 |
| SD-LoRA | 22.72 | 56.60 | −38.72 | 22.41 | 57.52 | −40.12 |
| 谱分段 LoopLoRA | 56.26 | 56.51 | −0.28 | 56.75 | 56.33 | 0.48 |

## 深度 2，配对面板

| 方法 | 顺序 1 最终 | 顺序 1 即时 | 顺序 1 BWT | 顺序 2 最终 | 顺序 2 即时 | 顺序 2 BWT |
| --- | --- | --- | --- | --- | --- | --- |
| 顺序 LoRA | 38.53 | 54.04 | −17.72 | 29.41 | 55.60 | −29.94 |
| O-LoRA | 47.16 | 52.48 | −6.08 | 34.85 | 54.07 | −21.97 |
| InfLoRA | 52.65 | 52.15 | 0.58 | 55.79 | 55.85 | −0.06 |
| SD-LoRA | 19.83 | 48.21 | −32.43 | 20.70 | 53.29 | −37.24 |
| 谱分段 LoopLoRA | 49.96 | 50.07 | −0.13 | 51.68 | 51.32 | 0.41 |

最终及即时习得为百分制分数，BWT 用百分点计。

每法在每条顺序上完成八个任务、2,220 次更新。 [顺序 1 阶段结果](docs/results/trace-order1-seed11.md) · [顺序 2 阶段结果](docs/results/trace-order2-seed11.md)

谱分段还可与 InfLoRA 的历史输入子空间约束组合。 [方法设计](docs/spectral-inflora.md) · [两顺序实验](experiments/trace-spectral-inflora-seed11/README.md) · [配对结果](docs/results/trace-spectral-inflora-seed11.md)

两条顺序的前两个任务还用于检验部分共享谱路由和读出敏感的 InfLoRA 历史保护。 [方法](docs/inflora-mechanisms.md) · [实验与归档](experiments/trace-inflora-mechanisms-seed11/README.md) · [机制结果](docs/results/trace-inflora-mechanisms-seed11.md)

可学习谱路由在共享谱方向上逐轮学习权重，并与全共享和逐轮整体增益做八任务对照。逐分量组在两条顺序的最终得分均高于全共享，整体增益取得接近的表现。 [方法](docs/learned-spectral-routing.md) · [完整结果](docs/results/trace-learned-routing-seed11.md) · [实验配方和归档](experiments/trace-learned-routing-seed11/README.md)

带逐轮残差的 InfLoRA 直接优化共享输出因子，并从各轮梯度差选择少量修正方向。 [方法与配置](docs/inflora-residual.md)

两顺序逐轮残差实验使用 vLLM 评测 Ouro 的固定两轮和四轮读出。顺序 1 四轮最终均分提高 1.55 个百分点，顺序 2 下降 1.33 个百分点。 [逐轮残差结果与阶段矩阵](docs/results/trace-inflora-residual-vllm-seed11/README.md) · [评测后端与复现](docs/vllm-evaluation.md)

## 复现

配齐 Python 环境后，可直接在 CPU 上核对两条顺序的归档结果和 160 份阶段评测日志。

```bash
python -m looplora.reproduce verify
python -m looplora.reproduce verify --bundle experiments/trace-order2-seed11
python -m pytest -q
```

复现指南给出 TRACE 数据和模型准备、从底座训练、从正式检查点重跑评测的命令。正式检查点仍在数据盘，归档索引记录文件位置规则与 SHA-256。 [复现指南](docs/reproduction.md) · [顺序 1 索引](experiments/trace-order1-seed11/artifacts.json) · [顺序 2 索引](experiments/trace-order2-seed11/artifacts.json)

## 仓库结构

| 路径 | 内容 |
|---|---|
| [paper.md](paper.md) | 方法、主实验与局限 |
| [docs/experiments.md](docs/experiments.md) | 数据约定、开发集选择和正式运行证据 |
| [docs/baselines.md](docs/baselines.md) | 顺序 LoRA、O-LoRA 与 InfLoRA 的 Ouro 实现、选参和核验 |
| [docs/results/](docs/results/README.md) | TRACE 实验索引、各方法的结果与阶段评测 |
| [experiments/trace-order1-seed11/](experiments/trace-order1-seed11/README.md) | 原始配置、数据清单、开发记录、评测和日志 |
| [experiments/trace-order2-seed11/](experiments/trace-order2-seed11/README.md) | 同配方换序运行的配置、日志及配对报告 |
| [looplora/](looplora/) | Ouro、适配器、训练、评测和复现入口 |
| [tests/](tests/) | 训练、评分、检查点和归档核验 |

训练入口为 `looplora.run`，训练后的分阶段生成和汇总由 `looplora.deferred` 负责。`looplora.spectral` 和 `looplora.spectral_fisher` 实现谱分段和联合历史约束。`looplora.lora`、`looplora.o_lora`、`looplora.inflora` 和 `looplora.sd_lora` 实现各基线。`looplora.reproduce` 读取正式配置和证据索引并编排复现。

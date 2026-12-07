# LoopLoRA

谱分段 LoopLoRA 在冻结的 Ouro 循环核上学习每个任务的低秩更新，按奇异值顺序将分量分配到四轮，用联合 Fisher 摘要约束后续任务的跨轮累计位移。主表比较 Ouro-1.4B 上的 LoopLoRA、顺序 LoRA、O-LoRA、InfLoRA 和 SD-LoRA，使用 TRACE 作者的两条任务顺序以及种子 11。 [论文主稿](paper.md) · [文档索引](docs/README.md)

## 五方法主实验

每法在每条顺序上完成八个任务、2,220 次更新。 [两顺序主表](docs/studies/spectral-looplora/README.md) · [顺序 1 阶段结果](docs/studies/spectral-looplora/order-1.md) · [顺序 2 阶段结果](docs/studies/spectral-looplora/order-2.md)

谱分段还可与 InfLoRA 的历史输入子空间约束组合。 [方法设计](docs/studies/spectral-inflora/method.md) · [两顺序实验](experiments/trace-spectral-inflora-seed11/README.md) · [配对结果](docs/studies/spectral-inflora/README.md)

两条顺序的前两个任务还用于检验部分共享谱路由和读出敏感的 InfLoRA 历史保护。 [方法](docs/studies/inflora-mechanisms/method.md) · [实验与归档](experiments/trace-inflora-mechanisms-seed11/README.md) · [机制结果](docs/studies/inflora-mechanisms/README.md)

可学习谱路由在共享谱方向上逐轮学习权重，并与全共享和逐轮整体增益做八任务对照。逐分量组在两条顺序的最终得分均高于全共享，整体增益取得接近的表现。 [方法](docs/studies/learned-spectral-routing/method.md) · [完整结果](docs/studies/learned-spectral-routing/README.md) · [实验配方和归档](experiments/trace-learned-routing-seed11/README.md)

带逐轮残差的 InfLoRA 直接优化共享输出因子，并从各轮梯度差选择少量修正方向。 [方法与配置](docs/studies/residual-inflora/method.md)

两顺序逐轮残差实验使用 vLLM 评测 Ouro 的固定两轮和四轮读出。顺序 1 四轮最终均分提高 1.55 个百分点，顺序 2 下降 1.33 个百分点。 [逐轮残差结果与阶段矩阵](docs/studies/residual-inflora/README.md) · [评测后端与复现](docs/guides/ouro-vllm.md)

## 复现

配齐 Python 环境后，可直接在 CPU 上核对两条顺序的归档结果和 160 份阶段评测日志。

```bash
python -m looplora.reproduce verify
python -m looplora.reproduce verify --bundle experiments/trace-order2-seed11
python -m pytest -q
```

复现指南给出 TRACE 数据和模型准备、从底座训练、从正式检查点重跑评测的命令。正式检查点仍在数据盘，归档索引记录文件位置规则与 SHA-256。 [复现指南](docs/guides/reproduce-spectral-looplora.md) · [顺序 1 索引](experiments/trace-order1-seed11/artifacts.json) · [顺序 2 索引](experiments/trace-order2-seed11/artifacts.json)

## 仓库结构

| 路径 | 内容 |
|---|---|
| [paper.md](paper.md) | 方法、主实验与局限 |
| [docs/](docs/README.md) | 文档索引与常用入口 |
| [docs/studies/](docs/studies/) | 各研究线的方法、结果与诊断 |
| [docs/guides/](docs/guides/) | 五方法主实验复现与 Ouro 的 vLLM 运行指南 |
| [experiments/trace-order1-seed11/](experiments/trace-order1-seed11/README.md) | 原始配置、数据清单、开发记录、评测和日志 |
| [experiments/trace-order2-seed11/](experiments/trace-order2-seed11/README.md) | 同配方换序运行的配置、日志及配对报告 |
| [looplora/](looplora/) | Ouro、适配器、训练、评测和复现入口 |
| [tests/](tests/) | 训练、评分、检查点和归档核验 |

训练入口为 `looplora.run`，训练后的分阶段生成和汇总由 `looplora.deferred` 负责。`looplora.spectral` 和 `looplora.spectral_fisher` 实现谱分段和联合历史约束。`looplora.lora`、`looplora.o_lora`、`looplora.inflora` 和 `looplora.sd_lora` 实现各基线。`looplora.reproduce` 读取正式配置和证据索引并编排复现。

# TRACE 的输出空白敏感性

仅在 C-STANCE、FOMC、NumGLUE-cm 和 NumGLUE-ds 上去掉预测与参考的首尾空白，再使用同一个整串匹配器。每个已核验方法的阶段 0 与全部训练阶段使用同一规则。主结果使用固定版本的严格计分。 [TRACE 解码](https://github.com/BeyonderXX/TRACE/blob/462e39f616134f4f819efeb3baea8638c03c7db4/inference/infer_single.py#L182-L195) · [整串匹配](https://github.com/BeyonderXX/TRACE/blob/462e39f616134f4f819efeb3baea8638c03c7db4/metrics.py#L74-L86)

已核验并复算 8 / 19 条轨迹。OP 为百分制分数，BWT 以百分点计。 [各阶段计数与来源](trace-whitespace.json)

| 底座 | 方法 | 严格 OP | 去空白 OP | 严格 BWT | 去空白 BWT |
| --- | --- | --- | --- | --- | --- |
| Ouro-1.4B | LoRA | 42.09 | 46.24 | -17.95 | -13.21 |
| Ouro-1.4B | O-LoRA | 52.23 | 52.23 | -5.15 | -5.15 |
| Ouro-1.4B | SD-LoRA | 20.82 | 30.31 | -42.16 | -31.31 |
| Ouro-1.4B | InfLoRA | 56.03 | 56.03 | -0.03 | -0.03 |
| Ouro-1.4B | HiDe-Prompt | 49.99 | 49.99 | -0.83 | -0.83 |
| Ouro-1.4B | Ours（秩 8） | 56.73 | 56.73 | +0.29 | +0.29 |
| Ouro-1.4B | Ours（秩 32） | 57.91 | 57.91 | -0.45 | -0.45 |
| Inkling 2 Mini Base | LoRA | 22.89 | 53.90 | -48.50 | -13.06 |

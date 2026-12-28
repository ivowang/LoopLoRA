# 在四轮里混合上一阶段与当前阶段的 LoRA

[实验设计与冻结比较](../../docs/superpowers/specs/2026-12-28-depth-mix-design.md) · [执行清单](../../docs/superpowers/plans/2026-12-28-depth-mix.md) · [原始训练轨迹](../loop_adam/)

本实验只有推理。Ouro-1.4B × CRG、种子 101、顺序 LoRA + Adam、总训练呈现量 256k。在学完任务 $k$ 后，所有题共用第 $k-1$ 阶段的 O 和第 $k$ 阶段的 N。`NNNO` 表示前三轮使用 N 的 Q/V，第四轮使用 O 的 Q/V。`U75` 每轮均在有效增量矩阵上取 75% N 和 25% O。每次生成从头计算，隐状态在轮间连续传递。

19 种安排共享第 1 行，其余 9 行分别遍历全部 10 个任务。总计 1,720 个独立评测单元、440,320 次完整生成。旧题统计对每个切换等权。未来任务只在完整矩阵展示。权重序列不随干预改变。

## 在原有环境重现

从仓库根目录执行。沿用 [loop_adam](../loop_adam/run.sh) 的固定依赖、原始检查点、CRG 问题及评分代码。冻结的顺序 LoRA 轨迹在 `$LOOP_ADAM_ROOT/lora-adam`，原始回答在 `$LOOP_ADAM_ROOT/eval/lora-adam`。新输出默认写在 `$LOOPLORA_DATA/depth-mix-ouro-crg-101`。脚本提供本机路径默认值，外部机器可覆盖这些变量和 `LOOP_ADAM_SOURCE`、`LOOPLORA_OURO_SNAPSHOT`、`LOOP_ADAM_DECODE_PY`。

```bash
bash experiments/depth_mix/run.sh cpu test -q
bash experiments/depth_mix/run.sh cpu generate --check-only
# 仅在 GPU 空闲时，在每张计划使用的卡上各起一个进程。
for gpu in 0 1 2 3; do
  bash experiments/depth_mix/run.sh "$gpu" generate &
done
wait
```

[策略](policy.py)固定每轮来源。[生成](generate.py)以完整的一行作为排他调度单元，进程可以重启。每个单元均检查问题顺序、最大长度、真实 token、停止原因、逐题判分、模型快照、Q/V 哈希和四轮钩子。vLLM 0.18.0，TP1 eager，禁用前缀缓存。`deploy.fold` 中 `inflora` 是两种旧基线共用的 A/B 对列表读入格式。本实验的源文件固定为 `lora-adam`，每个投影恰有一对秩 8 因子。

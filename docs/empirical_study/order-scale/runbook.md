# 第二阶段的复现与核验

[设计](protocol.md) · [环境与原始语料](../ouro-pilot/reproduction.md) · [源代码](../../../experiments/order_scale/)

## 准备

在 `empirical_study` 仓库根目录运行。沿用第一阶段的封存语料、底座、热身、软件环境及用于校验的预热缓存。`PS_ROOT` 指向已完成的第一阶段工作目录，`OS_ROOT` 单独存放新实验的原始材料，不相互覆盖。环境脚本支持覆盖路径。恢复时使用相同的计算代码和数据。程序在执行前核对底座哈希、判题器、题序、热身状态和适配器初值。每块卡有独立的 vLLM、TorchInductor、Triton 缓存，固定六处归约设置为 1024。

```bash
source experiments/order_scale/env.sh
CUDA_VISIBLE_DEVICES="" "$vp" -m pytest -q experiments/order_scale
order_scale_device 0
"$vp" -m experiments.order_scale.preflight rl
"$vp" -m experiments.order_scale.preflight sft
```

合成更新预检采用两道非训练题。GRPO 在相同初始权重、相同请求种子时得到相同的 16 条采样记录，切换种子后回答发生变化。两次更新的优化器连续性另用固定正负优势测试。SFT 和 GRPO 的模拟更新均在第一步保存，第二步连续与重新加载后的权重、AdamW 一阶与二阶状态及步号逐位相同。行为策略和训练前向在本次样本的逐 token 对数概率平均绝对差为 0.01409。[SFT 回执](preflight-sft.json) · [GRPO 回执](preflight-rl.json)

## 启动和恢复

以下按单卡串行给出可复现的计算顺序。不同种子和目标可以独立放到不同设备上。任一命令只占一张卡。用相同标识符再次执行会先核验已有状态，已封存的完整训练不会重复更新。

```bash
for seed in 211 307 401; do
    for obj in sft rl; do
        keys=()
        for order in MCI CIM IMC MIX RR MIC CMI ICM MCI16 MCI32; do
            keys+=("$seed-$obj-$order")
        done
        bash experiments/order_scale/batch.sh 0 "${keys[@]}"
    done
done
```

- `design.py` 使用独立于训练顺序的题目哈希排序。新种子 + 1 决定 LoRA 初始化。GRPO 请求随机数用带新种子前缀的流标识、题目 ID 和采样序号共同生成。引擎初始化种子仍为 101。
- `runs/<seed>-<obj>-<order>/` 的配置和逐步日志保留实际顺序、学习率、回答成本和权重摘要。按更新原子写入 `latest.pt`。分叉时使用预先保存的 `branch-*.pt`，各自包含从第一步开始的更新记录摘要、适配器和完整 AdamW 状态。父组核验完成后才允许分叉。共享的早期步骤直接引用父组记录，后续训练产生自己的日志和权重。
- GRPO 逐次更新核对六处实际归约配置。每次启动有独立会话记录。最后一步先写临时状态，核验进程退出时的设置后，封存引擎回执与最终恢复点。若训练中断，再次加载核验过的恢复点，临时结果不计入已完成更新。
- 独立 CPU 预审覆盖了 60 条轨迹、30 处分叉和 84 个调度与预算组合，核对每域的题目与顺序、每批组成、随机数分离及完整 AdamW 的续训。去除共享前缀后的计划工作量为每个目标 4,320 步，共 51,840 条 SFT 示范和 414,720 条在线回答。逻辑轨迹中的暴露量保留共享前缀。

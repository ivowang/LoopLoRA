# 第二阶段的复现与核验

[设计](protocol.md) · [环境与原始语料](../ouro-pilot/reproduction.md) · [结果字段与表格复算](../../../experiments/order_scale/README.md)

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

## 核查实际训练

在 CPU 进程中按父组在前的顺序重建全部逻辑步。用相同种子在 CPU 重建初始权重，核对每一份参数快照和分叉优化器状态。GRPO 的每次原始采样均检查题目、请求序号、行为对数概率、停止符、总长度和全组奖励。以相同判题器从原始 token 独立重判，共用前缀仅重判一次。保留独立程序回执。重判不一致会在本机留下差异并阻断核验。307 号种子遇到一次代码题零分的原因不一致，处置见[事后增加的训练失败类型审查](replay-status.md)。

```bash
export CUDA_VISIBLE_DEVICES=''
keys=("$seed-$obj-MCI" "$seed-$obj-MIX" "$seed-$obj-RR")
"$vp" -m experiments.order_scale.audit "${keys[@]}"
```

对训练日志的远程同步只适用于本项目已获授权的账户。每条逻辑轨迹独立记录到私有项目 `loora`，共享前缀记录 `schedule/shared=1`。仅上传白名单标量及配置，结束后从服务端逐点核对。离线复算表图不依赖此步骤。

```bash
for k in "${keys[@]}"; do "$track" -m experiments.order_scale.tracking "$k"; done
"$track" -m experiments.order_scale.tracking --verify "${keys[@]}"
```

## 生成和重判

每个种子与目标各 27 个不同的权重状态。八条完整轨迹各取 64、128、192 步，共享 3 个首段读出。MCI16 与 MCI32 各取最后一步。RR 和 MIX 各增加 48、96 步。六组共 162 个状态，再加全局共用的热身，合计 **163 个状态、815 个评测面板**。共用模型仅生成一次，结果按逻辑分组重复引用。举例如下。批次只包括已封存的训练。逐个训练标识执行或按同设备分组均可，生成进程退出并验证完六处归约后封存。如果一个进程中断，重新执行该批。可用 `211-sft-MCI@192` 精确指定某个状态。

```bash
order_scale_device 0
"$vp" -m experiments.order_scale.evaluate draw start "${keys[@]}"
export CUDA_VISIBLE_DEVICES=''
"$vp" -m experiments.order_scale.evaluate score start "${keys[@]}"
"$vp" -m experiments.order_scale.evaluate replay start "${keys[@]}"
```

vLLM 主测固定 4 轮，温度 0，无前缀缓存，输入加回答的窗口上限 4,096。三个开发领域各 96 题，回答最长 1,024 token。ARC-Challenge 开发集 297 题和 MMLU-Pro 12,032 题，对合法的下一字母取 argmax，每次向引擎提交至多 512 题。逐面板核对 QKV 和实际归约选择。所有题的提示词摘要与第一阶段固定设置一致，热身基点还要求每个生成 token、结束原因和评分全部一致。输出位于 `$OS_ROOT/eval/<状态>/d4/<dev 或 external>/<题集>`。首次计分保存原始记录，另起进程复算并核对逐题字段。更改模型、面板、评测版本和未经处置的重判差异会阻断核验。

## 补充外部评测

另对热身与 18 个主调度终点执行[其余十项外部任务](transfer.md)。单独存储在 `$OS_ROOT/transfer/<状态>/d4/external/<题集>`。选项题只向解码器发送提示和合法 token 列表。评分与重判在 CPU 上独立读取标签和留存输出，代码题逐批装载测试。MMLU-Pro 仍用主评测的同一次读出。

```bash
source experiments/order_scale/env.sh
order_scale_device 0
endpoints=(start)
for s in 211 307 401; do
  for obj in sft rl; do
    for order in MCI RR MIX; do endpoints+=("$s-$obj-$order"); done
  done
done
"$vp" -m experiments.order_scale.evaluate --extra draw "${endpoints[@]}"
export CUDA_VISIBLE_DEVICES=''
"$vp" -m experiments.order_scale.evaluate --extra score "${endpoints[@]}"
"$vp" -m experiments.order_scale.evaluate --extra replay "${endpoints[@]}"
```

[训练信号诊断](training-signals.md) · [循环读出干预](../loop-readout/protocol.md) · [同种子重训](retrain.md)

## 核验记录

30 条正式 SFT 轨迹已封存，全部通过独立状态和逐步输入核查，30 组训练标量与私有 SwanLab 记录逐点一致。每条完整轨迹使用 883,929 个监督 token。各档的 MCI、RR、MIX 在同一种子内匹配相同的题目。小档与中档的不同种子抽取了题池的不同前缀。完整预算下每个种子都使用全部题池。

| 正式种子 | 576 题的监督 token | 1,152 题的监督 token | 2,304 题的监督 token |
| ---: | ---: | ---: | ---: |
| 211 | 221,348 | 435,664 | 883,929 |
| 307 | 220,223 | 443,376 | 883,929 |
| 401 | 221,449 | 441,744 | 883,929 |

只计实际执行的正式 SFT 更新，共 4,320 步、19,480,147 个监督 token，累计步内时间 4,618.7 秒。共享分支前缀只计一次。技术重复另列。外部读出代码上线前，对热身模型原固定归约记录重判，新增十项外部任务 4,616 个结果逐题一致。

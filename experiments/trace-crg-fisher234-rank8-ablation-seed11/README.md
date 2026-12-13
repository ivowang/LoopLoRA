# 总秩 8 与 Fisher(2,3,4) 的完整消融

六项对照沿用新主实验的 TRACE 顺序 1、CRG Algorithmic、种子 11 和四轮 vLLM。完整矩阵覆盖每个训练阶段和全部测试任务。 [对照定义与解释](../../docs/studies/fisher234-rank8-ablation/README.md)

## CRG 结果

六项对照的 10×10 矩阵已逐项核验，CRG 生成逐题复算。原始的训练阶段日志按对照归档。 [CRG 的六张矩阵](report/crg-matrices.md) · [训练日志](logs/)

## 运行

在独立工作区使用 Ouro 的原训练环境。各输出目录位于公共根目录下，共用 GPU 0–3 的物理租约。主实验有就绪作业时先分配主实验，其余槽位运行消融。反序、逐段正交、逐轮 Fisher 和全共享各经过真实 Ouro 训练与 vLLM 恢复核验后启动整条训练轨迹。TRACE Fisher(2,4) 使用核验后的八个历史检查点，重新生成全部四轮分数。

```bash
export PYTHONPATH="$PWD:/root/.cache/looplora/vendor:/data0/ziyi/looplora/crg-deps"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python_bin=/root/miniconda3/envs/sea/bin/python
study=experiments.trace-crg-fisher234-rank8-ablation-seed11
shared=/data0/ziyi/looplora/trace-crg-fisher234-rank8-ablation-seed11
output="$shared/complete"
"$python_bin" -m "$study.runner" prepare --output "$output" --shared "$shared" --runs \
  crg/diagonal-fisher crg/shared crg/reverse crg/bandwise crg/fisher24 \
  trace/without-fisher trace/diagonal-fisher trace/shared trace/reverse trace/bandwise trace/fisher24
"$python_bin" -m "$study.dispatch" --output "$output" --shared "$shared"
```

分配空卡时，先保证主实验的就绪作业可以接手，再补足三个长训练槽位。长训练槽均占用后优先评测已提交的阶段。总秩 32 主实验并行运行时，向 `dispatch` 传入 `--other-primary /data0/ziyi/looplora/trace-crg-fisher234-rank32-seed11`，将该主实验的训练租约也计入评测分配。

CRG 去掉 Fisher 的轨迹从同一冻结底座重训，在主实验锁定的原源码上使用 `strength=0`，保留诊断用标定统计。它使用 `$shared/initial`，其准备回执和实际启动脚本与结果一起保存在数据盘。两组作业记录在项目 `loora`。 [12 条 SwanLab 轨迹](swanlab-runs.json)

```bash
/root/.cache/looplora/swanlab-venv/bin/python -m experiments.swanlab_tracking "$output"
```

`scheduler.log` 记录作业与 GPU 租约。每条轨迹的 `results.json` 由完整的检查点和评测分片汇总。逐题 CRG 生成及模型检查点保存在数据盘。

四轮共享和反序最初用 Transformers 默认 SDPA 对照，最大 logprob 差分别为 0.674 和 0.724。针对同一组已存检查点和提示，重新核对了真实 vLLM worker 的 192 个投影与轮次组合，每个状态的已占用因子和零填充都逐项匹配。使用既有四轮预检采用过的 Transformers BF16 math SDPA 参考，最大差分别为 0.409 和 0.150，满足原来的 0.5 阈值。两组重复恢复的输出差都为 0。该核验沿用正式评测的 vLLM 配置。 [四种变体的核验记录](preflight/)

在主实验和两批消融完成后，核验并整理 12 张完整矩阵，逐题重新计分 CRG，并在两个保存阶段的相同权重位移下比较联合和逐轮 Fisher 二次式。

```bash
CUDA_VISIBLE_DEVICES='' "$python_bin" -m "$study.report" --shared "$shared" --output "$shared/report"
```

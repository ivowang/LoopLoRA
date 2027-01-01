# 持续后训练的 Python 判题器

[研究入口](../../README.md) · [数据核查](post-training-evidence.md) · [判题器](../../experiments/posttraining/code_judge.py) · [隔离进程](../../experiments/posttraining/_code_worker.py) · [回归测试](../../experiments/posttraining/test_code_judge.py)

同一套判题规则用于筛选代码示范、计算在线奖励和评估模型。每题必须通过全部用例才能得 1 分。无法提取程序、运行失败和答案错误均得 0 分。准备语料时排除无法完整读取测试的题目。运行中发现隔离启动失败会中断任务，避免把环境故障计入模型错误。

## 调用方法

在仓库根目录运行。父进程使用项目的 Python 环境，独立判题进程使用系统的 `/usr/bin/python3`。

```python
from concurrent.futures import ThreadPoolExecutor
from experiments.posttraining import code_judge

row = {
    "original_dataset": "acecoder",
    "ground_truth": '["assert twice(3) == 6", "assert twice(-1) == -2"]',
}
truth = code_judge.normalize(row)
answers = ["def twice(x): return 2 * x", "def twice(x): return 6"]
with ThreadPoolExecutor(max_workers=10) as pool:
    rewards = list(pool.map(lambda answer: code_judge.score(answer, truth), answers))
assert rewards == [True, False]
```

- `normalize(row)` 对每题执行一次，返回可存入 JSON 的测试数据。支持完整数据行和 `{"source": ..., "ground_truth": ...}`。遇到不支持的题型会抛出 `ValueError`。
- `extract(answer)` 取最后一个 `</think>` 之后的首个完整 Python 围栏，也接受 `py`、`python3`、无语言标签的围栏和完整裸程序。未结束的思考段或只有未闭合围栏时返回空串。整条回答最多 131,072 个字符。
- `score(answer, truth)` 返回布尔值，接受原始或已转换的测试。要区分失败原因，可调用 `verdict(answer, truth)`。其结果为 `pass`、`wrong`、`invalid_answer`、`invalid_truth` 或 `execution_failed`。语法错误、异常、超限、违反系统调用规则和缺少依赖都归入最后一类。
- 提供完整函数或程序。判题器不会拼接参考答案或自动补全函数体。每条候选单独启动进程，所有测试按题中顺序执行。函数模式加载一次程序，按用例调用指定函数，亦接受同名的 `Solution` 实例方法。标准输入模式每例重建全局命名空间和内存输入输出，同一候选的各例共享解释器及已导入的模块。

## Dolci 训练题

固定 [Dolci-Think-RL-7B-Completions-DPO 版本](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-DPO/tree/c84f92b92e6e9b7ea177c49e6b01107d27c5b314)，按 [下载脚本](../../experiments/posttraining/sources.py) 读取 `coding` 分区的四个行组。下表只检查测试格式，尚未去重、去污染或检查示范。

| 来源 | 分片和行组 | 行数 | 测试可完整转换 |
| --- | --- | ---: | ---: |
| AceCoder | 0–0 | 2,237 | 2,002 |
| synthetic2 | 8–4 | 1,225 | 968 |
| AceCoder | 4–4 | 1,225 | 1,102 |
| AceCoder | 1–4 | 1,225 | 1,128 |
| 合计 | | 5,912 | 5,200 |

为测量吞吐，按文件内原始顺序展开可转换行的 `outputs`，每个行组取前 3,000 条，共 12,000 条。10 个父进程线程并发调用 `verdict`，本机耗时 107.96 秒，约每秒 111 条。计时包含创建、隔离和回收子进程，排除 Parquet 读取和测试格式转换。该批次使用公开候选回答，吞吐结果不反映被训练模型的解题能力。

**AceCoder** 的测试是 JSON 字符串列表。父进程解析单个函数调用的相等断言和对 `None`、布尔值的 `is` 断言，保留位置参数、关键字参数、字典插入顺序以及列表、元组、集合的区别。除字面量外，也支持有长度上限的字符串重复。期望值在父进程比较。布尔值和整数区分，浮点数按原断言精确比较。多个入口、任意执行语句、回调及其他不支持的表达式会使整题被排除。

**synthetic2** 的 `ground_truth` 经 Base64 和 zlib 编码。使用 [pickletools.genops](https://docs.python.org/3/library/pickletools.html#pickletools.genops) 逐条识别协议 4 单帧中的字符串输入输出对，仅允许所需的数据指令。不会调用 pickle 反序列化。解压和展开后的数据各限 1 MiB。缺少入口信息的嵌套参数题整题排除。标准输出移除首尾空白后按文本精确匹配，内部空白、行序和大小写均保留。

## 外部测试

[EvalPlus](https://github.com/evalplus/evalplus/releases) 使用 HumanEval+ v0.1.10 和 MBPP+ v0.2.0 的 OriginFmt 数据行。传入包含 `test`、`task_id`、`entry_point`、`atol` 和参考程序的完整行。按该版本的 `inputs` 和 `results` 字面量计数。默认版本中重复出现的输入在 OriginFmt 可能只出现一次。测试脚本本身不会执行。9 道需要动态计算期望值的题，先在独立进程中运行发布的参考程序，再用另一个进程评估候选。8 道大结果题按类型和顺序编码后逐块计算 SHA-256 摘要，原始编码只留在隔离进程中。

| 参考实现自检 | 题数 | 用例数 | 完整通过 |
| --- | ---: | ---: | ---: |
| HumanEval+ | 164 | 123,981 | 164 |
| MBPP+ | 378 | 40,634 | 378 |

自检使用 HumanEval+ 的 `prompt + canonical_solution` 和 MBPP+ 的 `code`。另将 542 道题的测试数据存入 JSON 后读回，每题用一个固定返回错误字符串的同名函数作负对照，全部被拒绝。结果只说明参考实现和当前判题器相容。当前口径与[官方执行器](https://github.com/evalplus/evalplus/blob/master/evalplus/eval/__init__.py)有差异，报告时应标为本地复核结果。

- 数值比较采用数据给出的绝对容差。浮点期望值缺省绝对容差为 1e-6，相对容差为 1e-7。嵌套容器逐元素比较，区分布尔值和数值。摘要题按编码精确匹配。
- MBPP+ 按[特例表](https://github.com/evalplus/evalplus/blob/master/evalplus/eval/_special_oracle.py)对无序结果做集合比较，对三个正则匹配任务比较布尔结果或是否非空对象。其他任务按 OriginFmt 参考结果判定，未放宽有歧义的题目。
- HumanEval/32 允许绝对残差不超过题中容差的任意根，也接受与发布的参考根精确相等的输出。后一个条件覆盖大数相消导致参考根本身超出残差容差的情况。

[LiveCodeBench](https://livecodebench.github.io/) 接受完整非空的 `public_test_cases` 和 `private_test_cases` 列表。两者必须同为 `stdin` 或同为 `functional`，缺任一部分即拒绝。前者对去除首尾空白后的输出计算 SHA-256 摘要，支持整题累计超过返回通道容量的文本。后者从 `metadata.func_name` 获取入口，每行 JSON 对应一个实参。启用延迟求值的类型标注，以支持题目签名中没有显式导入的 `List` 等名称。未实现题目专用的多解检查器或交互式判题。

## 隔离边界和可复现性

本机验证环境为 Linux x86-64、系统 CPython 3.10、`libseccomp.so.2` 和可用的 `memfd_create`。训练容器须允许创建空根目录、清除附加组、降低用户与组身份，以及安装 seccomp 过滤器。使用预先隔离的专用计算环境。不要为运行普通测试而提升个人工作站的权限。

1. 父进程在导入模块时固定本次使用的判题进程源码。只把受信任的判题器源码交给 Python 的 `-c` 参数。候选程序和测试输入通过标准输入传送，期望结果保留在父进程。子进程关闭继承的文件描述符，使用新的环境，启动时仅指定 `PYTHONHASHSEED=101`。按 [Python 启动选项](https://docs.python.org/3.10/using/cmdline.html#envvar-PYTHONHASHSEED) 禁用用户和系统 site 初始化，限制导入路径到 `/usr/lib/`。预加载常用标准库，设置 `random.seed(101)`，随后清空环境。
2. 子进程在读取输入前进入空 [chroot](https://man7.org/linux/man-pages/man2/chroot.2.html)，切换当前目录到其根，清除附加组，把真实、有效、保存的 UID 与 GID 都降到 65534。关闭核心转储，设置 `no_new_privs`，安装默认终止进程的 [seccomp 规则](https://man7.org/linux/man-pages/man2/seccomp.2.html)。只允许退出、时钟读取、调整本进程内存、从描述符 0 读取和向描述符 1 写入。新增映射限可读写的私有匿名内存。文件、网络、进程创建、执行其他程序等调用均不在允许列表中。
3. 只有全部限制生效后才写入启动标志，随后读取请求，编译并执行候选。返回通道为容量受限的匿名内存文件。父进程只读取 JSON，逐例比较结果。缺少启动标志会抛出 `RuntimeError` 并提供退出状态。没有未隔离的备用执行路径。

[资源上限](https://man7.org/linux/man-pages/man2/getrlimit.2.html)按一条候选的全部测试合计，父进程另外限制实际经过时间。一般题目的 JSON 请求与响应分别限 16 MiB 和 4 MiB。LiveCodeBench 有整题输入超过 20 MB、函数结果超过 5 MB 的记录，单独使用 32 MiB 和 8 MiB 的上限。

| 用途 | CPU 秒数 | 实际秒数 | 虚拟地址空间 |
| --- | ---: | ---: | ---: |
| Dolci | 2 | 3 | 256 MiB |
| 外部基准 | 30 | 40 | 256 MiB |
| MBPP+/255 | 30 | 40 | 1,536 MiB |

MBPP+/255 有一个用例的返回列表包含 1,663,740 个长度为 77 的元组，单独提高了该题的地址空间上限。对动态计算期望结果的题目，参考程序和候选程序各自受相同的单次上限约束。

隔离进程只能使用预加载的标准库和内置模块。依赖第三方包、访问文件或动态加载其他模块的正确解可能判为运行失败。种子固定了常用的字符串哈希顺序和默认随机数生成器，依赖实际时钟、对象地址、运行时版本或接近资源上限的程序仍可能波动。进程共享宿主内核，操作系统需保持安全更新。候选可以看到当前题目的全部输入，也能影响本进程内的测试调用，因此这种评分不能排除针对固定测试的硬编码。

## 复核

```bash
python -m pytest -q experiments/posttraining/test_code_judge.py
```

测试覆盖空测试、缺失用例、容器顺序、判题进程版本固定、跨进程哈希与随机数、文件与网络限制、环境变量隔离、内存与时间上限，以及正确和扰动后的外部答案。完整参考实现自检需要在 `PS_DATA/external` 放置本研究固定版本的两个 OriginFmt JSONL 文件。

```python
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from experiments.posttraining import code_judge

def check(row):
    tests = code_judge.normalize(row)
    code = row["code"] if "code" in row else row["prompt"] + row["canonical_solution"]
    return len(tests["inputs"]), code_judge.score(code, tests)

for name in ("humanevalplus", "mbppplus"):
    path = Path(os.environ["PS_DATA"]) / "external" / (name + ".jsonl")
    with path.open() as stream, ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(check, map(json.loads, stream)))
    print(name, len(results), sum(count for count, _ in results), sum(ok for _, ok in results))
```

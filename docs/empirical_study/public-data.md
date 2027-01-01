# Ouro 公开评测数据与复现

[后训练方案](ouro-pilot.md) · [下载与转换模块](../../experiments/posttraining/public/) · [来源锁定表](../../experiments/posttraining/public/sources.lock.json) · [冻结清单](../../experiments/posttraining/public/manifest.json)

本次固定 12 个主文件，共 16,947 行，含 ARC-Challenge 验证集。11 个测试文件共 16,648 行。这些数量描述公开数据的覆盖范围。具体模型评测采用的子集、评分器和运行结果另行记录。仓库保存代码、版本、数据摘要和校验值，原始题面、测试用例与参考答案留在本机。

## 从公开来源复现

在仓库根目录运行。以下环境使用 Python 3.13.12、PyArrow 24.0.0 和 Requests 2.32.5。可以在独立的 Python 环境里准备数据，无需加载模型或使用 GPU。

```sh
export PS_DATA="$HOME/looplm-scaling/posttrain"
python -m pip install pyarrow==24.0.0 requests==2.32.5
python -m experiments.posttraining.public --fetch --workers 6
python -m experiments.posttraining.public --verify
```

`--fetch` 从公开地址获取缺失或校验失败的原文件。下载器优先采用锁定版本，必要时尝试 Hugging Face 的主分支，每个文件均须通过字节数和 SHA-256 校验。22 份源数据合计 153,782,171 字节，含独立复核所用的文件。经校验的原文件或指定字节范围存入 `$PS_DATA/external/raw/`，主文件与本地清单在 `$PS_DATA/external/`。大文件分段下载，可重跑同一命令继续。

省略 `--fetch` 时只读取本地文件。模块先在临时目录生成所有输出，逐字节比较生成清单和仓库清单，再替换缺失或变化的输出。`--verify` 仅读取文件，核对原文件、清单、各输出的 SHA-256 和行数。下列命令可将相同原文件离线重建到另一个目录。

```sh
python -m experiments.posttraining.public \
  --source-root "$PS_DATA/external" --output "$PS_DATA/public-replay"
cmp "$PS_DATA/public-replay/manifest.json" experiments/posttraining/public/manifest.json
python -m experiments.posttraining.public --verify \
  --source-root "$PS_DATA/external" --output "$PS_DATA/public-replay"
```

## 主文件和取值口径

文件名均省略 `.jsonl` 后缀。每一行保存一个 UTF-8 JSON 对象。冻结清单的 `suites` 列出主文件、题目标识、题面字段、字段类型和转换说明，`sources` 提供原始 URL、Git 提交或发布版本及 SHA-256。

| 文件 | 行数 | 取值和核验 |
| --- | ---: | --- |
| `math500` | 500 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 的 `problem` 和 `answer`。文件摘要与 OpenAI PRM800K 的测试集 Git LFS 指针一致。 |
| `gsm8k` | 1,319 | [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k) 的 main/test。每条题面和解答与 OpenAI GitHub 版本相同。最终答案位于 `####` 后。 |
| `aime2024` | 30 | [HuggingFaceH4 转录版](https://huggingface.co/datasets/HuggingFaceH4/aime_2024)，含 I、II 两卷。上游分区名为 train，三位答案保留前导零。 |
| `aime2025` | 30 | [Math-AI 转录版](https://huggingface.co/datasets/math-ai/aime25)，含 I、II 两卷，答案为整数。两年的 60 个答案分别与 AI-MO、yentinglin 的公开转录按 ID 逐一核对。 |
| `humanevalplus` | 164 | [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)，使用 OriginFmt 的测试和默认版的元数据。 |
| `mbppplus` | 378 | [MBPP+ v0.2.0](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0)，同上。 |
| `livecodebench_v6` | 182 | [LiveCodeBench code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) 的累计 `release_v6` 中 2025 年的题目。比赛日期为 2025-01-04 到 2025-04-06。 |
| `ifeval` | 541 | [Google IFEval](https://huggingface.co/datasets/google/IFEval)，834 条指令。保留 HF 文件的原文。 |
| `ifbench` | 300 | [AI2 IFBench_test](https://huggingface.co/datasets/allenai/IFBench_test)，344 条指令。上游分区名为 train。忽略 `kwargs` 中取值为空的补齐字段后，与项目包内数据相同。 |
| `mmlu_pro` | 12,032 | [TIGER-Lab MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) 测试集，14 个类别，每题 3–10 个选项。字母答案与从 0 起算的 `answer_index` 逐行一致。 |
| `arc_challenge_test` | 1,172 | [AI2 ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) 测试集。按 `choices.label` 查找 `answerKey`，部分标签为数字字符串。 |
| `arc_challenge_dev` | 299 | 同一来源的 validation。保留数字标签和五选项题。[评测模块](../../experiments/posttraining/external.py) 另外排除与测试集题干相同的两题，得到 297 道开发题。 |

## 代码测试的边界

准备数据时不运行下载的脚本、题目代码或参考函数。EvalPlus 按任务编号连接 OriginFmt 和默认发布版，保留 `entry_point`、`atol`、`base_count`、`plus_count`。两种格式中每题的去重输入值均一致。默认发布版含重复输入，两个计数相加可能大于 OriginFmt 中的用例数。默认版解压后按原样放在 `native/`。其中 MBPP/404 含非有限数值，MBPP/793 的空 `plus_input` 写作空对象。

| 套件 | 默认版输入总数 | OriginFmt 不重复输入 | 含预存输出数组的题 | 需参考函数的题 |
| --- | ---: | ---: | ---: | ---: |
| HumanEval+ | 124,253 | 123,981 | 158 | 6 |
| MBPP+ | 41,015 | 40,634 | 375 | 3 |

需要参考函数的题号列在 `tasks_using_reference_function` 中。它们的测试保留原始文本。准备阶段不计算这些输出。

LiveCodeBench 取累计版 `release_v6` 中 2025 年的 182 题，包括 AtCoder 112 题和 LeetCode 70 题。`test6.jsonl` 包含 175 题。另有 7 道 1 月 4 日的 LeetCode 题位于 `test5.jsonl` 末尾。按上游文件的零基闭区间读取第 549127307 至 557699296 字节，前一题的比赛日期为 2024-12-21。锁定表的 `sha256` 核验实际取得的 8,571,990 字节，`upstream_sha256` 记录发布方提供的完整文件 Git LFS 摘要。本次没有下载整个 `test5.jsonl`。

共 480 个公开用例、6,799 个私有用例，均转为对象数组，保留字符串 `input`、`output` 和 `testtype`。私有用例通过 Base64 和 zlib 解码后，只接受长度匹配的单个 UTF-8 字符串，再读取其中的 JSON。无需加载 pickle 对象。函数题使用 `metadata.func_name`，每行输入对应一个 JSON 参数。完整文件宜按行读取。`supplemental/livecodebench_v6_sizes.jsonl` 记录逐题输入输出的总字节数和单例最大字节数。

## 排重与版本差异

按原始题面字段逐字比较，16,947 行共有 16,707 个不同字符串。三道 MATH-500 题与 MMLU-Pro 的题干完全相同，ARC 验证集和测试集也有两对题干相同、选项不同的记录。行标识见 `prompt_audit.cross_suite_matches`。全部记录保留。这里的逐字比对只描述公开集内部的重复情况，训练语料排重另按[语料构建模块](../../experiments/posttraining/data.py)执行。

排重时读取 `livecodebench_v6_prompts.jsonl`，它去掉了测试和元数据。题面文件与完整用例文件均按字符串题号排序，逐行对齐。另收录 32 条公开版本的不同表述，放在 `supplemental/exclusion_variants.jsonl` 中，含 AIME 2025 的 29 条、IFBench 的两条、IFEval 的一条。Google IFEval 的 2785 号题在 HF 版本中要求至少一个占位符，Google Research GitHub 版本要求至少三个，两份标签都要求三个。主文件保留 HF 原文及标签，另一种表述仅参与排重。所有补充文件都不增加计分题数。

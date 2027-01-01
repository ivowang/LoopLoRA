# 指令遵循核验

[第一档实验](ouro-pilot.md) · [核验器](../../experiments/posttraining/instructions.py) · [合成用例](../../experiments/posttraining/test_instructions.py)

## 计分口径

| 数据 | 固定来源 | 整题和分项 |
| --- | --- | --- |
| [Dolci 候选池的 if 分区](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-DPO/tree/c84f92b92e6e9b7ea177c49e6b01107d27c5b314) | [Open Instruct 的 54 个训练规则](https://github.com/allenai/open-instruct/tree/0f765fff8a7bbb07b85bfe9ea1120d8ca7b525ee/open_instruct/IFEvalG) | `evaluate(answer, truth)` 的 `score` 要求全部通过，`fraction` 是 [AllenAI 的分项均值](https://github.com/allenai/open-instruct/blob/0f765fff8a7bbb07b85bfe9ea1120d8ca7b525ee/open_instruct/ground_truth_utils.py#L333-L381)。本实验以整题值作为奖励 |
| [IFEval](https://arxiv.org/abs/2311.07911) | [Google 原版评测](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/evaluation_lib.py) | 541 题，834 个约束，25 类 |
| [IFBench](https://arxiv.org/abs/2507.02833) | [AllenAI 0.2.0 评测](https://github.com/allenai/IFBench/blob/36e538d6c7fd293a810c662db36f2e359f87855d/evaluation_lib.py) | 300 题，344 个约束，58 类。上游论文常报整题宽松准确率 |

`normalize(raw)` 只取 `ground_truth`，解析 Python 字面量或 JSON 的单元素包装，核对约束名、参数和长度，去掉空值。训练额外应用 [AllenAI 的准入筛查](https://github.com/allenai/open-instruct/blob/0f765fff8a7bbb07b85bfe9ea1120d8ca7b525ee/open_instruct/ifeval_constraints.py)，也拒绝会随机补参数的目标。训练核验器版本晚于候选池，历史 `passrate` 不作为逐条标签。`keywords:word_once` 严格检查一次。语言识别器遇到无特征文本时，官方 `language:response_language` 可能判真，保留这一上游行为。

`official(answer, row, suite)` 的 `suite` 取 `ifeval` 或 `ifbench`。返回严格的 `score / fraction / flags` 和宽松的 `loose / loose_fraction / loose_flags`。宽松模式按原版逐项检查去星号、去首行或末行等变体。整题准确率分母是题数，逐项准确率应展开 `flags` 后统计。保留生成时的原题。外部 IFEval 第 2785 号题要求至少一个占位符，Google 修订题面和两份判定参数都要求至少三个。第 1122、1129 号题把标点作为字母参数，官方代码会随机替换为英文字母。两种模式各自用数字题号重设 Python 随机种子，语言识别种子为 0，均在子进程内生效。

只评最后一个 `</think>` 后的答案，移除回答标签。Dolci 另去掉 `<|assistant|>` 和两端空白。无包装的外部回答保留首尾空白以检查缩进和空格。空答、未结束的思考、含 NUL 或孤立代理码的文本、超过 131,072 个字符的回答，以及触发上游递归深度异常的 JSON 或触发解析异常的 CSV 均标为 `invalid_answer`。截断由解码端记录。`pass` 和 `wrong` 对应严格整题通过与未通过。`timeout`、`checker_error` 和 `invalid_truth` 都没有奖励，应另查原因。

## 离线运行

每个调用进程复用一个 CPU 子进程。导入前核对固定文件摘要。启动上限 45 秒，单次核验返回上限 2 秒。超时会终止子进程，由下次请求重新启动。子进程只接收 JSON，禁止写文件、发起网络连接和启动子进程。核验器不执行生成的文本。缓存缺失或摘要不一致会抛出运行时错误。

已准备缓存的机器可直接在仓库根目录运行下列命令。`PS_DATA` 指向包含 `if_sources` 的数据目录。已有缓存中的 `manifest.json` 和 `SHA256SUMS` 记录来源、版本和逐文件摘要。

```bash
export PS_DATA="$HOME/looplm-scaling/posttrain"
PY="$HOME/miniconda3/envs/sea/bin/python"
(cd "$PS_DATA/if_sources" && sha256sum --check --quiet SHA256SUMS)
"$PY" -m pytest -q experiments/posttraining/test_instructions.py
```

本机使用 Linux、Python 3.11.15、six 1.17.0、click 8.3.1、joblib 1.5.3、regex 2026.2.28、tqdm 4.67.3。以下步骤仅用于联网准备新的私有缓存。运行前设好 `PS_DATA` 和 `PY`，在空目录准备，避免改动已有环境。`langdetect` 的源包构建用 setuptools 80.10.2 和 wheel 0.46.3。

```bash
set -eu
umask 077
export IF_DIR="$PS_DATA/if_sources"
mkdir -p "$PS_DATA"
mkdir "$IF_DIR"
"$PY" -m pip install --no-deps --no-compile --no-build-isolation \
  --require-hashes --target "$IF_DIR/deps" -r /dev/stdin <<'REQ'
absl-py==2.3.1 --hash=sha256:eeecf07f0c2a93ace0772c92e596ace6d3d3996c042b2128459aaae2a76de11d
langdetect==1.0.9 --hash=sha256:cbc1fef89f8d062739774bd51eda3da3274006b3661d199c2655f6b3f6d605a0
immutabledict==1.2.0 --hash=sha256:9ba015dc189af8aac5921248af18a06d76a1d026e362f917a8e9ee29e8de5133
emoji==2.15.0 --hash=sha256:205296793d66a89d88af4688fa57fd6496732eb48917a87175a023c8138995eb
syllapy==0.8.0 --hash=sha256:eea0a65665ad6c980686785af3e588cfcc8d359d5975ba67b18dea9cef6b0425
nltk==3.9.4 --hash=sha256:f2fa301c3a12718ce4a0e9305c5675299da5ad9e26068218b69d692fda84828f
REQ
"$PY" - <<'PY'
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

root = Path(os.environ["IF_DIR"])
def fetch(repo, commit, paths):
    base = f"https://raw.githubusercontent.com/{repo}/{commit}/"
    for name in paths.split():
        p = root / repo.split("/")[-1] / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(base + name, timeout=60) as r:
            p.write_bytes(r.read())
    return base

fetch("allenai/open-instruct", "0f765fff8a7bbb07b85bfe9ea1120d8ca7b525ee", """
    LICENSE pyproject.toml open_instruct/ground_truth_utils.py open_instruct/ifeval_constraints.py
    open_instruct/IFEvalG/instructions.py open_instruct/IFEvalG/instructions_registry.py
    open_instruct/IFEvalG/instructions_util.py""")
fetch("google-research/google-research", "e6890f85757dd84e27ca6df2dd30651dafad28e0", """
    LICENSE instruction_following_eval/README.md instruction_following_eval/requirements.txt
    instruction_following_eval/data/input_data.jsonl instruction_following_eval/evaluation_lib.py
    instruction_following_eval/evaluation_main.py instruction_following_eval/instructions.py
    instruction_following_eval/instructions_registry.py instruction_following_eval/instructions_util.py""")
fetch("allenai/IFBench", "36e538d6c7fd293a810c662db36f2e359f87855d", """
    LICENSE README.md pyproject.toml evaluation_lib.py run_eval.py ifbench/__init__.py
    ifbench/classic_instructions.py ifbench/instructions.py ifbench/instructions_registry.py
    ifbench/instructions_util.py ifbench/data/IFBench_test.jsonl""")
base = fetch("nltk/nltk_data", "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a",
             "LICENSE LICENSE-OVERVIEW.md DATASET-LICENSES.md index.xml")
data = root / "nltk_data"
for item in ElementTree.parse(data / "index.xml").findall(".//package"):
    name, folder = item.get("id"), item.get("subdir")
    if name not in {"punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger_eng"}:
        continue
    with urlopen(f"{base}packages/{folder}/{name}.zip", timeout=90) as r:
        payload = r.read()
    if sha256(payload).hexdigest() != item.get("sha256_checksum"):
        raise ValueError(name)
    with ZipFile(BytesIO(payload)) as archive:
        for path in archive.namelist():
            if path.startswith(name + "/") and (
                path.split("/", 1)[1] in ("README", "english", "english.pickle")
                or path.startswith(name + "/english/") or folder == "taggers"
            ):
                archive.extract(path, data / folder)
(root / "IFBench/ifbench/.nltk_data").symlink_to("../../nltk_data", target_is_directory=True)
PY
"$PY" -m pytest -q experiments/posttraining/test_instructions.py
(cd "$IF_DIR" && find -L . -type f ! -name SHA256SUMS ! -name '*.pyc' -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS)
```

三个代码库保留上游许可文件。Dolci 和 IFBench 数据标注 ODC-BY。NLTK 英语词性标注器使用 MIT 许可。[NLTK 逐包说明](https://github.com/nltk/nltk_data/blob/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/DATASET-LICENSES.md)将 Punkt 和停用词列为许可不明确的资源。缓存仅在本地使用，本机的英语 Punkt 文件链接到已有的 `~/nltk_data`，已对照固定压缩包核验。

## 对照结果

2027-01-01 在上述 Python 3.11 环境下只读取四个 Dolci 行组的 `ground_truth`。3,919 条中保留 3,777 条，101 条的总字母数上限过小，41 条的目标段落编号超过总段数。54 类训练约束全部覆盖。对每条保留记录用三种合成回答，对每道外部题用六种合成回答。共 11,331 次训练核验和 5,046 对外部严格及宽松核验，逐项比对均与固定版本一致。这些是核验器回归检查，未测量模型能力。

"""Package an independent, CPU-verifiable copy of the one-pass experiment."""

from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ouro_crg_full_sft.common import ARCHIVE, sha
from experiments.ouro_peft_order.bundle import package
from .protocol import HERE, PARENT, TASKS, require
from .release import verify

HTML = "LoopLoRA-E1-single-results.html"
INTRO = """# 单遍全参微调 · Ouro-1.4B Base 与 CRG

直接打开 LoopLoRA-E1-single-results.html 可在浏览器离线查看四页报告、训练轨迹和 56,064 份开发集回答。逐题页面可切换训练步、查看每项任务刚训练完成时的回答，或比较同一训练组的前后变化。PDF、四张结果表和单遍批次表在 experiments/ouro_e1_single/report 中。

在解压目录，用 Linux 或 WSL 上的 Python 3.11 及以上版本运行以下命令。只使用标准库。

```bash
python -B -S verify.py
python -B -S -m unittest experiments.ouro_e1_single.test_single
```

复核会校验 SHA-256、读取全部 2,000 次训练更新、从回答重判每道题、检查终点的 5,120 份独立复跑文本，并重建全部 CSV、Markdown 和 HTML。不会启动训练或修改报告。

本次单遍的完整原始记录在 experiments/ouro_e1_single/report/records.zip。与它并列的 events.zip 为进程日志。另含原 E1 的批次表和三遍归档，供独立核对共同批次的数值差异。inputs/crg 只含本次训练与开发集复核所需的 train 和 dev。包内不含模型权重或优化器文件。重新训练的说明见[包内复现说明](experiments/ouro_e1_single/REPRODUCE.md)。
"""
CHECK = '''"""Check the standalone one-epoch report without a model or site packages."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os

folder = Path(__file__).resolve().parent
for line in (folder/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ", 1)
    with (folder/name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Changed file: {name}")

from experiments.ouro_e1_single.release import verify
os.environ["E1_INPUT_ROOT"] = str(folder/"inputs")
with TemporaryDirectory() as tmp:
    result = Path(tmp)/"report.html"
    data = verify(folder/"experiments/ouro_e1_single/report", viewer=result)
    if result.read_bytes() != (folder/"LoopLoRA-E1-single-results.html").read_bytes():
        raise ValueError("Different HTML")
print("Verified 2,000 updates, 56,064 answers and 5,120 independent endpoint texts.")
print(data.tasks[-1])
'''


def create(dest, html):
    repo = HERE.parents[1]
    report = HERE/"report"
    with TemporaryDirectory() as tmp:
        page = Path(tmp)/HTML
        verify(report, viewer=page)
        require(sha(page) == sha(html), "HTML is stale")
    files = {Path("README.md"): INTRO.encode(), Path("verify.py"): CHECK.encode(),
             Path(HTML): html}
    selected = [ARCHIVE, *HERE.glob("*.py"), HERE/"viewer.html", *(report/"checks").glob("*.json"),
                *(PARENT/"plan").glob("*.csv"), PARENT/"report/records.zip",
                *(repo/"looplora").glob("*.py")]
    outputs = ("records.zip", "events.zip", "audit.json", "results.pdf", "summary.md",
               "curves.pdf", "curves.png", "batches.csv", "grid.csv", "tasks.csv", "pairs.csv", "observations.csv")
    selected.extend(report/name for name in outputs)
    deps = {
        "ouro_e1_order": ("__init__", "audit", "evaluate", "protocol", "reconstruct", "recovery",
                          "replicate", "tables", "train"),
        "ouro_peft_order": ("__init__", "archive", "bundle", "protocol"),
        "ouro_crg_full_sft": ("__init__", "analysis", "audit", "check", "common", "decode", "inputs", "model", "parity",
                              "train", "verify_gradients"),
    }
    for module, names in deps.items():
        selected.extend(HERE.parent/module/(name+".py") for name in names)
    for f in selected:
        require(f.is_file() and not f.is_symlink() and f.stat().st_size < 50_000_000,
                f"Unexpected evidence file: {f}")
        files[f.relative_to(repo)] = f
    for task in TASKS:
        for split in ("train", "dev"):
            name = Path("crg")/task/(split+".jsonl")
            files[Path("inputs")/name] = Path(os.environ["E1_INPUT_ROOT"])/name
    from experiments.motivation_bundle import add_documents
    add_documents(files, HERE)
    package(dest, files)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--html", type=Path, required=True)
    args = cli.parse_args()
    create(args.destination, args.html)

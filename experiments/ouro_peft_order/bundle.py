"""Portable offline report and separate checksum-bound endpoint adapter bundle."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import ARCHIVE, read, sha
from .archive import write_zip
from .protocol import ARMS, DEPTH, HERE, RANK, REPO, TASKS, WEIGHT_SHA, locations, method, require, stride

INFO = """# Ouro-1.4B · CRG 六组 PEFT 开发集实验

打开 LoopLoRA-PEFT-results.html 可离线查看四页报告和 176,128 条生成记录。也可以直接打开 experiments/ouro_peft_order/report 下的 results.pdf、summary.md 和七张 CSV。
在 Linux 或 WSL 下，进入解压目录并执行以下命令。可用 Python 3.11 及以上版本核对文件、重判所有原始回答，并复算统计表。

```bash
python -B -S verify.py
```

记录见 experiments/ouro_peft_order/report/records.zip，日志见同目录 events.zip。inputs/crg 只包含本研究使用的训练、标定与开发集。包内另有一份之前的 E1 记录供核对共同底座。
模型及优化器状态不在此包中。六个终点适配器单独提供。重跑环境和固定底座见[包内复现说明](experiments/ouro_peft_order/REPRODUCE.md)。
"""

VERIFY = '''"""Offline re-scoring and reconstruction of all six reported runs."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ouro_peft_order.release import review

root = Path(__file__).resolve().parent
for line in (root/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ", 1)
    with (root/name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")
os.environ["E1_INPUT_ROOT"] = str(root/"inputs")
with TemporaryDirectory() as work:
    path = Path(work)/"report.html"
    stats, tables = review(root/"experiments/ouro_peft_order/report", path)
    if path.read_bytes() != (root/"LoopLoRA-PEFT-results.html").read_bytes():
        raise ValueError("Unexpected HTML contents")
print(stats["steps"], "training steps and", stats["dev"]["generations"], "predictions checked")
for row in tables.summary:
    print(row["arm"], row["F_correct"], "/", row["count"], row["F_pct"])
'''

LOAD = """# Ouro-1.4B Base 的六个终点适配器

每个 .pt 文件只包含推理用的 48 个 Q/V 投影上的 FP32 LoRA 因子。s 为串行 LoRA，o 为串行 LoopLoRA，m 为混合 LoRA。数字为每项任务的训练遍数。文件 SHA-256、底座摘要与分支数见 adapters.json。

在 LoopLoRA 仓库的 motivation 分支安装复现环境，指定 LOOPLORA_OURO_SNAPSHOT 为固定的 Ouro-1.4B 快照，CUDA_VISIBLE_DEVICES 为单张卡。将适配器解压目录设为 ADAPTERS。下例把 o3 直接合入原始模型，获得可调用原生生成入口的 backend。切换方法时先重载底座。

```python
import json, os, torch
from pathlib import Path
from experiments.ouro_crg_full_sft.common import sha, verify_model
from experiments.ouro_crg_full_sft.model import load
from experiments.ouro_peft_order.replay import merge

root = Path(os.environ["ADAPTERS"])
entry = json.loads((root/"adapters.json").read_text())["arms"]["o3"]
path = root/entry["file"]
if sha(path) != entry["sha256"]:
    raise ValueError(path)
verify_model()
backend = load(4)
merge(backend, torch.load(path, map_location="cpu", weights_only=True), entry["branches"])
```

模型在四轮上共享合并后的 Q/V 权重。无需按任务选择分支。文件不含 Fisher 摘要、优化器或原始底座。不能从这些推理权重直接续训。
"""


def package(path, files):
    lines = []
    for name, f in sorted(files.items()):
        key = sha(f) if isinstance(f, Path) else hashlib.sha256(f).hexdigest()
        lines.append(key+"  "+name.as_posix()+"\n")
    files[Path("SHA256SUMS")] = "".join(lines).encode()
    write_zip(path, files)
    with ZipFile(path) as z:
        require(set(z.namelist()) == {p.as_posix() for p in files}, "Incomplete package")
        for line in lines:
            expected, key = line.rstrip("\n").split("  ", 1)
            require(hashlib.sha256(z.read(key)).hexdigest() == expected, f"Corrupt file {key}")
    print(path.name, path.stat().st_size, sha(path))


def evidence(dest, viewer):
    e1, full = (HERE.parent/p for p in ("ouro_e1_order", "ouro_crg_full_sft"))
    report = HERE/"report"
    for name in ("records.zip", "events.zip", "audit.json", "results.pdf", "summary.md", "curves.pdf",
                 "curves.png", "summary.csv", "tasks.csv", "pairs.csv", "grid.csv",
                 "local.csv", "observations.csv", "prefix.csv"):
        require((report/name).is_file(), f"Missing report output {name}")
    files = {Path("README.md"): INFO.encode(), Path("verify.py"): VERIFY.encode(),
             Path("LoopLoRA-PEFT-results.html"): viewer}
    selected = [*HERE.glob("*.py"), HERE/"viewer.html", *(HERE/"report").glob("*"),
                ARCHIVE, *(REPO/"looplora").glob("*.py"),
                *(e1/"plan").glob("*.csv"), e1/"report/records.zip",
                HERE.parent/"trace-crg-shared-fisher-seed11/runner.py"]
    for folder, names in ((e1, ("__init__", "audit", "protocol", "evaluate", "reconstruct", "replicate")),
                          (full, ("__init__", "analysis", "audit", "common", "decode", "inputs", "model", "train"))):
        selected += [folder/(k+".py") for k in names]
    for path in selected:
        require(path.is_file(), f"Missing artifact {path}")
        files[path.relative_to(REPO)] = path
    for t in TASKS:
        for split in ("train", "calibration", "dev"):
            path = Path("crg")/t/(split+".jsonl")
            files[Path("inputs")/path] = Path(os.environ["E1_INPUT_ROOT"])/path
    from experiments.motivation_bundle import add_documents
    add_documents(files, HERE)
    package(dest, files)


def adapters(dest):
    arms = {}
    files = {Path("README.md"): LOAD.encode()}
    for arm in ARMS:
        g = 10*stride(arm)
        receipt, weights, _ = locations(arm, g)
        row = read(receipt)
        with ZipFile(HERE/"report/records.zip") as published:
            report_row = json.loads(published.read(f"train/{arm}/{g:04}.json"))
        require(report_row == row, f"Adapter does not match the published run: {arm}")
        require((row["arm"], row["step"], row["sha256"]) == (arm, g, sha(weights)), "Invalid final adapter")
        filename = f"{arm}.pt"
        files[Path(filename)] = weights
        arms[arm] = dict(file=filename, sha256=row["sha256"], method=method(arm), epochs=int(arm[1]),
                         order="mixed" if arm[0] == "m" else "sequential", step=g,
                         branches=len(row["branches"]), branch_sha256=row["branches"])
    files[Path("adapters.json")] = json.dumps(
        dict(base_sha256=WEIGHT_SHA, depth=DEPTH, rank=RANK, alpha=RANK, arms=arms), indent=2).encode()
    package(dest, files)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--evidence", type=Path)
    cli.add_argument("--html", type=Path)
    cli.add_argument("--adapters", type=Path)
    args = cli.parse_args()
    if args.evidence:
        require(args.html is not None, "Specify the final standalone HTML")
        evidence(args.evidence, args.html)
    if args.adapters:
        adapters(args.adapters)

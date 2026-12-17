"""Package results, or the 20 inference adapters separately, against the archived records."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import ARCHIVE, WEIGHT_SHA, read, sha
from experiments.ouro_peft_order.bundle import package
from .protocol import CONFIG, DEPTH, HERE, MIX, TASKS, jobs, locations, method, require, store
from .release import verify
from .viewer import html

REPO = HERE.parents[1]
REPORT = HERE/"report"
INFO = """# Ouro-1.4B · CRG 训练数据量曲线

打开 curves.html 可在离线环境中联动查看两张图、全部题数和差值。静态版本在 experiments/ouro_peft_scaling/report 内。curves 为合图，mixed 与 sequential 为分图，均有 PDF、PNG 和 SVG。series.csv 可直接用于重画两组曲线。

[实验解读](docs/studies/crg-peft-scaling/README.md) · [论文第 4.9 节摘录](paper.md) · [复核记录](experiments/ouro_peft_scaling/review.md)

在该目录中执行下列命令即可校验文件、重判全部开发集回答并逐字比较独立重放。使用 Linux 或 WSL 和 Python 3.11 及以上版本，默认只需 Python 标准库。

```bash
python -B -S verify.py
```

附带原始训练与开发切分、已用的实验代码及独立数值复核样本。可以在另有 PyTorch 的环境下运行 python -B verify.py --tensors，额外复算数值恢复的低秩近似误差。
若需重训，在仓库内参考 experiments/ouro_peft_scaling/REPRODUCE.md。该压缩包不包含底座或优化器，推理适配器可单独保存。
"""
CHECK = '''from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

from experiments.ouro_peft_scaling.release import verify
from experiments.ouro_peft_scaling.viewer import html
from experiments.ouro_peft_scaling.protocol import HERE, require

root = Path(__file__).resolve().parent
cli = ArgumentParser()
cli.add_argument("--tensors", action="store_true")
args = cli.parse_args()
os.environ["E1_INPUT_ROOT"] = str(root/"inputs")
for line in (root/"SHA256SUMS").read_text().splitlines():
    key, file = line.split("  ", 1)
    require(hashlib.sha256((root/file).read_bytes()).hexdigest() == key, file)
report = HERE/"report"
stats = verify(report)
require((root/"curves.html").read_text(encoding="utf-8") == html(report), "Interactive plot differs")
print(stats["total"], stats["dev"])
if args.tensors:
    from experiments.ouro_peft_scaling.weights import check_svd
    with ZipFile(report/"records.zip") as z:
        for name in z.namelist():
            if name.startswith("train/") and Path(name).stem.isdigit():
                rec = json.loads(z.read(name))
                cal = rec.get("calibration") or {}
                for e in cal.get("numerics", {}).get("retries", []):
                    print(check_svd(root/"numerics"/rec["arm"]/e["file"], e))
'''
RESTORE = """# CRG 数据量曲线 · 推理因子

选取 checkpoints.json 中一行，按 arm 与 examples 定位训练方法和总样本暴露量。下例在本实验仓库加载 16k 的串行 LoopLoRA。切换快照时始终使用全新底座，并指定 LOOPLORA_OURO_SNAPSHOT 路径和单卡 CUDA_VISIBLE_DEVICES。

```python
from pathlib import Path
from experiments.ouro_crg_full_sft.common import read, sha, verify_model
from experiments.ouro_crg_full_sft.model import load
from experiments.ouro_peft_order.replay import merge
import torch

folder = Path("/path/to/adapters")
entry = next(r for r in read(folder/"checkpoints.json")["models"] if r["arm"] == "cl016")
path = folder/entry["file"]
assert sha(path) == entry["sha256"]
verify_model()
backend = load(4)
merge(backend, torch.load(path, map_location="cpu", weights_only=True), entry["branches"])
```

原始 LoRA 的 arm 为 mixed，要同时指定 examples。各任务的分支在推理时合并，无需任务标签。此包只含 FP32 因子，不含基础模型、优化器和 Fisher 历史。
"""


def companion_sources():
    selected = [ARCHIVE, *(HERE.parent/"ouro_e1_order/plan").glob("*.csv"),
                *HERE.glob("*.md"), *HERE.glob("*.py"), HERE/"viewer.html",
                HERE/"verification"/"check-boundary.py", HERE/"verification"/"boundary.jsonl",
                REPO/"docs"/"studies"/"crg-peft-scaling"/"README.md",
                *(REPO/"looplora").glob("*.py")]
    shared = {
        "ouro_crg_full_sft": ("__init__", "analysis", "audit", "common", "decode", "model", "train", "inputs"),
        "ouro_e1_order": ("__init__", "audit", "protocol", "evaluate", "replicate"),
        "ouro_peft_order": ("__init__", "archive", "audit", "bundle", "evaluate", "protocol", "replay",
                            "test_engine", "train", "weights"),
    }
    for folder, modules in shared.items():
        selected.extend(HERE.parent/folder/(m+".py") for m in modules)
    files = {p.relative_to(REPO): p for p in selected}
    for task in TASKS:
        for split in ("train", "dev"):
            f = Path("crg")/task/(split+".jsonl")
            files[Path("inputs")/f] = Path(os.environ["E1_INPUT_ROOT"])/f
    return files


def contents(report):
    with ZipFile(report/"records.zip") as z:
        for name in sorted(z.namelist()):
            if name.startswith("train/") and Path(name).stem.isdigit():
                yield json.loads(z.read(name))


def evidence(dest):
    verify(REPORT)
    files = companion_sources()
    # Preserve the study's relative links without packaging the other experiments.
    paper = (REPO/"paper.md").read_text(encoding="utf-8")
    start = paper.index("### 4.9 混合训练与串行训练的数据量曲线")
    section = paper[start:paper.index("\n## 5.", start)]
    files[Path("paper.md")] = ("# LoopLoRA 论文摘录\n\n" + section).encode()
    files.update({Path("README.md"): INFO.encode(), Path("verify.py"): CHECK.encode(),
                  Path("curves.html"): html(REPORT).encode()})
    for path in REPORT.iterdir():
        if path.is_file() and not path.name.startswith("."):
            files[path.relative_to(REPO)] = path
    for rec in contents(REPORT):
        cal = rec.get("calibration") or {}
        for entry in cal.get("numerics", {}).get("retries", []):
            name = Path("numerics")/rec["arm"]/entry["file"]
            path = store()/name
            require(sha(path) == entry["sha256"], "Changed SVD witness")
            files[name] = path
    package(dest, files)


def adapters(dest):
    files = {Path("README.md"): RESTORE.encode()}
    items = []
    published = {(r["arm"], r["step"]): r for r in contents(REPORT)}
    for a, b, g in jobs():
        meta, path, _, _ = locations(a, g)
        r = read(meta)
        require(r == published[a, g] and r["examples"] == b and sha(path) == r["sha256"],
                f"Unpublished inference weights {a} {b}")
        name = f"{'mixed' if a == MIX else 'sequential'}/{b//1000:03}k.pt"
        files[Path(name)] = path
        items.append(dict(file=name, arm=a, method=method(a), examples=b, step=g, sha256=r["sha256"],
                          branches=len(r["branches"]), branch_sha256=r["branches"]))
    manifest = dict(base_sha256=WEIGHT_SHA, depth=DEPTH, rank=CONFIG["rank"], models=items)
    files[Path("checkpoints.json")] = json.dumps(manifest, indent=2).encode()
    package(dest, files)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--evidence", type=Path)
    cli.add_argument("--adapters", type=Path)
    args = cli.parse_args()
    if args.evidence:
        evidence(args.evidence)
    if args.adapters:
        adapters(args.adapters)

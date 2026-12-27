"""Bundle the standalone report, primary evidence and CPU verification code."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from experiments.ouro_crg_full_sft.common import ARCHIVE, TASKS, atomic
from .protocol import HERE, require
from .release import review

INTRO = """# E1 · CRG 训练顺序实验

用浏览器打开 LoopLoRA-E1.html，可离线切换任务、按训练进度定位、查看逐题回答并导出数据。五页可打印报告在 experiments/ouro_e1_order/report/results.pdf。英文版曲线在同目录的 curves.pdf 与 curves.png。

## 从逐题回答重新计分

将包完整解压，在包含此说明的目录里用 Linux 或 macOS 的 Python 3.11 以上版本执行下列两行。只需标准库。

```bash
python -S -B verify.py
python -S -B -m unittest experiments.ouro_e1_order.test_e1
```

第一条命令先核对 SHA256SUMS，再解压训练与评测记录，使用固定开发题对全部生成文本重新判分，重建四张 CSV 和 Markdown，并核对独立复验的终点生成摘要。运行不会改写发布结果。

## 目录

- experiments/ouro_e1_order/README.md 记录实验及范围。plan 是原方案、3,000 个批次与 269 行观测表。checks 保留预检，review.md 汇总复核。
- experiments/ouro_e1_order/report 包含报告、四张结果表、权重审计、终点生成复验与 records.zip。后者内有 6,000 步训练更新和 66,304 条独立开发集回答。
- inputs/crg 仅包含 E1 使用的 train 和 dev。原仓库中用于离线核验及源码对照的文件在 looplora 和 experiments 下。
- 本包不含数 GB 的权重和临时优化器状态。重新训练请使用完整仓库 motivation 分支，参照[包内复现说明](experiments/ouro_e1_order/REPRODUCE.md)。
"""

CHECK = '''"""Check the downloaded E1 evidence on CPU."""
import hashlib
import os
from pathlib import Path
from experiments.ouro_e1_order.release import review

root = Path(__file__).resolve().parent
for line in (root/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
    expected, name = line.split("  ", 1)
    with (root/name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Changed file: {name}")
os.environ["E1_INPUT_ROOT"] = str(root/"inputs")
result = review(root/"experiments/ouro_e1_order/report", False, None)
print("Verified 6,000 updates and 66,304 dev predictions.")
print(result.final[-1])
'''


def create(dest):
    repo = HERE.parents[1]
    files = {Path("README.md"): INTRO.encode(), Path("verify.py"): CHECK.encode()}
    with TemporaryDirectory() as tmp:
        viewer = Path(tmp)/"LoopLoRA-E1.html"
        review(HERE/"report", False, viewer)
        files[Path(viewer.name)] = viewer.read_bytes()
    selected = [*HERE.glob("*.py"), HERE/"viewer.html",
                *HERE.glob("plan/*"), *HERE.glob("checks/*.json"), *HERE.glob("report/*"), ARCHIVE]
    for name in ("__init__", "common", "model", "train", "decode", "parity",
                 "check", "verify_gradients"):
        selected.append(HERE.parent/"ouro_crg_full_sft"/(name+".py"))
    for name in ("__init__", "backends", "crg_scoring", "fast_cache", "run", "training"):
        selected.append(repo/"looplora"/(name+".py"))
    for p in selected:
        require(p.is_file() and not p.is_symlink() and p.stat().st_size < 50_000_000,
                f"Unexpected evidence item: {p}")
        files[p.relative_to(repo)] = p.read_bytes()
    for name in TASKS:
        for split in ("train", "dev"):
            rel = Path("crg")/name/(split+".jsonl")
            files[Path("inputs")/rel] = (Path(os.environ["E1_INPUT_ROOT"])/rel).read_bytes()
    from experiments.motivation_bundle import add_documents
    add_documents(files, HERE)
    files[Path("SHA256SUMS")] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {p.as_posix()}\n"
        for p, data in sorted(files.items())).encode()
    with atomic(dest) as tmp, ZipFile(tmp, "w") as z:
        for p, data in sorted(files.items()):
            item = ZipInfo(f"LoopLoRA-E1/{p.as_posix()}")
            item.external_attr = 0o100644 << 16
            z.writestr(item, data, ZIP_DEFLATED)
    print(dest, len(files), dest.stat().st_size)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    create(cli.parse_args().destination)

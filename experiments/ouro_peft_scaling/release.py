"""Rebuild all numeric results from immutable receipts without torch or network access."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ouro_crg_full_sft.common import read, sha, write
from experiments.ouro_peft_order.archive import unpack, write_zip
from .audit import audit
from .events import check_logs
from .prefix import is_initial
from .protocol import ARMS, HERE, MIX, TASKS, jobs, marks, require, run
from .report import export, read_series, tables


def evidence(root):
    names = [Path("lengths.json.gz"), Path("weights.json")]
    extended = is_initial(read(root/"train"/MIX/"manifest.json"))
    if extended:
        names += [Path("continuity.json"), Path("train")/MIX/"continuation.json"]
    for arm in ARMS:
        folder = Path("train")/arm
        names.append(folder/"manifest.json")
        names.extend(folder/f"{g:04}.json" for g in marks(arm))
    for arm, b, g in jobs():
        for t in TASKS:
            for kind, suffix in (("dev", ".jsonl.gz"), ("replay", ".json.gz")):
                folder = Path(kind)/arm/f"{g:04}"
                names.extend([folder/f"{t}.json", folder/(t+suffix)])
    require(len(names) == len(set(names)) == (982 if extended else 980), "Incorrect archive manifest")
    present = {p.relative_to(root) for kind in ("train", "dev", "replay")
               for p in (root/kind).rglob("*") if p.is_file() and not p.name.startswith(".")}
    require(present == {name for name in names if len(name.parts) > 1},
            "Unexpected or missing raw records")
    return {name: root/name for name in names}


def generate(root, logs, dest, archive=False):
    stats, volumes, shares, scores, answers = audit(root)
    stats["events"] = check_logs(root, logs)
    records = evidence(root)
    stats["files"] = len(records)
    data = tables(volumes, shares, scores, answers)
    export(dest, data)
    read_series(dest)
    write(dest/"audit.json", stats)
    if archive:
        write_zip(dest/"records.zip", records)
        write_zip(dest/"events.zip", {p.name: p for p in logs.glob("*.log")})
    return stats


def verify(folder):
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        counts = unpack(folder/"records.zip", base/"run"), unpack(folder/"events.zip", base/"logs")
        result = base/"report"
        stats = generate(base/"run", base/"logs", result)
        require(counts == (stats["files"], stats["events"]["files"]), "Archive size mismatch")
        require(stats == read(folder/"audit.json"), "Invalid audit")
        for path in result.iterdir():
            require(sha(path) == sha(folder/path.name), f"Reconstruction mismatch {path.name}")
        return stats


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("action", choices=("build", "verify"))
    cli.add_argument("--dest", type=Path, default=HERE/"report")
    cli.add_argument("--logs", type=Path)
    args = cli.parse_args()
    if args.action == "build":
        generate(run(), args.logs or run().parent/"logs", args.dest, archive=True)
    actual = verify(args.dest)
    print(actual["total"], actual["dev"], actual["events"]["files"], "logs")

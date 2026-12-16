"""Build or independently reconstruct the published tables from raw records."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ouro_crg_full_sft.common import read, sha, write
from .archive import event_summary, unpack, write_zip
from .audit import audit
from .protocol import HERE, require, run
from .report import html, markdown
from .tables import derive


def generate(root, logs, dest, viewer=None, package=False):
    stats, answers, scores, dev, files = audit(root)
    stats["events"] = event_summary(root, logs)
    stats["record_files"] = len(files)
    tables = derive(answers, scores)
    tables.export(dest)
    write(dest/"audit.json", stats)
    (dest/"summary.md").write_text(markdown(tables, stats), encoding="utf-8")
    if viewer:
        viewer.parent.mkdir(parents=True, exist_ok=True)
        viewer.write_text(html(tables, stats, answers, dev), encoding="utf-8")
    if package:
        write_zip(dest/"records.zip", {p.relative_to(root): p for p in files})
        write_zip(dest/"events.zip", {p.name: p for p in logs.glob("*.log")})
    return stats, tables


def review(dest, viewer=None):
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        count = unpack(dest/"records.zip", temp/"run")
        events = unpack(dest/"events.zip", temp/"logs")
        results = temp/"checked"
        stats, tables = generate(temp/"run", temp/"logs", results, viewer=viewer)
        require(stats["record_files"] == count and stats["events"]["logs"] == events,
                "Archive membership")
        require(read(dest/"audit.json") == stats, "Audit summary")
        require({p.name for p in results.glob("*.csv")} == {p.name for p in dest.glob("*.csv")},
                "CSV table names")
        for p in results.iterdir():
            require(sha(p) == sha(dest/p.name), f"Reconstruction differs: {p.name}")
    return stats, tables


def main():
    cli = ArgumentParser()
    cli.add_argument("action", choices=("build", "verify"))
    cli.add_argument("--dest", type=Path, default=HERE/"report")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--logs", type=Path)
    cli.add_argument("--html", type=Path)
    args = cli.parse_args()
    if args.action == "build":
        root = args.root or run()
        stats, tables = generate(root, args.logs or root.parent/"logs",
                                 args.dest, viewer=args.html, package=True)
    else:
        stats, tables = review(args.dest, args.html)
    print(stats["steps"], "updates,", stats["dev"]["generations"], "answers,",
          stats["dev"]["replayed_texts"], "independent endpoint texts")
    for r in tables.summary:
        print(r["arm"], r["A_correct"], r["F_correct"], r["A_pct"], r["F_pct"])


if __name__ == "__main__":
    main()

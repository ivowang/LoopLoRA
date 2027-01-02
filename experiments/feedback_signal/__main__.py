"""核验 GRPO 组内奖励和训练量，或仅凭三张匿名计数表复算。"""

import argparse
import csv
from io import StringIO
from pathlib import Path

from experiments.order_scale.design import EXTRA, ORDERS, SEEDS
from experiments.posttraining.common import atomic
from .ledger import TEXT
from .metrics import require
from .report import reports
from .schema import DOC, DOM, FIELDS, MAIN


def read_counts(root):
    data = {}
    for name, fields in FIELDS.items():
        with (root / "counts" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == list(fields), f"Unexpected {name} header")
            data[name] = []
            for row in reader:
                require(None not in row and None not in row.values(), f"Incomplete {name} row")
                data[name].append({k: v if k in TEXT else int(v) for k, v in row.items()})
    return data


def row_order(row):
    labels = ("all", *DOM, *MAIN, *ORDERS[1:], *EXTRA.values())
    keys = (
        "seed",
        "objective",
        "steps",
        "domain",
        "left",
        "order",
        "schedule",
        "position",
        "quarter",
        "block",
        "end_step",
    )
    return tuple(labels.index(row[k]) if row[k] in labels else row[k] for k in keys if k in row)


def csv_bytes(name, rows):
    head = (
        "seed",
        "n_seeds",
        "objective",
        "order",
        "steps",
        "schedule",
        "left",
        "right",
        "domain",
        "position",
        "orders",
        "quarter",
        "first",
        "last",
        "groups",
        "distinct_groups",
        "responses",
    )
    fields = FIELDS.get(name) or [k for k in head if k in rows[0]] + [
        k for k in rows[0] if k not in head
    ]
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=row_order):
        writer.writerow(
            {
                k: f"{v:.8f}".rstrip("0").rstrip(".") if isinstance(v, float) else v
                for k, v in row.items()
            }
        )
    return stream.getvalue().encode("utf-8")


def publish(root, data, check, plots):
    tables = reports(data)
    require(
        "positions" in tables or not (root / "tables/positions.csv").exists(),
        "Directory contains results from a different scope. Use a separate review folder.",
    )
    outputs = {
        Path(folder) / f"{name}.csv": csv_bytes(name, rows)
        for folder, source in (("counts", data), ("tables", tables))
        for name, rows in source.items()
    }
    if plots:
        from .figures import render

        outputs.update({Path("figures") / name: png for name, png in render(tables).items()})
    for rel, content in outputs.items():
        target = root / rel
        if check:
            require(
                target.is_file() and target.read_bytes() == content, f"Missing or stale {rel.name}"
            )
        else:
            with atomic(target) as tmp:
                tmp.write_bytes(content)
    action = "核对" if check else "生成"
    print(
        f"已{action} {len(data)} 张匿名计数表、{len(tables)} 张汇总表"
        + ("和 2 幅图" if plots else "")
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="读取封存的训练日志和重判回执")
    extract.add_argument(
        "--main-seed", type=int, choices=SEEDS, help="仅核对该种子 192 步 MCI、RR 和 MIX"
    )
    extract.add_argument("--with-sft", action="store_true", help="单种子核对时同时读取配对的 SFT")
    rebuild = sub.add_parser("rebuild", help="仅读取公开计数表")
    rebuild.add_argument("--input", type=Path, default=DOC, help="含 counts 子目录的目录")
    for command in (extract, rebuild):
        command.add_argument("--output", type=Path, help="结果目录")
        command.add_argument("--no-plots", action="store_true", help="只处理 CSV")
        command.add_argument("--check", action="store_true", help="核对文件内容，不写入")
    args = parser.parse_args(argv)
    if args.command == "extract":
        from .source import extract as collect

        data = collect(args.main_seed, args.with_sft)
        default = DOC / f"review-{args.main_seed}" if args.main_seed else DOC
    else:
        data = read_counts(args.input)
        default = args.input
    publish(args.output or default, data, args.check, not args.no_plots)


if __name__ == "__main__":
    main()

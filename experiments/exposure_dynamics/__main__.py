"""重建或核验 Ouro × CRG 的同题分解。"""

import argparse
from pathlib import Path

from .report import emit, read_tables, reports
from .schema import DOC


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-zip", action="store_true", help="重新核对原机逐题归档")
    parser.add_argument("--check", action="store_true", help="只核对，不改写")
    parser.add_argument("--no-plots", action="store_true", help="只生成或核对 CSV")
    parser.add_argument("--output", type=Path, default=DOC, help="输出目录")
    args = parser.parse_args(argv)
    if args.from_zip:
        from .source import frequencies

        data = frequencies()
    else:
        data = read_tables(DOC / "tables")
    tables = reports(data)
    emit(args.output / "tables", {**data, **tables}, args.check)
    if not args.no_plots:
        from .figures import draw

        draw(args.output / "figures", tables, args.check)
    action = "核对" if args.check else "生成"
    print(f"已{action} {len(data) + len(tables)} 张表" + ("" if args.no_plots else "和 3 幅图"))


if __name__ == "__main__":
    main()

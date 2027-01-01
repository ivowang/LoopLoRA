"""Prepare or verify the public evaluation data outside the source checkout."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..common import atomic
from .acquire import LOCK, require, sources, valid
from .prepare import build, encode_manifest, records, verify_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fetch", action="store_true", help="Retrieve any missing or changed raw files")
    group.add_argument(
        "--verify", action="store_true", help="Verify local files without rebuilding or downloading"
    )
    parser.add_argument("--output", type=Path, help="Default is $PS_DATA/external")
    parser.add_argument("--source-root", type=Path, help="Parent of raw/. Defaults to the output directory.")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 17))
    args = parser.parse_args()
    if not args.output and not os.getenv("PS_DATA"):
        parser.error("Set PS_DATA or pass --output.")
    out = (args.output or Path(os.environ["PS_DATA"]) / "external").resolve()
    pinned = Path(__file__).with_name("manifest.json").read_bytes()
    expected = json.loads(pinned)
    require(expected["sources"] == LOCK, "Source lock differs from the committed manifest")
    src = sources(args.source_root or out, args.fetch, args.workers)
    manifest = out / "manifest.json"
    if not args.verify:
        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out, prefix=".public-") as tmp:
            staging = Path(tmp)
            built = encode_manifest(build(staging, src))
            require(built == pinned, "Generated files differ from the pinned release")
            for record in records(expected):
                dest = out / record["path"]
                if not valid(dest, record):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    (staging / record["path"]).replace(dest)
            with atomic(manifest) as path:
                path.write_bytes(built)
    require(manifest.read_bytes() == pinned, "Local manifest differs from the committed file")
    verify_artifacts(out, expected)
    print(
        f"Verified {len(src)} sources and {expected['suite_rows']} rows in {len(expected['suites'])} suite files, plus {len(expected['supplemental'])} supplemental files."
    )


if __name__ == "__main__":
    main()

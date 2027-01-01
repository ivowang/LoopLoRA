"""Re-decode native development panels in a separate vLLM process and workspace.

A quality check only. The report never uses these replacement predictions.
"""

import argparse
from contextlib import contextmanager
import os

from .common import root
from .records import DEV, read, panel_scores, uncompress
from .report import coverage, emit


def expected():
    return {k for k in coverage() if k[1:3] == (4, "dev")}


@contextmanager
def separate_workspace():
    base = root().resolve(strict=True)
    folder = base / "native-redecode"
    if folder.is_symlink() or base.name == folder.name:
        raise ValueError("Invalid audit workspace")
    folder.mkdir(exist_ok=True)
    for name in ("runs", "corpus"):
        source = base / name
        link = folder / name
        try:
            link.symlink_to(source, target_is_directory=True)
        except FileExistsError:
            pass
        if not link.is_symlink() or link.resolve(strict=True) != source.resolve(strict=True):
            raise ValueError("Unexpected source of weights or data")
    target = folder / "eval"
    if target.is_symlink():
        raise ValueError("Unsafe destination")
    target.mkdir(exist_ok=True)
    if target.resolve() == (base / "eval").resolve() or any(x.is_symlink() for x in target.rglob("*")):
        raise ValueError("Evaluation outputs must be independent")
    before = os.environ["PS_ROOT"]
    try:
        os.environ["PS_ROOT"] = str(folder)
        yield folder
    finally:
        os.environ["PS_ROOT"] = before


def draw(points):
    base = root()
    if len(points) != len(set(points)) or any(
        (p, 4, "dev", k) not in expected()
        or not (base / "eval" / p / "d4" / "dev" / k / "complete.json").is_file()
        for p in points
        for k in DEV
    ):
        raise ValueError("Only completed original panels can be repeated")
    from .evaluate import run

    with separate_workspace():
        run(points, ["dev"], 4, "both", None)


def compare(before, first, after, second):
    changed = stops = labels = loss = gain = 0
    for a, x, b, y in zip(before, first, after, second, strict=True):
        if len({(r["uid"], r["sample"]) for r in (a, x, b, y)}) != 1:
            raise ValueError("Mismatched question or generation")
        changed += int(a["ids"] != b["ids"])
        stops += int(a["end"] != b["end"])
        labels += int(x["status"] != y["status"])
        gain += int(y["score"] > x["score"])
        loss += int(y["score"] < x["score"])
    return dict(
        n=len(before),
        tokens_changed=changed,
        stops_changed=stops,
        statuses_changed=labels,
        scores_changed=gain + loss,
        gained=gain,
        lost=loss,
    )


def audit(complete=False):
    output = []
    for point, d, mode, suite in sorted(expected()):
        folders = [
            base / "eval" / point / "d4" / "dev" / suite for base in (root(), root() / "native-redecode")
        ]
        if not all((p / "complete.json").is_file() for p in folders):
            if complete:
                raise ValueError(f"Missing native repeat for {point}, {suite}")
            continue
        if folders[0].samefile(folders[1]) or any(
            (folders[0] / name).samefile(folders[1] / name)
            for name in ("generations.json.gz", "scores.json.gz")
        ):
            raise ValueError("Expected two distinct output files")
        a, b = [read(p / "generated.json")["settings"] for p in folders]
        if a != b:
            raise ValueError("Re-decode settings differ")
        decoded = []
        for folder in folders:
            rows, totals = panel_scores(folder)
            decoded.extend([uncompress(folder / "generations.json.gz"), rows])
        changes = compare(*decoded)
        output.append(
            dict(
                point=point,
                depth=d,
                mode=mode,
                suite=suite,
                **changes,
                tokens=totals["tokens"],
                generate_s=totals["generate_s"],
                judge_s=totals["judge_s"],
                draw_sha=totals["draw_sha"],
                score_sha=totals["score_sha"],
            )
        )
    if complete:
        if len(output) != 52 or sum(x["n"] for x in output) != 7605:
            raise ValueError("Incomplete repeat")
        emit("native-redecode", output)
    print(
        "panels",
        len(output),
        {
            k: sum(x[k] for x in output)
            for k in ("n", "tokens_changed", "stops_changed", "scores_changed", "statuses_changed")
        },
        flush=True,
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--points", nargs="+")
    group.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    if args.points:
        draw(args.points)
    else:
        audit(args.complete)

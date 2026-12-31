"""Check an exported tree and materialize compact, non-overlapping historical views."""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess

from .prepare import REF, ROOT

DOCS = ROOT / "docs/studies/motivation-handoff"
TAGS = {"ouro-crg": 10, "ouro-trace": 8, "inkling-crg": 10, "inkling-trace": 8}
BUDGETS = tuple(1000 * 2**i for i in range(9))
PREFIX = (4000, 16000, 64000, 128000, 256000)
TABLES = Path("docs/motivation/tables")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def pinned(path):
    return git("show", f"{REF}:{path}").decode()


def tree():
    result = {}
    for line in git("ls-tree", "-rz", REF).split(b"\0"):
        if line:
            info, name = line.decode().split("\t")
            mode, kind, oid = info.split()
            if kind != "blob":
                raise ValueError(name)
            result[Path(name)] = (mode, oid)
    return result


def compare_export(root, expected):
    files = {p.relative_to(root) for p in root.rglob("*") if p.is_symlink() or p.is_file()}
    if files != expected.keys():
        raise ValueError(f"Different paths: {sorted(files ^ expected.keys())[:5]}")
    for rel, (mode, oid) in expected.items():
        p = root / rel
        is_link = p.is_symlink()
        if is_link != (mode == "120000") or not p.exists():
            raise ValueError(f"Link or target differs: {rel}")
        data = os.readlink(p).encode() if is_link else p.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(f"Content differs: {rel}")
    return len(files)


def history(read=pinned):
    """Recompute means from seen task rows, joining archived immediate and final observations."""
    def load(name):
        return list(csv.DictReader(io.StringIO(read(TABLES / name))))

    means = load("means.csv")
    key = lambda r: (r["tag"], int(r["budget"]), int(r["k"]))
    full = {(t, b, k) for t, k in TAGS.items() for b in BUDGETS}
    prefix = {("ouro-crg", b, k) for b in PREFIX for k in range(1, 11)}
    if len(means) != len(full | prefix) or set(map(key, means)) != full | prefix:
        raise ValueError("Incomplete or duplicate historical pairs")
    out = {"exposure": [], "task-count": [], "tasks": [], "prefix-tasks": []}
    scores = {}
    for tag, total in TAGS.items():
        for item in load(f"{tag}/tasks.csv"):
            if item["tag"] != tag:
                raise ValueError(tag)
            scores.setdefault(key(item), []).append(item)
    if scores.keys() != full | prefix:
        raise ValueError("Unpaired tasks")
    for m in means:
        tag, budget, k = anchor = key(m)
        rows = sorted(scores[anchor], key=lambda x: int(x["position"]))
        if ([int(r["position"]) for r in rows] != list(range(1, TAGS[tag] + 1))
                or len({r["task"] for r in rows}) != TAGS[tag]
                or any(int(r["seen"]) != int(i < k) for i, r in enumerate(rows))):
            raise ValueError(f"Task positions: {anchor}")
        seen = rows[:k]
        if anchor in full and int(m["examples"]) != budget:
            raise ValueError("Exposure mismatch")
        if anchor in prefix and int(m["examples"]) * 10 != budget * k:
            raise ValueError("Prefix exposure mismatch")
        outrow = {x: m[x] for x in ("tag", "budget", "k", "examples", "steps", "target_tokens")}
        for method in ("mixed", "inflora", "plain"):
            fields = [""] if method == "mixed" else ["", "_immediate", "_final"]
            for suffix in fields:
                field = method + suffix
                name = field if suffix or method == "mixed" else field + "_current"
                outrow[name] = m[f"seen_{field}"]
                if method == "plain" and tag != "ouro-crg":
                    if outrow[name] or any(r[field] for r in seen):
                        raise ValueError("Nonexistent sequential LoRA result")
                    continue
                avg = fmean(float(r[field]) for r in seen)
                if not math.isclose(avg, float(outrow[name]), rel_tol=0, abs_tol=1e-10):
                    raise ValueError(f"Macro mismatch: {anchor}, {field}")
                if anchor in full and suffix == "_final" and any(r[field] != r[method] for r in seen):
                    raise ValueError("Terminal score differs")
        if anchor in full:
            out["exposure"].append({x: y for x, y in outrow.items() if not x.endswith("_current")})
            cols = ("tag", "budget", "position", "task", "metric", "rows", "mixed",
                    "inflora_immediate", "inflora_final", "plain_immediate", "plain_final")
            out["tasks"].extend({x: r[x] for x in cols} for r in rows)
        if anchor in prefix:
            out["task-count"].append(outrow)
            for row in seen:
                i = int(row["position"])
                detail = {x: row[x] for x in ("tag", "budget", "k", "examples", "position", "task",
                                                "metric", "rows", "mixed")}
                for arm in ("inflora", "plain"):
                    detail[f"{arm}_current"] = row[arm]
                    for field, stage in (("immediate", i), ("final", TAGS[tag])):
                        # Each cell must refer back to the same task and exact stage checkpoint.
                        ref = next(r for r in scores[tag, budget, stage] if int(r["position"]) == i)
                        col = f"{arm}_{field}"
                        if (row["task"] != ref["task"] or row[col] != ref[arm] or
                                row[col + "_model"] != ref[arm + "_model"]):
                            raise ValueError(f"Stage link: {anchor}, {i}, {col}")
                        detail[col] = row[col]
                out["prefix-tasks"].append(detail)
    return out


def gallery(folder, check):
    """Keep a small overview on main using exactly the original, regenerated PNGs."""
    paths = ["ouro-crg/means.png", "ouro-crg/prefix-extra.png", "ouro-crg/prefix.png"]
    paths += [f"{tag}/mean-inflora.png" for tag in TAGS if tag != "ouro-crg"]
    for name in paths:
        content = git("show", f"{REF}:docs/motivation/figures/{name}")
        path = folder / name
        if check:
            if not path.is_file() or path.read_bytes() != content:
                raise ValueError(f"Figure differs: {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    print("Original figures", len(paths))


def emit_csv(path, rows, check):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = f.getvalue().encode()
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"Stale report: {path.name}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    print(path.name, len(rows), "rows", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, help="Tree after rebuilding the report and figures")
    cli.add_argument("--check", action="store_true", help="Verify the public views without rewriting")
    args = cli.parse_args()
    if args.reference:
        print("Matching Git entries", compare_export(args.reference, tree()))
    for item, records in history().items():
        emit_csv(DOCS / "archive" / f"{item}.csv", records, args.check)
    gallery(DOCS / "archive/figures", args.check)

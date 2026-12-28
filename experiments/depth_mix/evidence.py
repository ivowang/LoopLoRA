"""Regrade every raw generation and bind local files to the public numerical archive."""
import argparse
import os
from pathlib import Path

from experiments.long_training_retention.catalog import digest, require, sha
from . import bridge, generate as gen, policy as p, records as rec, independent


def check_receipt(out, spec, hashes):
    record = gen.ref.read(out / "complete.json")
    require(len(hashes) == 10 and record == dict(key=digest(spec), receipt=hashes), "Wrong metadata receipt")
    return digest(record)


def collect(k, label, dev, db, tokenizer, *, spec=None, out=None):
    if spec is None:
        spec = gen.bundle(db, k, label)
    if out is None:
        out = gen.folder(k, label)
    require(spec["k"] == k and spec["label"] == label, "Mismatched row")
    meta = gen.ref.read(out / (db[k, 1]["task"] + ".json"))
    folded = meta["projection_sha256"]
    cells = []
    for i, rows in enumerate(dev, 1):
        original = db[k, i]
        info, _, scores = gen.audit(out, spec, original, rows, tokenizer, folded)
        keep = ("calls", "elapsed", "peak", "hardware", "prompts", "score", "texts", "sha256", "rows_sha256")
        cell = {key: info[key] for key in keep}
        cell.update({key: info["source"][key] for key in ("k", "position", "task", "cap", "ids")})
        cell["meta_sha256"] = sha(out / (cell["task"] + ".json"))
        cell["pass"] = [int(s["value"] == 100) for s in scores]
        for key in ("valid", "tokens", "length"):
            cell[key] = [s[key] for s in scores]
        cell["grades"] = rec.grade_id(cell)
        rec.validate_cell(cell, original)
        cells.append(cell)
    code = check_receipt(out, spec, [x["meta_sha256"] for x in cells])
    return dict(spec=spec, projection_sha256=folded, receipt=code, cells=cells)


def run(output=rec.FILE, ready=False):
    from transformers import AutoTokenizer
    dev, db = gen.inputs()
    tokenizer = AutoTokenizer.from_pretrained(os.environ["LOOPLORA_OURO_SNAPSHOT"], trust_remote_code=True,
                                              local_files_only=True)
    ref = p.reference()
    checks = None if ready and not independent.path().exists() else independent.load()
    archive = dict(tasks=ref["tasks"], source=p.ORIGINAL, schedule=ref["schedule"], independent=checks,
                   decoder=digest(ref["decoder"]), rows=[])
    for k, label in sorted(p.jobs()):
        if ready and not (gen.folder(k, label) / "complete.json").exists():
            continue
        row = collect(k, label, dev, db, tokenizer)
        if checks is not None:
            independent.match(checks["hashes"], k, label, row["projection_sha256"])
        archive["rows"].append(row)
        if label in (p.CURRENT, p.OLD):
            diffs = [rec.compare(x, db[k-int(label == p.OLD), i]) for i, x in enumerate(row["cells"], 1)]
            print("endpoint", k, label, "same rows", sum(x["same_rows"] for x in diffs),
                  "flips", sum(x["flips"] for x in diffs))
        print("audited", len(archive["rows"]), k, label, row["receipt"][:12], flush=True)
    if ready:
        print("Partial audit only. No archive written.")
        return
    from experiments.long_training_retention.measure import unpack
    def loader(k, label, i):
        cell = lookup[k, label]["cells"][i-1]
        raw = (gen.folder(k, label) / (cell["task"] + ".jsonl.gz")).read_bytes()
        return unpack(dict(cell, rows=256), raw)
    lookup = {(r["spec"]["k"], r["spec"]["label"]): r for r in archive["rows"]}
    archive["prefixes"] = bridge.trace(loader)
    rec.save(output, rec.encode(archive))
    print("Validated", len(archive["rows"])*2560, "answers", sha(output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=rec.FILE)
    cli.add_argument("--ready", action="store_true")
    cli.add_argument("--cpu-folds", action="store_true")
    args = cli.parse_args()
    if args.cpu_folds:
        independent.run()
    else:
        run(args.output, args.ready)

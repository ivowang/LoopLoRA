"""Read-only checks of input provenance and actual work behind each reported pair."""
from argparse import ArgumentParser
import csv
import math
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha
from .evidence import ORIGINAL_ENGINE, chain, directory, prepared
from .protocol import GRID, HERE, REPO, TAGS, check, root


def dependencies(tag, *, full=False, archived=False):
    """Recheck shared code as well as the specific native entry points."""
    path = root()/"identity"/f"{tag}.json"
    identity = read(path)
    if archived:
        check(sha(path) == sha(HERE/"preflight"/tag/"dependencies.json"), "Published identity differs")
    check(identity["tag"] == tag, "Source identity not scoped to requested model and data")
    if full:
        from .dependencies import dependency_record
        check(identity == dependency_record(tag), "Code, preflight or snapshot drift")
    else:
        for name, key in identity["sources"].items():
            check(sha(REPO/name) == key, f"Source drift in {name}")
        for name, key in identity["preflight"].items():
            check(sha(root()/"preflight"/tag/name) == key, f"Preflight drift in {name}")
        snapshot = Path(os.environ["LOOPLORA_OURO_SNAPSHOT" if tag.startswith("ouro") else "INKLING_SNAPSHOT"])
        for name, key in identity["snapshot"].items():
            if not name.endswith(".safetensors"):
                check(sha(snapshot/name) == key, f"Model configuration or tokenizer drift in {name}")
    if tag.startswith("inkling"):
        from .inkling_recipe import verify_run
        verify_run(tag)
    return sha(path)


def micro_count(tag, lengths):
    """Replay the row and token caps without importing the GPU microbatcher."""
    ouro = tag.startswith("ouro")
    row_limit = 8 if tag == "inkling-trace" else 16
    padded = 8192 if ouro else 2080
    width = rows = active = total = 0
    for n in lengths:
        check(1 < n <= 2048, "Context length")
        if rows == row_limit or (rows+1)*max(width, n) > padded:
            rows = width = active = 0
        if not rows or (ouro and active+n-1 > 3840):
            active = 0
            total += 1
        active += n-1
        width = max(n,width)
        rows += 1
    return total


def source_for_run(tag, arm, identity, archived):
    path = directory(tag, arm)/"manifest.json"
    manifest = read(path)
    initial = manifest["code"]["engine"] == ORIGINAL_ENGINE
    check(not initial or tag == "ouro-trace", "Unexpected initial engine")
    if not initial:
        return identity
    old = root()/"identity"/"ouro-trace-initial.json"
    if archived:
        check(sha(old) == sha(HERE/"preflight"/tag/"dependencies-initial.json"), "Original identity drift")
    expected = read(root()/"identity"/"ouro-trace.json")
    expected["sources"]["experiments/peft_replication/engine.py"] = ORIGINAL_ENGINE
    check(read(old) == expected, "Unexpected changes beyond GPU allowlist")
    return sha(old)


def accounting(tag, arm, budgets, costs, identity, *, final, archived):
    home = directory(tag,arm)
    verified = chain(tag,arm, recovery=final or arm != "mixed", tensors=True)
    check(set(budgets) <= verified.keys(), "Uncommitted points")
    p, lens = prepared(tag,arm)
    identity = source_for_run(tag, arm, identity, archived)
    init = digest(read(home/"manifest.json"))
    keys, summary, calibrations = [], [], []
    micros = rows = labels = pairs = peak = 0
    cal_seconds = total_seconds = 0.
    last = verified[max(budgets)]["step"]
    for file in sorted((home/"records").glob("*.json")):
        if int(file.stem) > last:
            break
        record = read(file)
        check(record["parent"] == (keys[-1] if keys else init), "Broken chain after verification")
        keys.append(sha(file))
        total_seconds += record["seconds"]
        peak = max(peak,record["peak_bytes"])
        for u in record["updates"]:
            observed = micro_count(tag, (lens[t][i][0] for t,i in p.batches[u["g"]-1]))
            check(u["micro"] == observed, f"Microbatch mismatch at {tag}/{arm}/{u['g']}")
            micros += observed
        c = record["calibration"]
        if c:
            rows += c["rows"]
            labels += c["tokens"]
            pairs += 6*c["micro"]
            cal_seconds += c["seconds"]
            calibrations.append(dict(arm=arm, stage=record["stage"], task=c["task"], update=record["step"],
                                     rows=c["rows"], target_tokens_once=c["tokens"], forward_backward_pairs=6*c["micro"],
                                     rank=c["rank"], retained_trace=c["captured_trace_sum"],
                                     total_trace=c["trace_sum"], svd_retries=len(c["retries"]),
                                     seconds=c["seconds"], record_sha256=keys[-1]))
        n = record["examples"]
        if n not in budgets:
            continue
        cost = costs[arm,n]
        fields = ("updates","target_tokens","microbatches","calibration_rows",
                  "calibration_targets_once","calibration_forward_backward_pairs")
        values = (record["step"],record["tokens"],micros,rows,labels,pairs)
        check(values == tuple(int(cost[k]) for k in fields), "Observed work differs from locked input plan")
        check(record == verified[n] and 0 <= cal_seconds < total_seconds and math.isfinite(total_seconds),
              "Inconsistent snapshot")
        summary.append(dict(arm=arm, examples=n, **dict(zip(fields,values,strict=True)),
                            committed_seconds=total_seconds, calibration_seconds=cal_seconds,
                            peak_allocated_bytes=peak, dependency_sha256=identity,
                            manifest_sha256=sha(home/"manifest.json"), record_sha256=keys[-1],
                            model_sha256=record["model"], branches_sha256=digest(record["branches"])))
    check([r["examples"] for r in summary] == list(budgets), "Missing ledger entry")
    return summary,calibrations


def collect(tag, dest, *, final=False, archived=False):
    from .cross_model import points, read_table
    results = points(tag)
    budgets = sorted(results)
    check(budgets and (not final or tuple(budgets)==GRID), "Missing measurements")
    estimates = read_table(HERE/"diagnostics"/tag,"cost")
    costs = {(r["arm"],int(r["examples"])):r for r in estimates}
    scores = read_table(HERE/"report"/tag, "scores")
    models = {(x["arm"], int(x["examples"]), x["model"]) for x in scores}
    identity = dependencies(tag, full=final, archived=archived)
    work, cals = accounting(tag, "mixed", budgets, costs, identity, final=final, archived=archived)
    for n in budgets:
        w,c = accounting(tag, f"cl{n//1000:03d}", [n], costs, identity, final=final, archived=archived)
        work.extend(w)
        cals.extend(c)
    work.sort(key=lambda r:(r["examples"],r["arm"]!="mixed"))
    check(models == {(r["arm"],r["examples"],r["model_sha256"]) for r in work}, "Score from wrong model")
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("training",work), ("calibration",cals)):
        with atomic(dest/f"{name}.csv") as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print(tag, len(work), "models,", len(cals), "calibrations,", sum(x["svd_retries"] for x in cals),
          "fallbacks")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("tag", choices=TAGS)
    cli.add_argument("--final", action="store_true")
    cli.add_argument("--archived", action="store_true", help="Also require the original runtime identity checksums")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    collect(args.tag, args.out or HERE/"report"/args.tag, final=args.final, archived=args.archived)

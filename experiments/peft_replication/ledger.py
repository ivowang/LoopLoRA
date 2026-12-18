"""Read-only checks of input provenance and actual work behind each reported pair."""
from argparse import ArgumentParser
import csv
import hashlib
import math
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import atomic, digest, read, sha
from .evidence import ORIGINAL_ENGINE, chain, directory, prepared
from .protocol import GRID, HERE, REPO, SEED, TAGS, check, root
from .variant import archive_name, check_destination, native_ouro, report_dir


def dependencies(tag, *, full=False, archived=False):
    """Recheck shared code as well as the specific native entry points."""
    if native_ouro(tag):
        from .ouro_native import verify
        return verify(archived=archived, full=full)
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


def micro_count(tag, lengths, *, native=False):
    """Replay the row and token caps without importing the GPU microbatcher."""
    ouro = tag.startswith("ouro")
    row_limit = 8 if tag == "inkling-trace" else 16
    padded = 8192 if ouro else 2080
    width = rows = active = total = 0
    for n in lengths:
        check(1 < n <= 2048, "Context length")
        if rows == row_limit or (rows+1)*max(width, n) > padded:
            rows = width = active = 0
        if not rows or (ouro and not native and active+n-1 > 3840):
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


def verify_replay(tag, arm, record):
    """Link a published fallback replay to its training receipt and frozen history."""
    from experiments.ouro_peft_scaling.stable import svd_rows
    import torch

    home = directory(tag,arm)
    stage = record["stage"]
    path = HERE/"diagnostics"/archive_name(tag)/f"{arm}-{stage:02d}-replay.json"
    report = read(path)
    records = home/"records"
    c = record["calibration"]
    if tag == "ouro-trace":
        from .calibration_replay import column_hash
        script = "native_calibration.py" if native_ouro(tag) else "calibration_replay.py"
        matrices = 48
    else:
        from .inkling_calibration import column_hash
        script, matrices = "inkling_calibration.py", 24
    if script != "calibration_replay.py":
        check(tag in TAGS and report["loader"] == sha(HERE/"calibration_replay.py") and
              report["identity"] == sha(HERE/"preflight"/archive_name(tag)/"dependencies.json"),
              "Detached native replay loader or training identity")
    check(report["exact"] is True and report["code"] == sha(HERE/script) and
          report["principal_calls"] == c["micro"]+1 and
          record["tag"] == tag and record["arm"] == arm and c["retries"] and
          report["seed"] == SEED*1009+stage+7 and
          all(report[k] == record[k] for k in ("tag","arm","stage","step","branches")) and
          all(report[k] == c[k] for k in ("task","rows","tokens")) and
          report["record"] == sha(records/f"{record['step']:06}.json"), "Detached fallback replay")
    tip = report["snapshot"]
    anchor = records/f"{tip['step']:06}.json"
    check(sha(anchor) == tip["record"] and read(anchor)["restart"] == tip["sha256"] and
          tip["signature"] == record["signature"], "Replay recovery source")
    live = read(home/"latest.json")
    check(record["step"] <= tip["step"] <= live["step"] <= read(home/"manifest.json")["total"],
          "Check frozen history")
    state = home/"resume"/f"{live['step']:06}.pt"
    check(sha(state) == live["sha256"], "Final recovery image")
    history = torch.load(state,weights_only=True,map_location="cpu")["history"]
    check(len(history) == report["matrices"] == matrices and all(len(h) >= stage for h in history) and
          column_hash([h[stage-1] for h in history]) == report["columns_sha256"],
          "Replayed Fisher columns not preserved")
    base = root()/"diagnostics"/tag/"calibration"/arm/f"{stage:02d}"
    replay = next((f for f in sorted(base.glob("*/replay.json")) if sha(f) == sha(path)), None)
    check(replay is not None, "Missing local replay capture")
    for original, entry in zip(c["retries"],report["replayed_fallbacks"],strict=True):
        call = entry["call"]
        width = 2048 if tag=="ouro-trace" else 2304
        rows = 48 if call == 1 else (24 if call == report["principal_calls"] else 72)
        check(1 <= call <= report["principal_calls"] and 0 <= entry["index"] < matrices and
              entry["shape"] == [rows,width] and entry["rank"] == 24 and
              all(entry[k] == v for k,v in original.items()), "Fallback metadata")
        raw = replay.parent/entry["file"]
        check(sha(raw) == entry["sha256"], "Fallback capture")
        data = torch.load(raw,weights_only=True,map_location="cpu")
        for key, field in (("matrix","input_sha256"),("kept","output_sha256")):
            check(hashlib.sha256(data[key].numpy().tobytes()).hexdigest() == entry[field], "Fallback bytes")
        value, meta = svd_rows(data["matrix"],entry["rank"])
        # Reducing squared norms with different CPU thread counts changes the last
        # FP64 bits. The saved input and the retained FP32 matrix must still match.
        check(list(data["matrix"].shape) == entry["shape"] and entry["scale"] == meta["scale"] and
              all(math.isclose(entry[k], v, rel_tol=1e-12, abs_tol=1e-12) for k,v in meta.items())
              and torch.equal(data["kept"],value),
              "Non-identical repeated CPU SVD")
    return sha(path)


def pilot_prefix(tag, arm, updates):
    """The serial pilot switches tasks after update 1, the mixed pilot replays update 2."""
    mixed = arm == "mixed"
    pilot = read(root()/"preflight"/tag/("mixed.json" if mixed else "cl.json"))
    prefix = pilot["batches"][:2 if mixed else 1]
    check(updates[0]["init"] == pilot["initial"], "Pilot and formal initialization differ")
    if mixed:
        check(pilot["batches"][2] == prefix[1], "Pilot restore failed")
    for step, ref in enumerate(prefix,1):
        check(set(ref) == {"ce","tokens","norm","reg","micro"} and
              updates[step-1]["g"] == step and all(updates[step-1][k] == v for k,v in ref.items()),
              f"Initial pilot prefix differs at {tag}/{arm}/{step}")


def accounting(tag, arm, budgets, costs, identity, *, final, archived):
    home = directory(tag,arm)
    verified = chain(tag,arm, recovery=final or arm != "mixed", tensors=True)
    check(set(budgets) <= verified.keys(), "Uncommitted points")
    p, lens = prepared(tag,arm)
    identity = source_for_run(tag, arm, identity, archived)
    init = digest(read(home/"manifest.json"))
    keys, summary, calibrations = [], [], []
    initial = []
    native = native_ouro(tag)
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
            if u["g"] <= 2:
                initial.append(u)
            observed = micro_count(tag, (lens[t][i][0] for t,i in p.batches[u["g"]-1]), native=native)
            check(u["micro"] == observed, f"Microbatch mismatch at {tag}/{arm}/{u['g']}")
            micros += observed
        c = record["calibration"]
        if c:
            rows += c["rows"]
            labels += c["tokens"]
            pairs += 6*c["micro"]
            cal_seconds += c["seconds"]
            replay = (verify_replay(tag,arm,record) if archived and c["retries"]
                      else None)
            calibrations.append(dict(arm=arm, stage=record["stage"], task=c["task"], update=record["step"],
                                     rows=c["rows"], target_tokens_once=c["tokens"], forward_backward_pairs=6*c["micro"],
                                     rank=c["rank"], retained_trace=c["captured_trace_sum"],
                                     total_trace=c["trace_sum"], svd_retries=len(c["retries"]),
                                     seconds=c["seconds"], record_sha256=keys[-1], replay_sha256=replay))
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
    pilot_prefix(tag,arm,initial)
    return summary,calibrations


def common_prefix(previous, current):
    """Compare only the first task, before the shorter run moves on."""
    prev, w0 = previous
    updates, w1 = current
    check(prev and len(prev) < len(updates) and prev == updates[:len(prev)],
          "Different step records on the shared first task")
    shared = sorted(w0.keys() & w1.keys())
    check(all(w0[g] == w1[g] for g in shared), "Different factors at shared first-task steps")
    return dict(matched_updates=len(prev), matched_updates_sha256=digest(prev),
                matched_factor_count=len(shared), matched_factor_steps=" ".join(map(str,shared)),
                matched_factors_sha256=digest([[g,w0[g]] for g in shared]) if shared else None)


def serial_prefixes(tag, calibrations):
    """Adjacent independent budgets have nested first-task batch schedules."""
    rows, previous, preceding = [], None, None
    for c in calibrations:
        if c["stage"] != 1:
            continue
        arm = c["arm"]
        updates, factors, devices = [], {}, set()
        folder = directory(tag,arm)/"records"
        for file in sorted(folder.glob("*.json")):
            record = read(file)
            step = record["step"]
            check(record["stage"] == 1 and len(record["branches"]) == 1, "Wrong first-task record")
            updates.extend(record["updates"])
            factors[step] = record["branches"][0]
            devices.add(record["gpu"])
            if step == c["update"]:
                check(sha(file) == c["record_sha256"], "First stage detached from ledger")
                break
        check(len(updates) == c["update"] and c["update"] in factors, "Missing first stage")
        current = updates, factors
        fields = (common_prefix(previous, current) if previous else
                  dict(matched_updates=None, matched_updates_sha256=None, matched_factor_count=None,
                       matched_factor_steps=None, matched_factors_sha256=None))
        rows.append(dict(arm=arm, task=c["task"], devices=" ".join(sorted(devices)), updates=len(updates),
                         updates_sha256=digest(updates), previous_arm=preceding, **fields))
        previous, preceding = current, arm
    check(rows, "No first stages")
    return rows


def collect(tag, dest, *, final=False, archived=False):
    from .cross_model import points, read_table
    check_destination(tag, dest)
    results = points(tag, folder=report_dir(tag))
    budgets = sorted(results)
    check(budgets and (not final or tuple(budgets)==GRID), "Missing measurements")
    estimates = read_table(HERE/"diagnostics"/archive_name(tag),"cost")
    costs = {(r["arm"],int(r["examples"])):r for r in estimates}
    scores = read_table(report_dir(tag), "scores")
    models = {(x["arm"], int(x["examples"]), x["model"]) for x in scores}
    identity = dependencies(tag, full=final, archived=archived)
    if native_ouro(tag) and archived:
        from .native_generation import binding
        binding(identity, True)
    work, cals = accounting(tag, "mixed", budgets, costs, identity, final=final, archived=archived)
    for n in budgets:
        w,c = accounting(tag, f"cl{n//1000:03d}", [n], costs, identity, final=final, archived=archived)
        work.extend(w)
        cals.extend(c)
    work.sort(key=lambda r:(r["examples"],r["arm"]!="mixed"))
    check(models == {(r["arm"],r["examples"],r["model_sha256"]) for r in work}, "Score from wrong model")
    dest.mkdir(parents=True, exist_ok=True)
    prefixes = serial_prefixes(tag, cals)
    tables = [("training",work), ("calibration",cals), ("prefixes",prefixes)]
    if archived and tag == "inkling-trace":
        from .trace_provenance import receipts, memory_check
        if 1000 in budgets:
            check(memory_check() == read(HERE/"diagnostics"/tag/"placement.json"),
                  "Unverified TRACE memory checks")
        table = receipts(budgets)
        check(models == {(r["arm"],r["examples"],r["model_sha256"]) for r in table},
              "Different evaluation model in TRACE logs")
        tables.append(("placement",table))
    for name, data in tables:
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
    collect(args.tag, args.out or report_dir(args.tag), final=args.final, archived=args.archived)

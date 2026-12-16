"""CPU-only verification of every training receipt, dev answer and endpoint replay."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from experiments.ouro_crg_full_sft.common import WEIGHT_SHA, digest, read, sha, write
from experiments.ouro_e1_order.audit import code_check, rescore
from looplora.crg_scoring import score_crg_example
from .protocol import (
    ARMS, BATCH, DEPTH, HERE, RANK, SKETCH, TASKS, calibration, identity, inputs,
    jobs, method, plans, require, run, source, stride,
)


def valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def decoder(env):
    return digest([identity(env), source([HERE/"evaluate.py", HERE.parent/"ouro_e1_order/evaluate.py",
                                          HERE.parent/"ouro_crg_full_sft/decode.py"])])


def check_calibration(stat, tokens):
    require(stat["readout_passes"] == {"2": 2, "3": 2, "4": 2} and
            stat["tokens"] == tokens and stat["tokens_by_depth"] == dict.fromkeys(("2", "3", "4"), 2*tokens)
            and stat["rank"] == SKETCH and stat["seconds"] > 0, "Calibration counts")
    require(math.isfinite(stat["trace_sum"]) and
            0 < stat["captured_trace_sum"] <= 1.0001 * stat["trace_sum"], "Calibration trace")


def check_train(root, arm, ref, files, weights, partial):
    manifest = root/"train"/arm/"manifest.json"
    data = read(manifest)
    files.add(manifest)
    env = data["environment"]
    code_check(env, ref)
    batches, points = plans()[arm]
    version = identity(env)
    signature = digest([version, arm, [b.identity for b in batches]])
    active = 48 * 2 * RANK * 2048
    require((data["arm"], data["method"], data["version"], data["signature"], data["trainable"]) ==
            (arm, method(arm), version, signature, active), f"Training manifest {arm}")
    counts, steps, checkpoints = Counter(), [], {}
    previous, current = [], WEIGHT_SHA
    all_ids = {}
    ours, n = arm[0] == "o", stride(arm)
    for g, tasks in points.items():
        path = manifest.parent/f"{g:04}.json"
        if partial and not path.exists():
            break
        files.add(path)
        rec = read(path)
        b = batches[g-1]
        require((rec["arm"], rec["step"], rec["tasks"], rec["signature"], rec["parent"],
                 rec["optimizer_step"]) == (arm, g, list(tasks), signature, current, b.local if ours else g),
                f"Snapshot chain {arm} {g}")
        require(rec["peak_bytes"] > 0 and rec["seconds"] > 0 and
                valid_hash(rec["sha256"]) and rec["sha256"] not in checkpoints.values(),
                f"Snapshot identity {arm} {g}")
        branches = rec["branches"]
        require(len(branches) == (1 + (g-1)//n if ours else 1) and all(map(valid_hash, branches))
                and len(set(branches)) == len(branches) and (not ours or branches[:-1] == previous),
                f"Frozen branches {arm} {g}")
        current = checkpoints[g] = rec["sha256"]
        all_ids[g] = branches
        if g % n == 0:
            previous = branches
            require(valid_hash(rec["resume"]), "Missing recovery state")
        else:
            require(rec["resume"] is None, "Unexpected recovery state")
        if ours and g % n == 0:
            stat = rec["calibration"]
            check_calibration(stat, weights["calibration_tokens"][b.task] if weights else stat["tokens"])
            counts.update(calibrations=1, calibration_tokens=stat["tokens"])
        else:
            require(rec["calibration"] is None, "Unscheduled calibration")
        for pos, u in zip(range(len(steps)+1, g+1), rec["updates"], strict=True):
            item = batches[pos-1]
            require((u["step"], u["task"], u["local"], u["batch"], u["tokens"], u["padded"]) ==
                    (pos, item.task, item.local, item.identity, item.tokens, item.padded),
                    f"Batch mismatch {arm} {pos}")
            require(all(math.isfinite(u[k]) and u[k] >= 0 for k in ("ce", "penalty", "grad_norm"))
                    and (ours and pos > n or u["penalty"] == 0), f"Optimizer diagnostics {arm} {pos}")
            counts.update(steps=1, samples=BATCH, target_tokens=item.tokens, padded_tokens=item.padded,
                          positive_penalty_steps=int(u["penalty"] > 0))
            steps.append(u)
    if not partial:
        require(len(steps) == 10*n and counts["target_tokens"] == 288549 * (n//100) and
                counts["calibrations"] == (10 if ours else 0), f"Incomplete training {arm}")
        if ours:
            require(counts["calibration_tokens"] == 23348, "Fisher token count")
        if weights:
            w = weights["arms"][arm]
            require((w["factors_checked"], w["backups_checked"], w["last_step"], w["last_sha256"],
                     w["parameter_count"], len(w["memory_sha256"])) ==
                    (len(points), 10, 10*n, current, active * (10 if ours else 1), 10 if ours else 0),
                    f"Weight audit {arm}")
    result = dict(counts, trainable=active, checkpoints=len(checkpoints),
                  signature=signature, last_checkpoint=current)
    return result, checkpoints, steps, all_ids


def compare_prefix(steps, ids, a, b, limit):
    left, right = steps[a][:limit], steps[b][:limit]
    n = min(len(left), len(right))
    require(all(x["batch"] == y["batch"] for x, y in zip(left, right)), "Bad common prefix")
    result = dict(length=n, matching_factors={})
    for key in ("grad_norm", "ce", "penalty"):
        result["first_difference_"+key] = next((i for i in range(1, n+1)
                                               if left[i-1][key] != right[i-1][key]), None)
    for g in sorted(set(ids[a]) & set(ids[b])):
        if g <= n:
            result["matching_factors"][str(g)] = ids[a][g] == ids[b][g]
    return result


def check_replay(root, arm, g, task, text_rows, ref, rec, files, partial):
    path = root/"replay"/arm/f"{task}.json"
    if partial and not path.exists():
        return False
    files.add(path)
    replay = read(path)
    code_check(replay["environment"], ref)
    require((replay["arm"], replay["step"], replay["task"], replay["source"], replay["depth"],
             replay["ids_sha256"], replay["count"], replay["code"], replay["texts"]) ==
            (arm, g, task, rec["source"], DEPTH, rec["metrics"]["ids_sha256"], 256,
             sha(HERE/"replay.py"), digest([r[0] for r in text_rows])), f"Replay mismatch {arm} {task}")
    return True


def check_dev(root, ref, files, snapshots, partial):
    dev, workers, answers, scores = inputs("dev"), set(), {}, {}
    need = decoder(ref)
    for path in sorted((root/"workers").glob("*.json")):
        worker = read(path)
        env = worker["environment"]
        code_check(env, ref)
        uuid = env["gpu_uuid"]
        require(path.name == f"{need}-{uuid}.json" and worker["decoder"] == need, "Decoder version")
        workers.add(uuid)
        files.add(path)
    for t, rows in dev.items():
        require(len(rows) == 256 and all(score_crg_example(t, r["target"], r) == (True, True)
                                        for r in rows), f"Invalid dev targets {t}")
    totals = Counter()
    with ZipFile(HERE.parent/"ouro_e1_order/report/records.zip") as e1:
        for arm, g, names in jobs():
            folder = root/"dev"/arm/f"{g:04}"
            for name in names:
                point, output = folder/f"{name}.json", folder/f"{name}.jsonl.gz"
                if partial and not point.exists():
                    continue
                files.update((point, output))
                rec = read(point)
                require((rec["arm"], rec["step"], rec["task"], rec["source"], rec["decoder"]) ==
                        (arm, g, name, snapshots[arm, g], need) and rec["gpu"] in workers
                        and rec["seconds"] > 0 and rec["peak_bytes"] > 0, f"Dev mapping {point}")
                stats = rescore(name, dev[name], output)
                require(rec["metrics"] == stats, f"Score mismatch {point}")
                with gzip.open(output, "rt", encoding="utf-8") as f:
                    responses = [[r["prediction"], r["correct"], r["format_valid"],
                                  r["finish_reason"], r["generated_tokens"]] for r in map(json.loads, f)]
                key = arm, g, name
                answers[key], scores[key] = responses, stats
                totals.update(cells=1, generations=len(responses), generated_tokens=stats["generated_tokens"],
                              length_stops=stats["length_stops"])
                if arm == "base":
                    totals.update(base_equal_e1=int(e1.read(output.relative_to(root).as_posix())
                                                    == output.read_bytes()))
                elif g == 10*stride(arm):
                    done = check_replay(root, arm, g, name, responses, ref, rec, files, partial)
                    totals.update(replayed_texts=int(done)*len(responses))
    if not partial:
        require(len(answers) == totals["cells"] == 688 and totals["generations"] == 176128
                and totals["replayed_texts"] == 15360, "Missing dev or replay cells")
    return dict(totals, decoder=need, workers=sorted(workers)), answers, scores, dev


def check_gradients(root, ref, files, snapshots):
    """Optional zero-update measurements on the m1 checkpoint at step 300."""
    paths = list((root/"diagnostics").glob("*.json"))
    if not paths:
        return None
    result = {}
    for strict in (False, True):
        selected, devices = [], set()
        for path in sorted(paths):
            data = read(path)
            if data["deterministic"] is not strict:
                continue
            files.add(path)
            env = data["environment"]
            code_check(env, ref)
            devices.add(env["gpu_uuid"])
            require((data["arm"], data["checkpoint"], data["source"], data["code"],
                     data["optimizer_updates"]) ==
                    ("m1", 300, snapshots["m1", 300], sha(HERE/"numerics.py"), 0),
                    "Gradient diagnostic source")
            require([row["position"] for row in data["batches"]] == [1, 5, 301, 303],
                    "Diagnostic batch order")
            selected.append(data)
        require(len(selected) == len(devices) == 2, "Gradient diagnostic device pair")
        results = {}
        for batches in zip(*(x["batches"] for x in selected), strict=True):
            pos = batches[0]["position"]
            b = plans()["m1"][0][pos-1]
            for item in batches:
                trials = item["trials"]
                require((item["task"], item["padded_width"], item["batch"]) ==
                        (b.task, b.padded//BATCH, b.identity) and len(trials) == 4 and
                        item["unique"] == len({r["sha256"] for r in trials}), "Gradient receipt")
                require(all(valid_hash(r["sha256"]) and 0 <= r["unequal"] <= 1572864 and
                            all(math.isfinite(r[k]) and r[k] >= 0 for k in ("norm", "ce", "relative_l2"))
                            and ((r["sha256"] == trials[0]["sha256"]) ==
                                 (r["unequal"] == 0 and r["relative_l2"] == 0))
                            for r in trials), "Invalid diagnostic measurement")
            group = [t for item in batches for t in item["trials"]]
            results[str(pos)] = dict(count=len(group), distinct_ce=len({x["ce"] for x in group}),
                                     distinct_gradients=len({x["sha256"] for x in group}),
                                     max_intra_gpu_relative_l2=max(x["relative_l2"] for x in group))
        result["strict" if strict else "default"] = dict(gpus=sorted(devices), batches=results)
    require(result["strict"]["gpus"] == result["default"]["gpus"], "Diagnostic devices differ")
    return result


def audit(root, partial=False):
    files, snapshots = set(), {("base", 0): WEIGHT_SHA}
    ref = read(root/"train"/"s1"/"manifest.json")["environment"]
    arms, steps, branches = {}, {}, {}
    weights = None
    if not partial:
        weights = read(root/"weights.json")
        files.add(root/"weights.json")
        require(set(weights["calibration_tokens"]) == set(TASKS) and
                sum(weights["calibration_tokens"].values()) == 23348, "Calibration data")
    calibration(inputs("train"))
    for arm in ARMS:
        stats, checkpoints, steps[arm], branches[arm] = check_train(root, arm, ref, files, weights, partial)
        arms[arm] = stats
        snapshots.update({(arm, g): key for g, key in checkpoints.items()})
    prefix = {a+"_"+b: compare_prefix(steps, branches, a, b, n) for a, b, n in
              (("s1", "o1", 100), ("s3", "o3", 300), ("s1", "s3", 100), ("m1", "m3", 965))}
    devstats, answers, scores, dev = check_dev(root, ref, files, snapshots, partial)
    diagnostic = check_gradients(root, ref, files, snapshots)
    summary = dict(training=arms, prefixes=prefix, diagnostics=diagnostic, dev=devstats, checkpoints=len(snapshots),
                   steps=sum(len(items) for items in steps.values()), weight_audit=weights)
    if not partial:
        require(summary["steps"] == 12000 and len(snapshots) == 139, "Coverage of six trajectories")
        physical = {p for folder in ("train", "dev", "workers", "replay", "diagnostics")
                    for p in (root/folder).rglob("*") if p.is_file()} | {root/"weights.json"}
        require(physical == files, f"Unexpected or missing records {physical ^ files}")
    return summary, answers, scores, dev, files


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report, *_ = audit(args.root or run(), args.partial)
    if args.out:
        write(args.out, report)
    print(report["steps"], report["checkpoints"], report["dev"])

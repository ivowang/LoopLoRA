"""Build a release from a complete run or rederive it offline with the standard library."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.ouro_crg_full_sft.common import read, sha, write
from experiments.ouro_e1_order.audit import code_check
from experiments.ouro_peft_order.archive import unpack
from . import audit, events, overlap, weights
from .protocol import ARMS, CAPS, DEPTH, HERE, TASKS, require, root
from .report import html, markdown
from .tables import build


def preflight(folder, env):
    parent = read(folder/"batches.json")
    require((parent["batches"], parent["target_tokens"], parent["padded_tokens"]) ==
            (3000, 865647, 7337792), "Parent order reconstruction")
    forward = read(folder/"d4.json")
    bptt = read(folder/"bptt-d4.json")
    greedy = read(folder/"greedy-d4.json")
    restore = read(folder/"restore.json")
    for job in (forward, bptt, greedy, restore):
        code_check(job.get("device", job.get("environment")), env)
    require(forward["depth"] == bptt["depth"] == greedy["depth"] == DEPTH, "Probe depth")
    require(forward["api_max_abs_error"] == 0 and forward["restore_identical"], "Forward probe")
    require(len(bptt["gradients_by_round"]) == DEPTH and min(bptt["gradients_by_round"]) > 0
            and bptt["fp32_restored"] == bptt["bf16_synced"] == 267, "BPTT probe")
    require(restore["rng_exact"] and restore["change_of_task"]
            and restore["masters_exact"] == restore["adamw_states_exact"] == 267, "Restore probe")
    require(sorted(x["task"] for x in greedy["checks"]) == sorted(TASKS)
            and all(x["actual"] == x["reference"] and x["count"] == x["matched"] == 50
                    and x["limit"] == CAPS[x["task"]] for x in greedy["checks"]), "Greedy probe")


def checks(work, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("batches.json", "restore.json", "preflight/d4.json",
                 "preflight/bptt-d4.json", "preflight/greedy-d4.json"):
        src = work/"checks"/name
        write(dest/src.name, read(src))
    for arm in ARMS:
        write(dest/f"weights-{arm}.json", read(work/"weights"/f"{arm}.json"))


def evidence(base, folder, review, report, raw, recheck):
    events_file = folder/"events.zip"
    report["events"] = events.event_check(base, events_file)
    preflight(review, read(base/"train/seq/config.json")["environment"])
    report["weights"] = {}
    for arm in ARMS:
        proof = read(review/f"weights-{arm}.json")
        weights.validate(proof, arm, report["final_sha256"][arm])
        if recheck:
            require(weights.inspect(arm) == proof, f"Changed saved model {arm}")
        report["weights"][arm] = proof
    report["checks"] = {p.name: sha(p) for p in sorted(review.glob("*.json"))}
    report["overlap"] = overlap.compare(base, raw)


def write_tables(folder, tables, report):
    tables.save(folder)
    (folder/"summary.md").write_text(markdown(tables, report), encoding="utf-8")


def publish(work, folder, viewer=None, recheck=False):
    folder.mkdir(parents=True, exist_ok=True)
    scores, raw, report = audit.verify(root(), pack=folder/"records.zip")
    checks(work, folder/"checks")
    events.write_logs(work/"logs", folder/"events.zip")
    evidence(root(), folder, folder/"checks", report, raw, recheck)
    tables = build(scores, raw)
    write_tables(folder, tables, report)
    write(folder/"audit.json", report)
    if viewer:
        html(viewer, tables, raw, report)
    return tables


def verify(folder, viewer=None, recheck=False):
    saved = read(folder/"audit.json")
    pack = folder/"records.zip"
    archive = saved["archive"]
    require(sha(pack) == archive["sha256"] and pack.stat().st_size == archive["bytes"],
            "Changed archive")
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        require(unpack(pack, base) == archive["files"], "Archive member count")
        scores, raw, report = audit.verify(base)
        report["archive"] = archive
        evidence(base, folder, folder/"checks", report, raw, recheck)
        require(report == saved, "Audit does not reproduce")
        tables = build(scores, raw)
        write_tables(base, tables, report)
        for name in ("summary.md", "batches.csv", *(k+".csv" for k in vars(tables))):
            require(sha(base/name) == sha(folder/name), f"Published table {name}")
        if viewer:
            html(viewer, tables, raw, report)
        return tables


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "verify"))
    cli.add_argument("--work", type=Path, help="Build input with logs, checks and weights")
    cli.add_argument("--folder", type=Path, default=HERE/"report")
    cli.add_argument("--html", type=Path)
    cli.add_argument("--weights", action="store_true", help="Re-read the local full optimizer states")
    args = cli.parse_args()
    if args.action == "build":
        require(args.work is not None, "Provide --work")
        out = publish(args.work, args.folder, args.html, args.weights)
    else:
        out = verify(args.folder, args.html, args.weights)
    print(json.dumps(out.tasks[-1], indent=2))

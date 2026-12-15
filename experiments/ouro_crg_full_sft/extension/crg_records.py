"""Archive the extra CRG arm, then pair it with the three previously published arms."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
from statistics import mean
import tempfile

from ..analysis import OLD, SEEDS, depth_result, percent
from ..audit import audit_seed, audit_source, require
from ..common import (DEPTHS as PREVIOUS, HERE, MANIFEST_SHA, SNAPSHOT_SHA, WEIGHT_SHA,
                      log, read, run_dir, sha, training_identity, write)
from ..matrix_analysis import PREFIX_SHA, ROTATE, anchors, rotation
from ..records import pack, unpack
from ..report import verify_checkpoints
from ..verify_pilot import controls
from .trace_data import DEPTHS, EXT

OUTPUT = EXT/"report/crg"
PRIOR = HERE/"report"


def audited_file(folder, name):
    path = folder/name
    require(sha(path) == read(folder/"sha256.json")[name], f"Changed archive {path}")
    return path


def environment(env):
    # audit_source accepts the published model.py only after reversing the one-line depth guard
    # and reproducing its file hash. All other runtime and core training files must match exactly.
    audit_source(env, ("common.py", "train.py", "model.py"))
    signature = training_identity(env)
    signature["code"]["model.py"] = sha(HERE/"model.py")
    return signature


def common_losses(cube, *, new_only=False):
    by_task = {}
    for k, task in enumerate(OLD, 1):
        matched = frozenset.intersection(*(cube[d][k][task].correct for d in DEPTHS))
        if new_only:
            matched = matched.difference(*(cube[d][k-1][task].correct for d in DEPTHS))
        lost = {d: len(matched-cube[d][10][task].correct) for d in DEPTHS}
        by_task[task] = dict(count=len(matched), lost=lost)
    nonempty = [x for x in by_task.values() if x["count"]]
    total = sum(x["count"] for x in nonempty)
    scores = {}
    for d in DEPTHS:
        lost = sum(x["lost"][d] for x in nonempty)
        scores[d] = dict(lost=lost, micro=percent(lost, total), macro=mean(
            percent(x["lost"][d], x["count"]) for x in nonempty) if nonempty else None)
    return dict(count=total, nonempty=len(nonempty), tasks=by_task, scores=scores)


def transitions(cells):
    result = {}
    for i, task in enumerate(OLD, 1):
        start, end = cells[i][task], cells[10][task]
        lost = start.correct-end.correct
        gained = end.correct-start.correct
        bad = len(lost-end.valid)-len(gained-start.valid)
        other = len(lost & end.valid)-len(gained & start.valid)
        require(bad+other == len(start.correct)-len(end.correct), "Incorrect transition partition")
        result[task] = dict(invalid=bad, valid_wrong=other, lost=len(lost), gained=len(gained))
    return result


def load_probe(path, seed, depths, signature):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        record = json.load(stream)
    require((record["seed"], record["task"], record["eos"], record["newline"]) == (seed, ROTATE, 0, 198)
            and sorted(map(int, record["by_depth"])) == list(depths)
            and record["prefixes_sha256"] == PREFIX_SHA, "Different first-row diagnostic")
    audit_source(record["environment"], ("matrix_probe.py",))
    require(environment(record["environment"]) == signature, "Different first-row runtime")
    if depths == (1,):
        require(record["script_sha256"] == sha(EXT/"crg_probe.py"), "Changed single-loop probe")
    return record["by_depth"]


def paired(seed, contexts, refs, signature):
    cube, training, probes, folders = {}, {}, {}, {}
    for root, folder, depths, probe, rescore in contexts:
        require(sha(root/"selection.json") == sha(HERE/"preflight/selection.json"), "CRG choice changed")
        cells, logs = audit_seed(root, seed, rescore=rescore, depths=depths)
        verify_checkpoints(read(audited_file(folder, "checkpoints.json")), seed, logs, depths=depths)
        for d in depths:
            folders[d] = run_dir(root, seed, d)
            require(environment(read(folders[d]/"config.json")["environment"]) == signature,
                    "Incompatible full-SFT environments")
        probes.update(load_probe(probe, seed, depths, signature))
        cube.update(cells)
        training.update(logs)
    require(sorted(cube) == list(DEPTHS), "Missing CRG depth")
    for stages in zip(*(training[d] for d in DEPTHS), strict=True):
        fields = ("task", "lr", "shuffle_seed", "schedule_sha256", "train_ids_sha256",
                  "tokens", "padded_tokens", "updates", "selection_sha256")
        require(len({tuple(stage[f] for f in fields) for stage in stages}) == 1, "Unpaired CRG arms")
    sources = read(audited_file(PRIOR/f"seed{seed}", "summary.json"))
    acquired = {d: cube[d][8][ROTATE].correct for d in DEPTHS}
    same = frozenset.intersection(*acquired.values())
    diagnostic = dict(common=common_losses(cube), common_new=common_losses(cube, new_only=True),
                      transitions={}, rotate={}, old={})
    for d in DEPTHS:
        result = depth_result(cube[d], d)
        if d in PREVIOUS:
            require(result["metrics"] == sources["depths"][str(d)]["metrics"], "Primary result changed")
        diagnostic["old"][d] = result["old"]
        diagnostic["transitions"][d] = transitions(cube[d])
        diagnostic["rotate"][d] = rotation(folders[d], probes[str(d)], refs["first"], acquired[d], same)
    scores = {d: {k: {task: cell.stats for task, cell in data.items()}
                  for k, data in stages.items()} for d, stages in cube.items()}
    return scores, training, diagnostic


def replay(seed, data=None, dest=OUTPUT):
    inputs = dict(archive=MANIFEST_SHA, weights=WEIGHT_SHA, model_code=SNAPSHOT_SHA)
    controls(EXT/"preflight", 1, inputs)
    old, extra, matrix = PRIOR/f"seed{seed}", dest/f"seed{seed}", PRIOR/"matrix"
    refs = read(audited_file(matrix, "anchors.json"))
    if data is not None:
        require(anchors(data) == refs, "Reference strings changed")
    with unpack(audited_file(extra, "records.zip"), seed, data, depths=(1,)) as single, \
            unpack(audited_file(old, "records.zip"), seed, data) as original:
        contexts = [(single, extra, (1,), audited_file(extra, "first-row.json.gz"), data is not None),
                    (original, old, PREVIOUS, audited_file(matrix, f"first-row-{seed}.json.gz"), data is not None)]
        signature = environment(read(run_dir(original, seed, 2)/"config.json")["environment"])
        scores, training, diagnostic = paired(seed, contexts, refs, signature)
    log("verified_crg", seed=seed, depths=DEPTHS, answers=176000, rescore=data is not None)
    return scores, training, diagnostic


def publish(root, seed, dest):
    folder = dest/f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)/f"seed{seed}"
        pack(root, seed, stage/"records.zip", depths=(1,))
        shutil.copyfile(root/f"seed{seed}/checkpoints-d1.json", stage/"checkpoints.json")
        shutil.copyfile(run_dir(root, seed, 1)/"first-row.json.gz", stage/"first-row.json.gz")
        names = ("records.zip", "checkpoints.json", "first-row.json.gz")
        write(stage/"sha256.json", {name: sha(stage/name) for name in names})
        result = replay(seed, root, Path(tmp))
        for name in (*names, "sha256.json"):
            (stage/name).replace(folder/name)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("publish", "verify"))
    cli.add_argument("--data", type=Path, help="Directory containing crg/ for re-judging predictions")
    cli.add_argument("--dest", type=Path, default=OUTPUT)
    cli.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    args = cli.parse_args()
    for seed in args.seeds:
        if args.action == "publish":
            if args.data is None:
                cli.error("Publishing requires --data")
            publish(args.data, seed, args.dest)
        else:
            replay(seed, args.data, args.dest)

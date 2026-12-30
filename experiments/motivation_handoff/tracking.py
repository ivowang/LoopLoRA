"""Mirror sealed updates to the private loora project without modifying the two training environments."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import os
from pathlib import Path

from experiments.ffn_trajectory.tracking import remaining, uploaded, write
from experiments.shared_loop.tracking_audit import check_series, exports, path_for

from .archive import DOCS, TAGS, emit_csv, history
from .compare import digest
from .prepare import REF
from .training import ARMS, RUNS, compare_repeat, compare_updates, paired, read, require, trajectory


def score_series(rows):
    groups = defaultdict(dict)
    for row in rows:
        fields = groups[(row["arm"], row["budget"])]
        require(row["task"] not in fields, "Duplicate task")
        fields[row["task"]] = row
    order = list(next(iter(groups.values())))
    data = {f"step-{i}": {} for i in range(1, len(order)+1)}
    for (arm, budget), tasks in groups.items():
        require(list(tasks) == order, "Different task sets")
        for i, item in enumerate(tasks.values(), 1):
            for key in ("historical", "fixed", "trained", "historical_i", "trained_i"):
                if item[key] is not None:
                    data[f"step-{i}"][f"{arm}_{budget//1000}k/{key}"] = item[key]
    return data


def loss_series(first, second):
    compare_updates(first, second)
    series = {}
    for x, y in zip(first, second, strict=True):
        point = {"train/ce": y["ce"], "train/grad_norm": y["norm"], "train/target_tokens": y["tokens"],
                 "train/microbatches": y["micro"], "train/stage": y["stage"], "source/ce": x["ce"],
                 "source/grad_norm": x["norm"], "comparison/absolute_ce_gap": abs(y["ce"]-x["ce"])}
        if y["rows"] is not None:
            point["train/rows"] = y["rows"]
        series[f"step-{y['g']}"] = point
    return series


def training(work, tag, arm):
    if arm == "repeat":
        first = trajectory(work, tag, "inflora", True)
        second = trajectory(work, tag, "inflora", "repeat")
        return compare_repeat(first, second), loss_series(first["updates"], second["updates"])
    if arm == "scores":
        from .report import panel
        tasks = history()["tasks"]
        results = [panel(work, t, a, n, tasks) for t, a in RUNS if t == tag for n in (1000, 256000)]
        return [r for r, _ in results], score_series([x for _, group in results for x in group])
    info, local = paired(work, tag, arm)
    source = trajectory(work, tag, arm, False)
    return info, loss_series(source["updates"], local)


def send(work, tag, arm, info, stream, verify):
    import swanlab
    signature = digest([REF, tag, arm, info, stream])
    name = f"motivation-a800-{tag}-{arm}"
    dest = work / "swanlab" / name
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            complete = read(dest / "complete.json")
            require(complete["data"] == digest(stream), "Changed scalar ledger")
            remote = swanlab.Api().run(path_for(complete, name, signature))
            n, count = check_series(remote, stream)
            proof = dict(name=name, project="loora", run_id=complete["id"], signature=signature,
                         data=complete["data"], events=len(stream), metrics=n, scalars=count, state=remote.state)
            write(dest / "verified.json", proof)
            print(name, remote.state, n, count, flush=True)
            return
        done, receipt = dest / "complete.json", dest / "run.json"
        if done.is_file():
            path_for(read(done), name, signature)
            print(name, "already logged", flush=True)
            return
        seen = {}
        if receipt.is_file():
            old = read(receipt)
            remote = swanlab.Api().run(path_for(old, name, signature))
            seen = uploaded(stream, exports(remote, sorted({k for row in stream.values() for k in row})))
            if not remaining(stream, seen) and remote.state == "FINISHED":
                check_series(remote, stream)
                write(done, dict(old, data=digest(stream)))
                return
        settings = swanlab.Settings(interactive=False, terminal={"proxy_type": "none"},
                    probe={k: False for k in ("hardware", "runtime", "requirements", "conda",
                                               "git", "swanlab", "monitor")},
                    integration={"webhook": {"url": ""}})
        rid = "looplora_" + hashlib.sha256(signature.encode()).hexdigest()[:20]
        run = swanlab.init(project="loora", group="motivation-replication-101", experiment_name=name,
                           mode="online", public=False, settings=settings, logdir=str(dest), id=rid,
                           config=dict(tag=tag, seed=101, arm=arm, depth=4 if tag.startswith("ouro") else 3,
                                       source=REF, signature=signature, split="dev"),
                           on_online_error="raise", resume="allow")
        try:
            row = dict(name=name, project="loora", signature=signature, id=run.id, url=str(run.url))
            path_for(row, name, signature)
            write(receipt, row)
            for key, values in remaining(stream, seen).items():
                run.log(values, step=int(key.split("-")[-1]))
        except BaseException:
            run.finish(state="aborted")
            raise
        run.finish(state="success")
        write(done, dict(row, data=digest(stream)))
        print(name, len(stream), "logged", flush=True)


def receipts(work, check):
    results = []
    for tag, arm in RUNS + [(t, a) for t in TAGS for a in ("repeat", "scores")]:
        name = f"motivation-a800-{tag}-{arm}"
        info, stream = training(work, tag, arm)
        signature = digest([REF, tag, arm, info, stream])
        dest = work / "swanlab" / name
        receipt, record = read(dest / "complete.json"), read(dest / "verified.json")
        path_for(receipt, name, signature)
        public = dict(name=name, project="loora", run_id=receipt["id"], signature=signature,
                      data=digest(stream), events=len(stream), metrics=len({k for r in stream.values() for k in r}),
                      scalars=sum(len(r) for r in stream.values()), state="FINISHED")
        require(record == public and receipt["data"] == public["data"], "Unverified SwanLab run")
        results.append(public)
    emit_csv(DOCS / "replication/swanlab.csv", results, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag", choices=TAGS, nargs="?")
    cli.add_argument("arm", choices=(*ARMS, "scores", "repeat"), nargs="?")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--receipts", action="store_true")
    args = cli.parse_args()
    work = Path(os.environ.get("WORK", Path.home() / "looplm-scaling"))
    if args.receipts and args.tag is None:
        receipts(work, args.verify)
    elif args.tag and args.arm and not args.receipts:
        send(work, args.tag, args.arm, *training(work, args.tag, args.arm), args.verify)
    else:
        cli.error("Select a tag and stream or --receipts")

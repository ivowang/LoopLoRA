"""The original mixed prefixes paired with independent static InfLoRA runs."""
from collections import Counter
import csv
from functools import cache
import os
from pathlib import Path

from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.ouro_peft_scaling import protocol as crg
from experiments.peft_replication import protocol as rep
from experiments.peft_replication.protocol import check, lengths

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DOC = REPO/"docs/studies/inflora-scaling"
TAGS = ("ouro-crg", *rep.TAGS)
GRID = rep.GRID[:-1]
LONG = (128000, 256000)
SEED, RANK, LR = 101, 8, 5e-4
MAIN = "5d7cff222163a39564138e41935c6a34f3872115"
CORE = {"inflora": "b174a233d6c6d5fd9aa1b1a1e8e3e97c65acc054a46649a8acbb387df2999acf",
        "inflora_layer": "8954a636ad81e8b302bdfe1be9d6c262c0097c030e14981697a76d0acd0faebc",
        "training": "1aedb14a177bc31f55ba0eac9a9a55c0c793b0ad16459d182959c5f62c7a76b3",
        "backends": "2e96ef10253e09cf7dd8b82a1d9d0d13f9b040a6762ba7d3bdebcd75a2ad6a61",
        "inkling": "9ac56b4531d5ae5a5402e42d0ed5a9b37ecad9954519bbb02b5091d71d708914"}


def root():
    return Path(os.environ["INF_ROOT"])


def home(tag, n):
    check(tag in TAGS and n in GRID, "Unknown trajectory")
    return root()/"inflora"/tag/str(n)


def device():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    check(gpu in tuple("4567") and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
          "Allocate exactly one GPU from 4, 5, 6, 7 in PCI order")
    return gpu


def schedule_tag(tag):
    # Both CRG models use exactly the original Ouro CRG IDs, task order and widths.
    check(tag in TAGS, "Unknown suite")
    return "inkling-crg" if tag == "ouro-crg" else tag


def settings(tag):
    _, bench, tasks, _ = rep.settings(schedule_tag(tag))
    model = tag.split("-")[0]
    return model, bench, tasks, 4 if model == "ouro" else 3


def inputs(tag, split):
    return rep.inputs(schedule_tag(tag), split)


def stages(tag, n):
    check(n in GRID, "Budget must be in 1k to 256k")
    last = len(settings(tag)[2])
    return tuple(range(1, last+1)) if n in LONG else (last,)


def recipe(tag):
    model, bench, _, depth = settings(tag)
    if tag == "ouro-crg":
        report = read(crg.HERE.parent/"trace-crg-shared-fisher-seed11/report/summary.json")
        source = report["benchmarks"]["crg"]["methods"]["inflora"]["config"]
    else:
        report = read(crg.HERE.parent/"trace-native-ce-seed11/report"/tag/"inflora.json")
        source = report["run"]["config"]
    expected = dict(method="inflora", rank=RANK, learning_rate=LR, strength=0.,
                    train_depth=depth, auxiliary_depth_weight=0., effective_batch=16,
                    micro_batch=8 if tag == "inkling-trace" else 16,
                    microbatch_tokens=8192 if model == "ouro" else 2080,
                    calibration_batch=4 if model == "ouro" else 1,
                    calibration_cap=128, max_length=2048)
    check(all(source[k] == v for k,v in expected.items()), "Static InfLoRA recipe drift")
    check(all(sha(REPO/"looplora"/f"{k}.py") == v for k,v in CORE.items()), "Core source drift")
    # The first CRG cycles include 17-row updates. Preserve the original Ouro
    # single-microbatch layout. Inkling uses the original 16-row/2,080 limit.
    return dict(expected, model=model, benchmark=bench, seed=SEED, order=list(settings(tag)[2]),
                micro_rows=17 if tag == "ouro-crg" else expected["micro_batch"],
                calibration="current training prefix, before and after merge",
                main=MAIN, sources=CORE)


def read_csv(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def csv_file(path, rows):
    from experiments.ouro_crg_full_sft.common import atomic
    with atomic(path) as tmp, tmp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plan(tag, n):
    check(n in GRID, "Excluded budget")
    # CL names refer only to the immutable ID schedule, never to old weights.
    return rep.plan(schedule_tag(tag), crg.CL[n])


@cache
def target(tag, n):
    check(n in GRID, "Excluded budget")
    if tag == "ouro-crg":
        pair = [r for r in read_csv(crg.HERE/"report/budgets.csv") if int(r["examples"]) == n]
        check([r["arm"] for r in pair] == ["mixed", crg.CL[n]] and
              all(pair[0][k] == pair[1][k] for k in ("updates","target_tokens","order_sha256")),
              "Original CRG pair")
        return int(pair[0]["target_tokens"])
    return int(rep.budget(tag,n)["target_tokens_per_arm"])


def inspect(tag, n, mixed, lens):
    q = plan(tag,n)
    steps = len(q.batches)
    joint = mixed.batches[:steps]
    check(mixed.outputs[steps] == n and q.outputs == {steps:n}, "Endpoint mismatch")
    check(Counter(map(len,joint)) == Counter(map(len,q.batches)), "Different batch sizes")
    check(digest(joint) == rep.budget(schedule_tag(tag),n)["mixed_schedule_sha256"], "Mixed hash")
    def streams(batches):
        by_task = [[] for _ in lens]
        for group in batches:
            for k,j in group:
                by_task[k].append(j)
        return by_task
    ids = streams(joint)
    check(ids == streams(q.batches), "Different within-task order")
    examples = tokens = 0
    rows = []
    for (g, stage), indices, cal, name in zip(q.ends.items(), ids, q.cal, settings(tag)[2], strict=True):
        check(cal == indices[:128] and len(cal)==len(set(cal)), "Calibration outside stage")
        examples += len(indices)
        tokens += sum(lens[stage-1][j][1] for j in indices)
        rows.append(dict(tag=tag,budget=n,stage=stage,task=name,task_examples=len(indices),
                         cumulative_examples=examples,step=g,target_tokens=tokens,
                         rows_per_calibration=len(cal),calibration_passes=2,evaluate=int(stage in stages(tag,n)),
                         indices_sha256=digest(indices),calibration_sha256=digest(cal)))
    check(examples == n and tokens == target(tag,n), "Exposure mismatch")
    return rows, dict(tag=tag,budget=n,steps=steps,target_tokens=tokens,
                      mixed_sha256=digest(joint),inflora_sha256=q.key,
                      evaluations=len(stages(tag,n)),min_mixed_tasks=min(len({t for t,_ in b}) for b in joint))


def audit():
    table, cuts = [], []
    for tag in TAGS:
        recipe(tag)
        data, dev = inputs(tag,"train"), inputs(tag,"dev")
        lens = lengths(tag)
        check(list(map(len,data)) == list(map(len,lens)), "Training pool")
        check(sum(map(len,dev)) == (2560 if tag.endswith("crg") else 1683), "Dev protocol")
        mixed = rep.plan(schedule_tag(tag),"mixed")
        for n in GRID:
            rows, spec = inspect(tag,n,mixed,lens)
            table.append(spec)
            cuts.extend(rows)
        print(tag, len(data), sum(r["evaluations"] for r in table if r["tag"]==tag), "checkpoints")
    check(len(table)==36 and len(cuts)==324 and sum(r["evaluate"] for r in cuts)==100, "Panel size")
    csv_file(DOC/"budgets.csv",table)
    csv_file(DOC/"stages.csv",cuts)


if __name__ == "__main__":
    audit()

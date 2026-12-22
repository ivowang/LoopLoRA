"""List the 68 new training trajectories without counting a shared stop twice."""
from experiments.peft_replication.ledger import micro_count
from .protocol import DOC, GRID, TAGS, check, csv_file, lengths, settings
from .train import job, point


def trajectory(tag,n,k,sizes):
    _,run,labels = job(tag,n,k)
    last = len(run.batches)
    row = point(tag,*labels[last])
    examples = tokens = micro = 0
    for batch in run.batches:
        examples += len(batch)
        tokens += sum(sizes[t][j][1] for t,j in batch)
        micro += (1 if tag=="ouro-crg" else
                  micro_count(tag,(sizes[t][j][0] for t,j in batch),native=True))
    check(examples==int(row.get("actual_examples",row.get("cumulative_examples"))) and
          tokens==int(row["target_tokens"]),"Incorrect final stop")
    return dict(tag=tag,method="lora" if k else "inflora",budget=n,prefix=k,
                examples=examples,updates=last,target_tokens=tokens,train_microbatches=micro,
                calibration_rows_per_pass=0 if k else sum(map(len,run.cal)),
                checkpoints=len(labels),schedule_sha256=run.key)


def workload():
    rows = []
    for tag in TAGS:
        sizes = lengths(tag)
        rows.extend(trajectory(tag,n,None,sizes) for n in GRID)
        rows.extend(trajectory(tag,None,k,sizes) for k in range(1,len(settings(tag)[2])))
    for method in ("inflora","lora"):
        entries = [r for r in rows if r["method"]==method]
        print(method,len(entries),{k:sum(r[k] for r in entries) for k in
              ("examples","updates","target_tokens","train_microbatches","calibration_rows_per_pass","checkpoints")})
    check(len(rows)==68 and sum(r["checkpoints"] for r in rows)==164, "Wrong experiment size")
    return rows


if __name__=="__main__":
    csv_file(DOC/"trials.csv",workload())

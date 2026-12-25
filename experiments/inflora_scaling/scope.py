"""Current analysis population. Exported training checkpoints retain their original identities."""
from .extra.schedule import PANEL
from .protocol import DOC, GRID, TAGS, check, csv_file, read_csv, settings

TRACK = "ouro-crg"
PLAIN = "sequential_lora"


def budgets(tag):
    check(tag in TAGS,"Unknown model or benchmark")
    return PANEL if tag==TRACK else ()


def stages(tag,n):
    t = len(settings(tag)[2])
    check(n in GRID,"Not in this study")
    return tuple(range(1,t+1)) if n in budgets(tag) else (t,)


def count(tag):
    return sum(len(stages(tag,n)) for n in GRID)


def includes(tag,n,k):
    return k in stages(tag,n)


def design():
    rows = []
    originals = read_csv(DOC/"stages.csv")
    for row in originals:
        tag,n,k = row["tag"],int(row["budget"]),int(row["stage"])
        t = len(settings(tag)[2])
        panel = n in budgets(tag)
        rows.append(dict(tag=tag,budget=n,k=k,task=row["task"],examples=row["cumulative_examples"],
                         updates=row["step"],target_tokens=row["target_tokens"],immediate=1,
                         exposure_endpoint=int(k==t),task_count_pair=int(panel),
                         sequential_lora=int(tag==TRACK),full_evaluation=int(includes(tag,n,k)),
                         development_tasks=t if includes(tag,n,k) else 1,
                         indices_sha256=row["indices_sha256"]))
    check(len(rows)==324 and sum(r["task_count_pair"] for r in rows)==50 and
          sum(r["exposure_endpoint"] for r in rows)==36 and
          sum(r["full_evaluation"] for r in rows)==81 and
          sum(r["sequential_lora"] for r in rows)==90,"Unexpected coverage")
    csv_file(DOC/"active-stages.csv",rows)
    trials = [r for r in read_csv(DOC/"trials.csv") if r["tag"]==TRACK and r["method"]=="inflora"]
    plans = []
    for r in trials:
        n = int(r["budget"])
        plans.append(dict(tag=TRACK,method=PLAIN,budget=n,examples=r["examples"],updates=r["updates"],
                          target_tokens=r["target_tokens"],checkpoints=10,full_evaluations=len(stages(TRACK,n)),
                          single_task_evaluations=10-len(stages(TRACK,n)),schedule_sha256=r["schedule_sha256"]))
    check(tuple(int(r["budget"]) for r in plans)==tuple(GRID) and
          [sum(int(r[key]) for r in plans) for key in
           ("examples","updates","target_tokens","checkpoints","full_evaluations","single_task_evaluations")]
          ==[511000,31930,9212386,90,54,36],"Wrong serial LoRA plan")
    csv_file(DOC/"sequential-lora.csv",plans)


if __name__=="__main__":
    design()

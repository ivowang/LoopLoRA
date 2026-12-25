"""Attach authenticated immediate scores and serial plain LoRA, independent of plotting libraries."""
from statistics import fmean

from experiments.ouro_crg_full_sft.common import digest, read, sha
from .extra.schedule import binding
from .protocol import DOC, GRID, HERE, check, read_csv, settings
from .scope import PLAIN, TRACK, includes

SERIAL = ("inflora","plain")


def matches(x,y):
    return all(x[key]==y[key] for key in ("score","ids","metric","task","model","responses","rows"))


def add_scores(tag,arms,version):
    """A single-task evaluation is eligible only for the diagonal, never for a paired endpoint."""
    tasks = settings(tag)[2]
    t = len(tasks)
    plan = {(int(r["budget"]),int(r["k"])):r for r in read_csv(DOC/"active-stages.csv")
            if r["tag"]==tag}
    trials = {int(r["budget"]):r for r in read_csv(DOC/"sequential-lora.csv")}
    def validate(n,k,r,items,full):
        ref = plan[n,k]
        expected = tasks if full else [tasks[k-1]]
        check([x["task"] for x in items]==list(expected) and ref["task"]==tasks[k-1]
              and all(r[a]==int(ref[b]) for a,b in
                      (("step","updates"),("tokens","target_tokens"),("examples","examples")))
              and r["k"]==k and len(r["model"])==len(r["record"])==len(r["merged"])==64,
              "Unmatched serial checkpoint")
        for item in items:
            control = arms[n,t,"lora"][tasks.index(item["task"])]
            check(item["tag"]==tag and item["budget"]==n and item["ids"]==control["ids"]
                  and item["rows"]==int(control["rows"]) and item["metric"]==control["metric"]
                  and all(item[key]==r[key] for key in ("step","tokens","model"))
                  and 0<=item["score"]<=100 and len(item["responses"])==64,"Wrong task or split")

    for n in GRID:
        path = HERE/"diagonal/evidence"/tag/f"{n}.json"
        if path.is_file():
            data = read(path)
            last = read(HERE/"evidence"/tag/f"inflora-{n}-{t:02}.json")
            check((data["tag"],data["budget"],data["method"])==(tag,n,"inflora")
                  and data["producer"]==sha(HERE/"diagonal/measure.py") and data["decoder"]==version
                  and (data["training"],data["terminal"])==(last["training"],last["model"])
                  and len(data["scores"])==t and (HERE/"diagonal/records"/tag/f"{n}.zip").is_file(),
                  "Unmatched immediate scores")
            for k,row in enumerate(data["scores"],1):
                validate(n,k,row,[row],False)
                check(row["training"]==data["training"] and 0<=row["trimmed"]<=100,"Wrong run")
                key = (n,k,"inflora")
                if key in arms:
                    check(matches(arms[key][k-1],row),"Diagonal disagrees with full evaluation")
                arms[n,k,"inflora_immediate"] = [row]
        folder = HERE/"plain"
        path = folder/"evidence"/f"{n}.json"
        if tag!=TRACK or not path.is_file():
            continue
        data = read(path)
        refs = dict(shared=binding(),scope=sha(HERE/"scope.py"),runtime=sha(folder/"runtime.py"),
                    series=sha(folder/"series.py"),trial_plan=sha(DOC/"sequential-lora.csv"),
                    data=sha(DOC/"active-stages.csv"),decoder=version)
        check((data["tag"],data["budget"],data["method"])==(TRACK,n,PLAIN) and data["decoder"]==version
              and read(folder/"sources.json")==refs and data["producer"]==digest(refs)
              and data["schedule"]==trials[n]["schedule_sha256"] and len(data["stages"])==t
              and (folder/"records"/f"{n}.zip").is_file(),"Wrong serial LoRA trial")
        for k,r in enumerate(data["stages"],1):
            whole = includes(tag,n,k)
            validate(n,k,r,r["scores"],whole)
            if whole:
                arms[n,k,"plain"] = r["scores"]
            arms[n,k,"plain_immediate"] = [r["scores"][k-1 if whole else 0]]


def item(arms,n,k,arm,i):
    rows = arms.get((n,k,arm))
    return rows[i-1] if rows else None


def immediate(arms,n,arm,i):
    row = arms.get((n,i,arm+"_immediate"))
    return row[0] if row else item(arms,n,i,arm,i)


def complete_mean(rows,key):
    return fmean(r[key] for r in rows) if rows and all(r[key] is not None for r in rows) else None


def extend(arms,t,summary,detail):
    """Keep the same task set in each mean, even when an immediate score is still pending."""
    n,k = summary["budget"],summary["k"]
    for i,r in enumerate(detail,1):
        for arm in SERIAL:
            now = item(arms,n,k,arm,i)
            if arm=="plain":
                r[arm] = float(now["score"]) if now is not None else None
                r["plain_model"] = now["model"] if now is not None else None
                r["plain_delta_pp"] = r[arm]-r["mixed"] if now is not None else None
            first = immediate(arms,n,arm,i)
            last = item(arms,n,t,arm,i)
            for label,source in (("immediate",first),("final",last)):
                key = arm+"_"+label
                r[key] = float(source["score"]) if source is not None else None
                r[key+"_model"] = source["model"] if source is not None else None
            if first is not None and last is not None and i==t:
                check(first["model"]==last["model"] and float(first["score"])==float(last["score"]),
                      "Final task identity")
            r[arm+"_change_pp"] = r[arm+"_final"]-r[arm+"_immediate"] if first and last else None
    for name,rows in (("seen",detail[:k]),("old",detail[:k-1]),("new",[detail[k-1]]),
                      ("future",detail[k:]),("all",detail)):
        for key in ("plain","plain_delta_pp"):
            summary[name+"_"+key] = complete_mean(rows,key)
        if name in ("seen","new","all"):
            for arm in SERIAL:
                for label in ("immediate","final","change_pp"):
                    key = arm+"_"+label
                    summary[name+"_"+key] = complete_mean(rows,key)

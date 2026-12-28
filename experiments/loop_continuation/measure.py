"""Primary empirical diagnostics. Label a first loss only from the original CRG task grader."""
import argparse
import csv
import gzip
from io import StringIO
from pathlib import Path

import numpy as np

from . import analysis, evidence, generate

REPORT = generate.HERE/"report"
SUBSETS = ("selected","learned","surviving","reachable_surviving","first_loss","lost_at_pick")


def save(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    text = StringIO(newline="")
    writer = csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = text.getvalue().encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(gzip.compress(raw,mtime=0) if path.suffix==".gz" else raw)


def anchors(d):
    idx,q,pos = analysis.pick_index(d)
    correct = d["passed"][0,q].astype(bool)
    reached = d["first"][0,q] >= pos
    return dict(questions=len(d["length"]), tokens=len(d["repair"]), tie3=int(d["tie3"].sum()),
                tie4=int(d["tie4"].sum()), exit_reference=int((d["first"][0]==d["length"]).sum()),
                repairs=int(d["repair"].sum()), stable=int(d["stable"].sum()),
                chosen=len(idx), at_exit_pass=int(correct.sum()), at_reached_y=int((correct&reached).sum()),
                selected_emitted=int((correct & (d["first"][0,q] > pos)).sum()),
                median_pos=float(np.median(pos)) if len(pos) else None,
                chosen_eos=int((pos+1 == d["length"][q]).sum()), tiny=int((d["oo"]<1e-3).sum()),
                min_advantage=float(d["oo"].min()) if len(q) else None)


def opportunities(i,d):
    risk, event = analysis.risk_set(d["passed"],i)
    _,q,pos = analysis.pick_index(d)
    reach = d["first"][1:-1,q] >= pos[None,:]
    return dict(candidates=int(risk.sum()), events=int(event.sum()), at_pick=int(risk[:,q].sum()),
                at_pick_events=int(event[:,q].sum()), reached=int((risk[:,q]&reach).sum()),
                reached_events=int((event[:,q]&reach).sum()))


def effects(d,i):
    """All four endpoint margins from the identical token, prefix, target and old competitor."""
    idx,q,pos = analysis.pick_index(d)
    old = d["oo"].astype(float)
    passed = d["passed"][:,q].astype(bool)
    alive = np.logical_and.accumulate(passed,axis=0)
    states=[]
    for j in range(10-i):
        nn,on,no = (d[name][j].astype(float) for name in ("nn","on","no"))
        d_on,d_no = on-old,no-old
        interaction = nn-on-no+old
        np.testing.assert_allclose(nn-old, d_on+d_no+interaction,atol=1e-7)
        first = alive[j] & ~passed[j+1]
        reached = d["first"][j+1,q] >= pos
        states.append(dict(selected=np.ones(len(q),bool),learned=passed[0],surviving=alive[j+1],
                           reachable_surviving=alive[j+1]&reached,reachable=reached,
                           first_loss=first,lost_at_pick=first&(d["first"][j+1,q]==pos),
                           old_gap=d["gap"][idx].astype(float), now_gap=d["now_gap"][j].astype(float),
                           on_gap=d["on_gap"][j].astype(float), no_gap=d["no_gap"][j].astype(float),
                           oo=old, nn=nn, on=on, no=no, d_nn=nn-old, d_on=d_on, d_no=d_no,
                           interaction=interaction, on_tie=(on==0), no_tie=(no==0),
                           nn_tie=(nn==0), on_fail=on<=0, no_fail=no<=0, nn_fail=nn<=0,
                           on_any=d["on_gap"][j]<=0,no_any=d["no_gap"][j]<=0,
                           nn_any=d["now_gap"][j]<=0,
                           hidden=(on<=0)&(nn>0), reverse=(no<=0)&(nn>0),
                           hidden_any=(d["on_gap"][j]<=0)&(d["now_gap"][j]>0),
                           reverse_any=(d["no_gap"][j]<=0)&(d["now_gap"][j]>0)))
    return states


def describe_effect(fields, subset):
    mask=fields[subset]
    out = dict(subset=subset, n=int(mask.sum()))
    for name in ("on_tie","no_tie","nn_tie","on_fail","no_fail","nn_fail","on_any","no_any","nn_any",
                 "hidden","reverse","hidden_any","reverse_any"):
        out[name] = int(fields[name][mask].sum())
    for name in ("oo","on","no","nn","old_gap","now_gap","on_gap","no_gap","d_on","d_no","d_nn","interaction"):
        v=fields[name][mask]
        out[name] = float(v.mean()) if len(v) else None
        out[f"abs_{name}"] = float(np.abs(v).mean()) if len(v) else None
    return out


def comparison_row(key,d,when):
    i=key["i"]
    return dict(**key,when=when,**analysis.coverage(i,d,when))


def retention(d,i):
    """All graders including unselected, already-failed and later recovered questions."""
    passed=d["passed"].astype(bool)
    learned=passed[0]
    alive=learned.copy()
    out=[]
    for k,now in enumerate(passed,i):
        out.append(dict(k=k,questions=len(now),learned=int(learned.sum()),correct=int(now.sum()),
                        lost=int((learned & ~now).sum()),gained=int((~learned & now).sum()),
                        first_loss=int((alive & ~now).sum()),recovered=int((learned & ~alive & now).sum())))
        alive &= now
    return out


def tables(doc,panels,arm,split,tasknames):
    stats={k:[] for k in ("anchors","coverage","matched","opportunities","effects","backend",
                           "forecasts","retention","restorations")}
    for i,d in panels.items():
        key = dict(arm=arm,split=split,i=i,task=tasknames[i-1])
        stats["anchors"].append(dict(**key,**anchors(d)))
        stats["opportunities"].append(dict(**key,**opportunities(i,d)))
        stats["retention"].extend(dict(**key,**r) for r in retention(d,i))
        for when in ("first","final"):
            stats["coverage"].append(comparison_row(key,d,when))
            stats["matched"].append(dict(**key,when=when,**analysis.match(i,d,when)))
            for subset in ("all","repair","pick","stable"):
                stats["restorations"].append(dict(**key,when=when,**analysis.restorations(i,d,when,subset)))
        for j,fields in enumerate(effects(d,i),1):
            for subset in SUBSETS:
                stats["effects"].append(dict(**key,k=i+j,**describe_effect(fields,subset)))
        for t in range(11-i):
            exact = d["first"][t]==d["length"]
            truncated = ~exact & ~d["word"][t]
            strict = d["strict_native"][t] & ~truncated
            pass_ = d["passed"][t].astype(bool)
            stats["backend"].append(dict(**key,k=i+t,n=len(strict),truncated=int(truncated.sum()),
                unambiguous=int(strict.sum()),
                disagree=int((strict & ~d["same_native"][t]).sum()),exact=int(exact.sum()),
                accepted_other=int((pass_ & ~exact).sum()),rejected_exact=int((~pass_&exact).sum())))
        stats["forecasts"].extend(analysis.build_forecasts(arm,split,i,d))
    assert sum(r["at_pick"] for r in stats["opportunities"]) == len(stats["forecasts"])
    assert sum(r["at_pick_events"] for r in stats["opportunities"]) == sum(x["y"] for x in stats["forecasts"])
    lost = sum(r["lost"] for r in stats["coverage"] if r["when"]=="final")
    evidence.check(lost==doc["train"][split][0],"Lost count is inconsistent with greedy evaluation")
    return stats


def run(out=REPORT, folder=evidence.RECORDS, arms=generate.ARMS, n_boot=2000):
    from . import forecast
    target=out/"observed"
    all_rows={}
    groups = set(evidence.read(folder/"dev-prompts.json"))
    for arm in arms:
        doc = evidence.read(folder/f"{arm}-probe.json")
        evidence.check(doc["dev_groups"]==evidence.sha(folder/"dev-prompts.json"),"Dev groups changed")
        tasks = generate.archive(arm)["tasks"]
        for split in evidence.SPLITS:
            panels,_ = evidence.load(arm,split,False,folder)
            if split=="dev":
                evidence.check(all(g.decode() in groups for d in panels.values() for g in d["group"]),
                               "Missing exclusion groups")
            for name, rows in tables(doc,panels,arm,split,tasks).items():
                all_rows.setdefault(name,[]).extend(rows)
    outcomes = forecast.run_forecast(all_rows.pop("forecasts"),groups,n_boot=n_boot)
    for name,rows in all_rows.items():
        save(target/f"{name}.csv",rows)
    for name,rows in outcomes.items():
        ext = ".csv.gz" if name == "predictions" else ".csv"
        save(out/"forecast"/(name+ext),rows)
    for row in outcomes["metrics"]:
        if row["level"]=="overall" and row["subset"]=="all":
            print(row["arm"], row["split"], row["n"],row["events"],"scored",row["scored_n"],
                  row["scored_events"],"delta",row["dll_on"],"AP gain",row["dap_on"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=REPORT)
    cli.add_argument("--folder",type=Path,default=evidence.RECORDS)
    cli.add_argument("--arms",nargs="+",choices=generate.ARMS,default=generate.ARMS)
    run(**vars(cli.parse_args()))

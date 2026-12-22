"""Rebuild one committed training prefix and authenticate its selected endpoints."""
from argparse import ArgumentParser
from math import isfinite

import torch

from experiments.ouro_crg_full_sft.common import digest, read, sha
from experiments.peft_replication.ledger import micro_count
from looplora.inflora import energy_threshold
from .engine import fingerprints, tensor_hash
from .protocol import GRID, TAGS, check, lengths, rep, settings
from .train import check_stage, job, manifest, model_path, point, record_path, resume_path


def load_weights(where, rec, mixed):
    f = model_path(where,rec["step"])
    check(sha(f)==rec["model"], "Checkpoint digest mismatch")
    weights = torch.load(f,weights_only=True,map_location="cpu")
    check(fingerprints(weights,mixed)==rec["factors"], "Checkpoint tensors do not match the journal")
    return weights


def check_calibration(tag, stage, initial, closed, ids, lens, old, current):
    model,_,tasks,depth = settings(tag)
    expected = depth*sum(lens[stage-1][i][0] for i in ids)
    limit = energy_threshold(stage,len(tasks))
    check_stage(initial,closed,old,current)
    check(initial["rows"]==len(ids) and initial["inputs"]==expected and closed["threshold"]==limit,
          "Wrong calibration workload")
    check(initial["projections"].keys()==closed["projections"].keys()==current.keys() and
          len(current)==(48 if model=="ouro" else 24), "Missing activation statistics")
    ranks,available,overlap,residual = [],[],[],[]
    for key,x in initial["projections"].items():
        y = closed["projections"][key]
        check(0<=x["rank"]<=8 and 0<=x["orth_error"]<2e-6 and 0<=x["protected_norm"]<2e-6,
              "Projection failed")
        check(y["mode"] in ("remove","retain") and 0<=y["available"]<=y["width"] and
              -1e-8<=y["residual_energy"]<=1-limit+1e-8, "DualGPM failed")
        ranks.append(x["rank"])
        available.append(y["available"])
        overlap.append(x["protected_norm"])
        residual.append(y["residual_energy"])
    return dict(task=tasks[stage-1],stage=stage,rows=len(ids),indices=digest(ids),
                tokens_per_projection_per_pass=expected,threshold=limit,parameters=initial["parameters"],
                min_rank=min(ranks),max_rank=max(ranks),min_available=min(available),
                max_protected_norm=max(overlap),max_residual=max(residual))


def verify_tip(where,latest,rec,mixed):
    path = resume_path(where,latest["step"])
    check(sha(path)==rec["restart"], "Recovery image mismatch")
    state = torch.load(path,weights_only=True,map_location="cpu")
    check(state["step"]==rec["step"] and state["stage"]==rec["stage"] and
          state["signature"]==rec["signature"] and fingerprints(state["weights"],mixed)==rec["factors"],
          "Final weights differ from the restart")
    if mixed:
        opt = state["optimizer"]["state"]
        check(len(opt)==2*len(state["weights"]) and not state["memory"] and not state["active"] and
              all(int(v["step"])==rec["step"] and all(torch.isfinite(v[k]).all()
                  for k in ("exp_avg","exp_avg_sq")) for v in opt.values()), "Mixed optimizer")
    else:
        check(not state["active"] and not state["optimizer"] and state["opening"] is None and
              state["memory"].keys()==rec["factors"].keys(), "Unfinished curriculum")
        for key,v in state["memory"].items():
            y = rec["closed"]["projections"][key]
            check(y["memory"]==tensor_hash(v["vectors"]) and y["mode"]==v["mode"], "Memory digest")


def verify_run(tag, budget=None, prefix=None, *, tensors=False, final=False):
    mixed = prefix is not None
    where,p,labels = job(tag,budget,prefix)
    spec = read(where/"manifest.json")
    check(spec==manifest(tag,budget,prefix,p,labels), "Changed recipe or source")
    sig = digest(spec)
    latest = read(where/"latest.json")
    check(latest["signature"]==sig and 0<latest["step"]<=len(p.batches), "Invalid transaction")
    lens = lengths(tag)
    tasks = settings(tag)[2]
    original = "ouro-trace-native" if tag.startswith("ouro") else tag
    init = read(rep.HERE/"preflight"/original/"mixed.json")["initial"]
    parent = sig
    stage,start,g,examples,tokens,micro = 1,0,0,0,0,0
    opening,history = None,None
    checkpoints,calibration = {},[]
    for path in sorted((where/"records").glob("*.json")):
        if int(path.stem)>latest["step"]:
            continue
        r = read(path)
        check(r["signature"]==sig and r["parent"]==parent and r["gpu"] in tuple("4567") and
              r["stage"]==stage and r["updates"] and r["seconds"]>0 and r["peak_bytes"]>0,
              f"Broken link at {path}")
        check((r["opened"] is not None)==(g==start), "Optimizer lifecycle")
        if g==start:
            opening = r["opened"]
            if mixed:
                check(opening["initial"]==init and stage==1,"Mixed initialization")
            if not mixed and stage==1:
                history = {key:[] for key in opening["projections"]}
        for u in r["updates"]:
            group = p.batches[g]
            g += 1
            expected = sum(lens[t][j][1] for t,j in group)
            pieces = (1 if tag=="ouro-crg" else
                      micro_count(tag,(lens[t][j][0] for t,j in group),native=True))
            check((mixed and all(t<prefix for t,j in group)) or
                  (not mixed and all(t==stage-1 for t,j in group)), "Out-of-scope row")
            check((u["g"],u["rows"],u["tokens"],u["batch"],u["micro"])==
                  (g,len(group),expected,digest(group),pieces) and
                  all(isfinite(u[a]) and u[a]>=0 for a in ("norm","ce")),f"Invalid update {g}")
            examples += len(group)
            tokens += expected
            micro += pieces
        check(path==record_path(where,g) and
              (r["step"],r["optimizer_step"],r["examples"],r["tokens"])==(g,g-start,examples,tokens),
              "Stale cumulative counts")
        closed = not mixed and g in p.ends
        check((r["closed"] is not None)==closed, "Wrong consolidation position")
        if closed:
            calibration.append(check_calibration(tag,stage,opening,r["closed"],p.cal[stage-1],
                                                 lens,history,r["factors"]))
            history = r["factors"]
            stage,start = stage+1,g
        elif not mixed:
            check(history==r["factors"],"Old factors changed")
        check((r["model"] is not None)==(g in labels),"Wrong export position")
        parent = sha(path)
        if g in labels:
            n,k = labels[g]
            row = point(tag,n,k)
            check(tokens==int(row["target_tokens"]) and examples==int(row.get("actual_examples",
                  row.get("cumulative_examples"))), "Not comparable")
            if tensors:
                load_weights(where,r,mixed)
            checkpoints[n,k] = dict(r,record=parent,micro=micro)
    check(g==latest["step"] and latest["record"]==parent,"Incomplete training journal")
    if final:
        check(g==len(p.batches) and len(checkpoints)==len(labels) and
              len(calibration)==(0 if mixed else len(tasks)), "Incomplete requested trajectory")
        verify_tip(where,latest,r,mixed)
    return where, checkpoints, calibration


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    pick = cli.add_mutually_exclusive_group(required=True)
    pick.add_argument("--budget",type=int,choices=GRID)
    pick.add_argument("--prefix",type=int)
    cli.add_argument("--final",action="store_true")
    args = cli.parse_args()
    _,cuts,cal = verify_run(args.tag,args.budget,args.prefix,tensors=True,final=args.final)
    print(args.tag,list(cuts),len(cal),"confirmed task consolidations")

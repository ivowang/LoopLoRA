"""Audit raw training steps, teachers and token-level outputs before exporting text-free evidence."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import unicodedata
from zipfile import ZipFile

import numpy as np
import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.long_training_retention.measure import grade
from experiments.loop_correction import archive, serial_reference as serial
from experiments.loop_correction.prefix import load_prefix
from . import evaluate as ev, memory, train
from .evaluate import TAG, SERIAL_SOURCE
from .tracking import series

RECORDS = Path(__file__).resolve().parent / "records"
read = archive.read


def trials(r):
    """The zero trial reuses the pre-update value, after four failed forwards."""
    if not r["checks"]:
        require(r["scale"] == 1 and "measured" not in r, "Spurious backtracking")
        return 0
    bound = [max(train.EPS,x)+1.02e-6 for x in r["risk"]]
    require(len(r["measured"]) == len(bound) and r["scale"] in (1,.5,.25,.125,0)
            and all(0 <= x <= b for x,b in zip(r["measured"],bound))
            and (r["scale"] or r["measured"] == r["risk"]), "Failed accepted risk check")
    return {1:1,.5:2,.25:3,.125:4,0:4}[r["scale"]]


def cost(sizes, ids):
    rows = total = target = 0
    for i,j in ids:
        a,b = sizes[i][j]
        rows += 1
        total += a
        target += b
    return [rows, total, target]


def check_candidate(r, count):
    for key in ("risk","joint","separate","raw_joint","raw_separate","predicted"):
        require(len(r[key])==count and all(math.isfinite(x) for x in r[key]), "Invalid history vector")
    slack = min(max(train.EPS,prev)-after for prev,after in zip(r["risk"],r["predicted"]))
    require(r["over"] == sum(x>train.EPS for x in r["risk"]) and r["solver_fallback"] in (0,1)
            and slack >= -1e-6 and abs(slack-r["slack_min"])<1e-8
            and math.isfinite(r["gain"]) and r["gain"] >= r["tied_gain"] - 1e-10
            and r["motion"] <= r["radius"]*r["scale"]*(1+1.e-5) + 1.e-6, "Infeasible local step")


def check_growth(before, state, add):
    require(before.keys()==state.keys(), "Projection set changed")
    for name, val in state.items():
        prev, curr = before[name]["updates"],val["updates"]
        require(len(curr)==len(prev)+add and val["subspace"] is None, "Unexpected stage rank")
        for i,(a,b) in enumerate(curr):
            if i < len(prev):
                require(torch.equal(a,prev[i][0]) and torch.equal(b,prev[i][1]), "History changed")
            else:
                require(a.shape==(8,2048) and b.shape==(2048,8) and all(
                    t.dtype == torch.float32 and torch.isfinite(t).all() for t in (a,b)), "Invalid factors")


def pack_cell(src, meta, values):
    require([r["cluster"] for r in values]==list(range(len(values))) and
            all(r["value"] in (0,100) and r["valid"] in (0,1) for r in values), "Non-binary or duplicate prompt")
    result = {k:src[k] for k in ('k','position','ids','task','cap','model','decoder')}
    result.update({k:meta[k] for k in ('rows_sha256','score','projection_sha256','hardware','prompts',
                                      'peak','elapsed','sha256','texts')})
    result['pass'] = [int(r["value"]==100) for r in values]
    require(sum(result['pass'])==meta['score'] * len(values), "Unequal pass counts")
    for k in ('tokens','length','valid','identity_target','identity_output'):
        if k in values[0]:
            result[k] = [r[k] for r in values]
    return result


def check_serial(n, plan, sizes):
    evidence = serial.published(n,SERIAL_SOURCE)
    payload = serial.document(SERIAL_SOURCE,f"records/{n}.zip")
    with ZipFile(BytesIO(payload)) as z:
        base = f"sequential_lora/{TAG}/{n}/"
        cfg = json.loads(z.read(base+"manifest.json"))
        chunks = [z.read(name) for name in sorted(z.namelist())
                  if name.startswith(base+"records/") and name.endswith(".json")]
        logs = [json.loads(data) for data in chunks]
        keys = {r["step"]:sha256(buf).hexdigest() for r,buf in zip(logs,chunks)}
    first,_ = load_prefix(TAG,n)
    steps = [item for r in logs for item in r["updates"]]
    require(digest(cfg)==evidence["training"] and cfg["seed"]==101 and cfg["schedule"]==first["schedule"]
            and all(cfg[k]==first[k] for k in ('rank','optimizer','lr','tag','budget'))
            and cfg["order"]=="serial" and cfg["calibration"] is False and len(steps)==n//16
            and logs[0]["opened"]["initial"]==first["opening"]["initial"], "Different LoRA recipe")
    for i,(r,group) in enumerate(zip(steps, plan.batches,strict=True),1):
        require((r["g"],r["batch"],r["rows"],r["tokens"])==(i,digest(group),len(group),cost(sizes,group)[2]),
                "Serial training batches disagree")
    for stage in evidence['stages']:
        log = next(r for r in logs if r['step']==stage['step'])
        require(log['model']==stage['model'] and keys[stage['step']]==stage['record'], "Serial archive mismatch")
    s1 = next(r for r in logs if r["step"]==n//160)
    return dict(source=SERIAL_SOURCE,training=evidence["training"],schedule=cfg["schedule"],
                batches=serial.batches(steps),archive=sha256(payload).hexdigest(),steps=len(steps),
                same_first_factors=s1["factors"]==first["factors"],tokens=sum(s['tokens'] for s in steps))


def trace(scope, arm, n, plan, sizes):
    """Replay the exact read schedule and compute the extra work per stage."""
    from experiments.inflora_scaling import engine
    base = train.get_work(scope,arm,n)
    tasks,order,schedule = train.curriculum(n)
    prev,counts,start = train.opening(scope,n)
    cfg = train.specification(scope,arm,n,start,schedule,engine.identity(TAG))
    offset,steps = len(counts)*n//160,cfg["total_steps"]
    sig = digest(cfg)
    require(read(base/"manifest.json")==cfg and train.sealed(base,sig,offset,steps),
            "Unfinished or stale training")
    done = read(base/'complete.json')
    events = train.records(base/"events.jsonl",offset,offset+steps)
    require(len(events)==steps==(done['steps']) and plan.key==schedule
            and sum(r['tokens'] for r in events)==done['tokens']
            and sum(r['rows'] for r in events)==done['examples']
            and sum(len(r['old_ids']) for r in events)==done['old_examples']
            and sum(r['old_tokens'] for r in events)==done['old_tokens'], "Event totals changed")
    stages, summary = [], []
    use_memory = arm!='plain'
    constrained = arm not in ('plain','replay')
    for k in ev.wanted(scope,None):
        state,_ = ev.candidate_stage(base,scope,arm,n,k,schedule)
        meta = read(base/f'stage-{k}.json')
        anchor = k == len(counts)
        check_growth(prev,state,int(not anchor))
        prev = state
        require(meta['tokens']==tasks[k-1]['tokens'] and meta.get('anchor',False)==anchor, "Wrong cut")
        stages.append(meta)
        if anchor:
            continue
        ids = memory.selection(order,k-1) if use_memory else []
        teachers = [(i,v) for i,keys in enumerate(ids) if k-1==len(counts) or i==k-2 for v in keys]
        for kind in ('task','probes','checks','teachers'):
            meta[kind] = [0,0,0]
        meta['teachers'] = cost(sizes,teachers)
        a,b = (k-1)*n//160-offset,k*n//160-offset
        chunk = events[a:b]
        require(meta["training"] == digest(chunk), "Different stage log")
        for j,(row,group) in enumerate(zip(chunk,tasks[k-1]["groups"],strict=True)):
            old = memory.sample(ids,j)
            task = np.array(cost(sizes,group))
            probes = np.array(cost(sizes,enumerate(old)))
            require(row["stage"]==k and row["batch"]==digest(group) and row["old_ids"]==old
                    and (row['rows'],row['tokens'],row['old_tokens'])==(task[0],task[2],probes[2])
                    and row['checks']==(constrained and (j==0 or (j+1)%16==0 or j+1==len(chunk)))
                    and len(row.get('risk',[]))==len(ids), "Read schedule changed")
            if constrained:
                check_candidate(row,k-1)
            attempts = trials(row)
            for kind,c in zip(('task','probes','checks'),(task,probes,probes*attempts)):
                meta[kind] = (np.array(meta[kind])+c).tolist()
        summary += blocks(chunk)
    cloud = train.root()/'swanlab'/f'lgr-{scope}-{arm}-{n//1000}k'
    receipt = archive.cloud_receipt(read(cloud/'complete.json'),read(cloud/'verified.json'),sig,cloud.name)
    sealed = series(base)
    require(receipt['records']==len(sealed) and receipt['scalars']==sum(map(len,sealed.values())),
            "Incomplete SwanLab metrics")
    verified = {k:receipt[k] for k in ("state","metrics","scalars","signature","records","name")}
    return dict(configuration=cfg,stages=stages,completion=done,swanlab=verified,diagnostics=summary)


def blocks(events):
    """Compact per-100-step sums and means. Do not export prompts, indices or factors."""
    out = []
    for start in range(0,len(events),100):
        group = events[start:start+100]
        ref = group[0]
        tokens = sum(r['tokens'] for r in group)
        info = dict(k=ref['stage'],g=group[-1]['g'],steps=len(group),digest=digest(group),tokens=tokens,
                    rows=sum(r['rows'] for r in group),zero=sum(r["motion"]==0 for r in group),
                    ce=sum(r['ce']*r['tokens'] for r in group)/tokens)
        for metric in ("cos","magnitude","effective_rank","norm","motion","radius","alpha","risk"):
            if metric in ref:
                info[metric] = np.mean([r[metric] for r in group],axis=0).tolist()
        if 'risk' in ref:
            risks = np.asarray([r['risk'] for r in group])
            info['over_by_task'] = (risks>train.EPS).sum(0).tolist()
        if 'gain' in ref:
            for metric in ("joint","separate","raw_joint","raw_separate","gain","tied_gain",
                           "raw_gain","conflict","solver_fallback","over","checks"):
                info[metric] = sum(sum(r[metric]) if isinstance(r[metric],list) else r[metric] for r in group)
            info.update(scaled_gain=sum(r['gain']*r['scale'] for r in group),
                        improved=sum(r['gain']-r['tied_gain']>1.e-8 for r in group),
                        negative=sum(min(r['alpha'][:-1])<0 for r in group),
                        slack_min=min(r['slack_min'] for r in group),
                        trials=sum(trials(r) for r in group),reduced=sum(r['scale']<1 for r in group),
                        cancelled=sum(r['scale']==0 for r in group))
        out.append(info)
    return out


def prompt_split(train_rows,dev_rows):
    def keys(rows):
        return {" ".join(unicodedata.normalize("NFKC",r['prompt']).split()) for r in rows}
    unique = keys(dev_rows)
    require(len(unique)==len(dev_rows) and not unique.intersection(keys(train_rows)), "Overlapping prompts")


def generations(scope,arm,n,plan,names,dev,tok,require_driver=False):
    from experiments.inflora_scaling import evaluate as locked
    method,_ = ev.deployment(scope,arm)
    root = train.root()/'eval'/'vllm'
    decoder,code = None,None
    entries = []
    for k in ev.wanted(scope,None,arm):
        if scope == 'control':
            state,key = ev.control_stage(arm,n,k)
        else:
            state,key = ev.candidate_stage(train.get_work(scope,arm,n),scope,arm,n,k,plan.key)
        del state
        folder = root/method/TAG/str(n)/f"stage-{k}"
        projection = None
        for j,(task,rows) in enumerate(zip(names,dev,strict=True),1):
            header = read(folder/(task+'.json'))
            if code is None:
                code = header["source"]["decoder"]
                decoder = read(root/'decoders'/(code+'.json'))
                require(digest(decoder)==code and decoder['engine']=='vllm' and decoder['native']==locked.code_id()
                        and decoder['config']==vars(ev.common.config(TAG))
                        and decoder['evaluate']==sha(ev.common.__file__)
                        and decoder['deploy']==sha(Path(ev.common.__file__).with_name('deploy.py')), "Decoder drift")
            src = dict(task=task,position=j,model=key,kind="primary",engine="vllm",tag=TAG,budget=n,
                       method=method,k=k,depth=4,decoder=code,cap=locked.EVAL_TOKENS[task],
                       ids=digest([r['id'] for r in rows]))
            meta,items = ev.common.verify_file(folder,src,rows)
            ev.common.check_vllm(meta,items,rows,tok)
            require(meta['hardware']=='NVIDIA A800-SXM4-40GB' and meta['torch']==decoder['torch']
                    and (meta.get('driver')==sha(ev.__file__) or
                         (not require_driver and 'driver' not in meta and scope=='control'
                          and arm in ('inflora','mixed') and n==256000)), "Inconsistent driver")
            if projection is None:
                projection = meta['projection_sha256']
            require(projection==meta['projection_sha256'], "Q/V changed within stage")
            values = grade(task,rows,items,meta['score'])
            for row,item,val in zip(rows,items,values,strict=True):
                val.update(archive.identity_flags(task,row,item['prediction']))
            entries.append(pack_cell(src,meta,values))
    return dict(decoder=decoder,cells=entries)


def repeat_summary(primary,fresh):
    """Compare every field except elapsed time and peak GPU allocation."""
    def signature(data):
        cells=[{k:v for k,v in c.items() if k not in ('elapsed','peak')} for c in data['cells']]
        return digest(dict(data,cells=cells))
    key=signature(primary)
    require(fresh['cells'] and signature(fresh)==key,'Repeated generation differs from the primary record')
    return dict(method=fresh['method'],cells=len(fresh['cells']),rows=sum(len(c['pass']) for c in fresh['cells']),
                matched=key,driver=sha(ev.__file__))


def run(scope,n,arms,output=RECORDS,confirm_repeat=False):
    from transformers import AutoTokenizer
    from experiments.inflora_scaling import protocol as p
    model,_,names,depth = p.settings(TAG)
    require(model=='ouro' and depth==4 and len(names)==10, "Wrong suite")
    dev = p.inputs(TAG,"dev")
    for ref,rows in zip(p.inputs(TAG,"train"),dev,strict=True):
        require(len(rows)==256 and len(ref)==1600, "Incomplete split")
        prompt_split(ref,rows)
    tok = AutoTokenizer.from_pretrained(os.environ["LOOPLORA_OURO_SNAPSHOT"],trust_remote_code=True,
                                         local_files_only=True)
    plan,sizes = p.plan(TAG,n),p.lengths(TAG)
    _,paired = p.inspect(TAG,n,p.rep.plan(p.schedule_tag(TAG),'mixed'),sizes)
    require(paired['min_mixed_tasks']==10 and paired['inflora_sha256']==plan.key==digest(plan.batches),
            "Mismatch between full mixed and serial schedules")
    total = cost(sizes,(x for group in plan.batches for x in group))
    require(total[0]==n and total[2]==p.target(TAG,n), "Wrong training pool")
    for arm in arms:
        method,_ = ev.deployment(scope,arm)
        if arm == "serial":
            work = check_serial(n,plan,sizes)
        elif scope == "control":
            work = dict(source=train.SOURCE)
        else:
            work = trace(scope,arm,n,plan,sizes)
        actual = paired['mixed_sha256'] if arm=='mixed' else plan.key
        if scope=='control':
            work.update(schedule=actual)
        if arm=='mixed':
            work.update(min_tasks_per_batch=paired['min_mixed_tasks'],steps=paired['steps'],tokens=paired['target_tokens'])
        data = generations(scope,arm,n,plan,names,dev,tok,require_driver=confirm_repeat)
        data.update(scope=scope,arm=arm,tag=TAG,n=n,method=method,tasks=list(names),stream_budget=total,
                    schedule=actual,paired_order=plan.key,training=work)
        file = output/str(n)/(method+".json.gz")
        if confirm_repeat:
            result=repeat_summary(json.loads(gzip.decompress(file.read_bytes())),data)
            result['source']=sha(file)
            receipt=file.with_name('repeat-'+method+'.json')
            receipt.write_text(json.dumps(result,sort_keys=True)+'\n')
            print(method,result['rows'],'identical answers',flush=True)
            continue
        archive.save_gz(file,data)
        print(method,len(data['cells']),'verified cells',sha(file),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scope', choices=('fork','stream','control'))
    parser.add_argument('n',type=int,choices=train.BUDGETS)
    parser.add_argument('arms',nargs='+')
    parser.add_argument('--output',type=Path,default=RECORDS)
    parser.add_argument('--confirm-repeat',action='store_true',
                        help='Check a fresh evaluation against the existing records without replacing them')
    run(**vars(parser.parse_args()))

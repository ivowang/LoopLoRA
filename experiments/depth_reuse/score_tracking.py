"""Mirror only audited evaluation and forecast scalars to private SwanLab runs."""
import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
from statistics import fmean

from experiments.shared_loop.tracking_audit import check_series, path_for
from . import forecast_report as fr, ledger as l, scores as sc
from .tracking import write


def evaluation(tag,arm,rows,base=None):
    sc.validate(tag,arm,rows)
    intervention = arm in sc.intervention.MODES
    if intervention:
        l.require(base is not None, 'Expected the unmodified parent for diagnostics')
        sc.validate(tag,'ours',base)
        sc.same_first(rows,base)
        comparison = {(r['k'],r['position']):r for r in base}
    cells = {(c['k'],c['position']):c for c in rows}
    out = {}
    for k in sorted({r['k'] for r in rows}):
        row = [r for r in rows if r['k']==k]
        fields = {'task/'+r['task']:100*r['score'] for r in row}
        p = fmean(r['score']*100 for r in row[:k])
        fields.update({'eval/P':p,'eval/cap_rate':100*fmean(fmean(r['length']) for r in row[:k])})
        if intervention:
            # Effect of enabling the branch, or of applying the post-hoc scaling.
            sign = -1 if arm=='current-off' else 1
            effect = [sign*100*(r['score']-comparison[k,r['position']]['score']) for r in row[:k]]
            fields['change/current'] = effect[-1]
            if k>1:
                fields['change/old'] = fmean(effect[:-1])
        elif arm!='mixed':
            a = fmean(cells[i,i]['score']*100 for i in range(1,k+1))
            fields.update({'eval/A':a, 'eval/current':100*row[k-1]['score']})
            if k>1:
                fields.update({'eval/gap':a-p,'eval/old_net_drop':k/(k-1)*(a-p)})
        out[f'step-{l.END[tag][k-1]}'] = fields
    return out


def forecast(tag):
    data = fr.load(fr.REPORT/f'{tag}.json.gz')
    fr.audit(tag,data)
    out = {}
    for item in data['rows']:
        fields = {}
        for r in item['results']:
            label = r['mode']+('_1e5/' if r['fraction']==1.e-5 else '_1e4/')
            fields[label+'predicted'] = r['predicted_gain']
            fields[label+'old_ce_gain'] = -r['old_delta']
            fields[label+'new_ce_gain'] = -r['new_delta']
        out[f"step-{l.END[tag][item['stage']-2]}"] = fields
    return out,l.digest(data)


def build(key,arm):
    tag,_ = l.GROUPS[key]
    from . import stop_probe
    stop = key=='trace' and arm in stop_probe.PROBES
    align=arm in ('alignment-ours','alignment-projected')
    extra=arm in ('forecast','locality','depth-effects') and key!='trace-native'
    l.require(stop or align or arm in sc.allowed(key) or extra,'Unknown group')
    if stop:
        data,binding=stop_probe.series(arm)
    elif arm=='depth-effects':
        from . import depth_report
        data,binding=depth_report.series(key)
    elif align:
        from . import alignment_report as ar
        data,binding=ar.series(key,arm)
    elif arm=='forecast':
        data, binding = forecast(tag)
    elif arm=='locality':
        from . import locality_report as loc
        raw = l.load(loc.OUT/f'{tag}.json.gz')
        binding,data = l.digest(raw),{}
        for r in loc.verify(tag,raw):
            step = data.setdefault(f"step-{l.END[tag][r['stage']-2]}",{})
            label = f"{r['mode']}_cap{int(r['cap']*100)}/"
            for metric in ('predicted','held_prediction','symmetric','old_gain','new_gain'):
                step[label+metric] = r[metric]
    elif key=='crg' and arm in sc.FROZEN:
        data = evaluation(tag,arm,sc.existing(arm))
        binding = sc.FROZEN[arm][1]
    else:
        record = l.load(l.ROOT/key/f'{arm}-scores.json.gz')
        sc.verify(key,arm,record)
        parent = None
        if arm in sc.intervention.MODES:
            other = l.load(l.ROOT/key/'ours-scores.json.gz')
            sc.verify(key,'ours',other)
            parent = other['scores']['cells']
        data = evaluation(tag,arm,record['scores']['cells'],base=parent)
        binding = record['scores']['receipt']
    name = f'depth-reuse-eval-{key}-{arm}-256k'
    cfg = dict(project='loora',cohort=key,tag=tag,arm=arm,budget=256000,seed=101,depth=4,
               series=l.digest(data),binding=binding)
    if stop:
        cfg['role']='posthoc_current_off'
    if align:
        cfg['role']='entry_direction'
    if arm=='depth-effects':
        cfg['role']='posthoc_depth_effects'
    if arm in sc.intervention.MODES:
        cfg.update(role='decoder_intervention',parent=other['scores']['receipt'])
    l.require(data and all(math.isfinite(x) for row in data.values() for x in row.values()),
              'Invalid evaluation metric')
    return name,l.digest(cfg),cfg,data


def run(key,arm,verify=False):
    import swanlab
    name,sig,cfg,series = build(key,arm)
    base = Path(os.environ['DEPTH_REUSE_ROOT'])/'swanlab'/name
    base.mkdir(exist_ok=True,parents=True)
    done = base/'complete.json'
    with (base/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            meta = l.read(done)
            remote = swanlab.Api().run(path_for(meta,name,sig))
            keys,count = check_series(remote,series)
            result = dict(name=name,signature=sig,project='loora',state=remote.state,metrics=keys,
                          scalars=count,series=cfg['series'])
            write(base/'verified.json',result)
            target = l.ROOT/key/'tracking'/f'{arm}.json'
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                l.require(l.read(target)==result,'Changed remote receipt')
            else:
                write(target,result)
            print(name,remote.state,keys,count)
            return
        l.require(not done.exists(),'Already submitted, run --verify')
        opts = swanlab.Settings(interactive=False,terminal={'proxy_type':'none'},
                   probe={k:False for k in ('hardware','runtime','requirements','conda','git','swanlab','monitor')},
                   integration={'webhook':{'url':''}})
        rid = 'looplora_'+hashlib.sha256(sig.encode()).hexdigest()[:20]
        group = ('depth-reuse-diagnostic-' if cfg.get('role')=='posthoc_current_off' or arm in (*sc.intervention.MODES,'depth-effects') or arm.startswith('alignment-')
                 else 'depth-reuse-eval-')
        exp = swanlab.init(project='loora',group=group+key,experiment_name=name,
               mode='online',public=False,id=rid,settings=opts,logdir=str(base),config=cfg,
               on_online_error='raise',resume='allow')
        try:
            receipt = dict(name=name,project='loora',id=exp.id,url=str(exp.url),signature=sig)
            path_for(receipt,name,sig)
            for name_step,row in series.items():
                exp.log(row,step=int(name_step.split('-')[1]))
        except BaseException:
            exp.finish(state='aborted')
            raise
        exp.finish(state='success')
        write(done,receipt)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=list(l.GROUPS))
    p.add_argument('arm')
    p.add_argument('--verify',action='store_true')
    run(**vars(p.parse_args()))

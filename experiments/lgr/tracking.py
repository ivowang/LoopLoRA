"""Publish only sealed scalar steps. No prompts, logits, source or environment dumps."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text())


def digest(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def series(folder):
    cfg = read(folder/'manifest.json')
    if not (folder/'tip.json').exists():
        return {}
    tip = read(folder/'tip.json')
    offset = (8 if cfg['scope']=='fork' else 1)*cfg['budget']//160
    if tip['signature'] != digest(cfg) or not offset <= tip['g'] <= offset+cfg['total_steps']:
        raise ValueError("Unmatched training tip")
    out = {}
    with (folder/'events.jsonl').open() as f:
        for g in range(offset+1,tip['g']+1):
            row = json.loads(f.readline())
            if row['g'] != g:
                raise ValueError("Unordered events")
            if g != offset+1 and g%10 and g != offset+cfg['total_steps']:
                continue
            fields = {'train/'+k:row[k] for k in ('stage','ce','norm','tokens','old_tokens','motion',
                      'radius','gain','tied_gain','raw_gain','conflict','over','scale','effective_rank') if k in row}
            for k in ('risk','separate','joint'):
                if k in row:
                    fields['history/'+k] = sum(row[k])/len(row[k])
            out[f'step-{g}'] = fields
    return out


def run(scope,arm,n,verify=False):
    import swanlab
    base = Path(os.environ['LGR_ROOT'])
    folder = base/scope/str(n)/arm
    cfg = read(folder/'manifest.json')
    if (scope,arm,n)!=(cfg['scope'],cfg['arm'],cfg['budget']):
        raise ValueError("Manifest does not identify this experiment")
    sig = digest(cfg)
    name = f'lgr-{scope}-{arm}-{n//1000}k'
    disk = base/'swanlab'/name
    disk.mkdir(parents=True,exist_ok=True)
    with (disk/'lock').open('a') as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify:
            from experiments.shared_loop.tracking_audit import path_for, check_series
            meta = read(disk/'complete.json')
            remote = swanlab.Api().run(path_for(meta,name,sig))
            keys, count = check_series(remote,series(folder))
            record = dict(name=name,project='loora',signature=sig,run_id=meta['id'],
                          metrics=keys,scalars=count,state=remote.state)
            (disk/'verified.json').write_text(json.dumps(record))
            print(record)
            return
        if (disk/'complete.json').exists():
            raise ValueError("Tracking record already sealed")
        settings = swanlab.Settings(interactive=False, terminal={'proxy_type':'none'},
                    probe={k:False for k in ('hardware','runtime','requirements','conda','git','swanlab','monitor')},
                    integration={'webhook':{'url':''}})
        rid = 'looplora_'+hashlib.sha256(sig.encode()).hexdigest()[:20]
        log = swanlab.init(project='loora',group='lgr-ouro-crg-101',experiment_name=name,public=False,
                           mode='online',id=rid,config={k:v for k,v in cfg.items() if k!='sources'},
                           settings=settings,on_online_error='raise',resume='allow',logdir=str(disk))
        receipt = dict(name=name,signature=sig,project='loora',id=log.id,url=str(log.url))
        (disk/'run.json').write_text(json.dumps(receipt))
        seen = set()
        try:
            while True:
                done = (folder/'complete.json').exists()
                for key, fields in series(folder).items():
                    if key not in seen:
                        log.log(fields, step=int(key.split('-')[-1]))
                        seen.add(key)
                if done and 'step-'+str(read(folder/'complete.json')['g']) in seen:
                    break
                time.sleep(40)
        except BaseException:
            log.finish(state='aborted')
            raise
        log.finish(state='success')
        (disk/'complete.json').write_text(json.dumps(dict(receipt,records=len(seen))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scope',choices=['fork','stream'])
    parser.add_argument('arm')
    parser.add_argument('n',type=int)
    parser.add_argument('--verify',action='store_true')
    run(**vars(parser.parse_args()))

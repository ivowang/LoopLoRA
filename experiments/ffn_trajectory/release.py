"""Regenerate the complete evidence package offline. Never reads credentials or invokes a GPU."""
import argparse
from collections import Counter
from pathlib import Path
import tempfile

from experiments.long_training_retention.catalog import require, sha
from . import records as a, journal, cells, probe_report, diagnosis, old_cells, results


def names():
    return {f'ffn-trajectory-{tag}-{part}' for tag in a.TAGS
            for part in ('probe','local','eval','decompose',*(f'train-k{k}' for k in a.stages(tag)))}


def same(old,new):
    files=lambda d:{p.name for p in d.iterdir() if p.is_file()}
    require(files(old)==files(new), 'Missing or extra published tables')
    for name in files(new):
        if name.endswith('.png'):
            require((old/name).stat().st_size>0 and (new/name).stat().st_size>0, 'Empty plot')
        else:
            require((old/name).read_bytes()==(new/name).read_bytes(),f'Changed table {name}')


def inventory():
    logs=[]
    hashes=[]
    seconds=Counter()
    for tag in a.TAGS:
        def receipt(file,obj,kind,elapsed):
            log=obj['log'] if 'log' in obj else obj
            logs.append(log)
            seconds[tag,kind]+=elapsed
            hashes.append(dict(tag=tag,record=str(file.relative_to(a.HERE)),sha256=sha(file)))
        for mode in ('probe','local','decompose'):
            p=a.path(tag,mode)
            obj=a.ledger.load(p)
            receipt(p,obj,mode,sum(r['seconds'] for r in obj['rows']))
            if mode=='probe':
                seconds[tag,'history']=sum(r['seconds'] for r in obj['history'])
                seconds[tag,'selection']=sum(r['seconds'] for r in obj['metadata'])
        elapsed=0.
        for k in a.stages(tag):
            p=journal.location(tag,k)
            rec=a.ledger.load(p)
            receipt(p,rec,'paired_training',rec['complete']['seconds'])
            p=cells.location(tag,k)
            group=a.ledger.load(p)
            elapsed+=sum(t['elapsed'] for m in cells.GENERATED for t in group['cells'][m])
            hashes.append(dict(tag=tag,record=str(p.relative_to(a.HERE)),sha256=sha(p)))
        p=a.path(tag,'eval/log')
        receipt(p,a.ledger.load(p),'vllm',elapsed)
    require(len(logs)==len(names())==len({v['run_id'] for v in logs}) and {v['name'] for v in logs}==names()
            and all(v['project']=='loora' and v['state']=='FINISHED' for v in logs), 'Incomplete logging inventory')
    require({str(p.relative_to(a.HERE)) for p in a.OUT.rglob('*.json.gz')}=={v['record'] for v in hashes},
            'Unexpected extra record or missing evidence')
    for name,rows in [('sources',hashes),('swanlab',logs),
                      ('time',[dict(tag=t,part=m,seconds=v) for (t,m),v in sorted(seconds.items())])]:
        probe_report.write_csv(a.REPORT/f'{name}.csv',rows)
    print(len(hashes),'archives,',len(logs),'verified runs,',sum(v['scalars'] for v in logs),'scalars')


def generate():
    probe_report.report()
    probe_report.report(True)
    old_cells.report()
    diagnosis.report()
    results.run()
    inventory()


def check():
    original=a.REPORT
    with tempfile.TemporaryDirectory(prefix='ffn-check-') as d:
        try:
            a.REPORT=Path(d)
            generate()
            same(original,a.REPORT)
        finally:
            a.REPORT=original
    print('All Markdown and CSV files match. PNGs regenerated without comparing renderer-specific bytes.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    check() if p.parse_args().check else generate()

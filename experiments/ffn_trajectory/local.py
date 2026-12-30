"""Post-hoc smaller steps after inspecting the original 0.01 and 0.001 results."""
import argparse
import time
from unittest.mock import patch

import torch
from experiments.long_training_retention.catalog import digest,require
from . import probe
from .runtime import Frozen, root, signature, jsonfile, write_json, TAGS
from .features import inputs, Branch


def rates():
    return (.00003,.0001,.0003,.0006,-.0003)


def run(tag,stages):
    from experiments.ouro_crg_full_sft.common import lock
    net = Frozen(tag)
    d = root()/tag/'local'
    d.mkdir(parents=True,exist_ok=True)
    for k in stages:
        p = d/f'{k}.json'
        main = jsonfile(root()/tag/'probe'/p.name)
        t = time.monotonic()
        with lock(d/f'{k}.lock'):
            payload,receipt = inputs(net,k)
            require(main['selection']==receipt and main['source']==net.identity and
                    main['version']==signature('probe','features','collect'), 'Changed entry or code')
            version = signature('local','probe','features','collect')
            if p.exists():
                require(jsonfile(p)['parent']==digest(main) and jsonfile(p)['version']==version,
                        'Changed small-step result')
                continue
            torch.cuda.reset_peak_memory_stats()
            arms = {name:Branch(part,payload['scale'],part['step'].cuda())
                    for name,part in payload['choices'].items()}
            results = []
            with patch.object(probe,'rates',rates):
                for j,ref in enumerate(main['tasks'],1):
                    held = net.ids[j-1][2]
                    trial = probe.test_task(net,j,held if j==k else held[:16],arms)
                    require(all(trial[key]==ref[key] for key in ref if key!='trials'),'Changed baseline or rows')
                    results.append(trial)
                    print(tag,k,'local',j,round(time.monotonic()-t,2),flush=True)
            write_json(p,dict(parent=digest(main),version=version,source=net.identity,stage=k,
                              selection=receipt,tasks=results,seconds=time.monotonic()-t,
                              peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=TAGS)
    p.add_argument('stages',nargs='+',type=int)
    args=p.parse_args()
    run(args.tag,args.stages)

"""Validate completed streams before the resume code opens the journal."""
import argparse
import json
import os
from pathlib import Path

from experiments.lgr.tracking import read, digest


def protect(folder):
    if not (folder/'complete.json').exists():
        return
    cfg = read(folder/'manifest.json')
    done = read(folder/'complete.json')
    if not (folder/'tip.json').exists():
        raise ValueError('Missing tip on a completed stream. Preserve the tape.')
    tip = read(folder/'tip.json')
    n = cfg['total_steps']
    if any(r['g'] != n or r['signature'] != digest(cfg) for r in (done,tip)):
        raise ValueError('Completed stream conflicts with its latest restart')
    with (folder/'events.jsonl').open() as fin:
        rows = [json.loads(line) for line in fin]
    if len(rows)!=n or digest(rows)!=done['records'] or [r['g'] for r in rows]!=list(range(1,n+1)):
        raise ValueError('Completed stream has a changed journal')


def protocol_guard(root, module, tag, arm):
    is_packed = 'packed' in root.resolve().name
    packed = module == 'packed' or (module == 'reference' and arm.endswith('-packed'))
    if is_packed != packed or (packed and tag != 'ouro-trace'):
        raise ValueError('Native and packed protocols require different roots')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('module',choices=['train','packed','reference'])
    p.add_argument('tag')
    p.add_argument('arm')
    p.add_argument('--budget',type=int,default=256000)
    args,_=p.parse_known_args()
    root=Path(os.environ['DEPTH_REUSE_ROOT'])
    protocol_guard(root,args.module,args.tag,args.arm)
    if args.module!='reference':
        protect(root/args.tag/str(args.budget)/args.arm)

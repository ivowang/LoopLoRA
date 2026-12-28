"""All 16 loop subsets for a single frozen, preselected dev checkpoint per benchmark."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import torch

from . import depth_report as dr, deploy, evaluate as ev, guard, ledger as l, response


def subset(state,k,mask):
    """Keep the full prefix and every shared column. Never mutate the parent."""
    l.require(type(mask) is int and 0<=mask<16 and k>1, 'Wrong loop mask')
    out = {}
    for name,layer in state.items():
        updates=layer['updates']
        l.require(len(updates)==k and layer['subspace'] is None,'Wrong committed stage')
        a,b=updates[-1]
        l.require(a.shape==(4,10,b.shape[0]) and b.shape[1]==10,'Expected the full 8+2 update')
        u=a.clone()
        for i in range(4):
            if not mask & (1<<i):
                u[i,8:].zero_()
        out[name]=dict(subspace=None,updates=[*updates[:-1],(u,b)])
    return out


def verify_subset(parent,out,k,mask):
    """Check untouched entries against the parent and bind the four modified row blocks."""
    l.require(parent.keys()==out.keys()==l.PROJECTIONS,'Unexpected Q/V subset')
    for name,item in parent.items():
        prior,new=item['updates'],out[name]['updates']
        a,b=prior[-1]
        u,v=new[-1]
        l.require(len(prior)==len(new)==k and all(x is y for x,y in zip(prior[:-1],new[:-1],strict=True))
                  and b is v and torch.equal(a[:,:8],u[:,:8]),'Changed shared or previous factors')
        for i,bit in enumerate(dr.bits(mask)):
            l.require(torch.equal(a[i,8:],u[i,8:]) if bit=='1' else not u[i,8:].count_nonzero(),
                      'Incorrect depth mask')
    return l.digest(response.factor_hashes(out))


def projection_hashes(layouts):
    """Hash actual installed Q and V independently for each call."""
    fingerprints=[hashlib.sha256() for _ in range(4)]
    for layer in layouts:
        for h,weight in zip(fingerprints,layer.layers,strict=True):
            shards=weight.split(layer.widths)
            for i,name in zip(layer.slots,layer.name,strict=True):
                h.update(name.encode())
                h.update(memoryview(shards[i].detach().contiguous().view(torch.uint8).cpu().numpy()))
    return [h.hexdigest() for h in fingerprints]


def decode(backend,worker,folder,header,info,state,panel,dev):
    results=[]
    with deploy.installed(backend.engine.llm_engine,worker,state) as folded:
        calls=projection_hashes(worker.layouts)
        for item,rows in zip(panel,dev,strict=True):
            if not (folder/(item['task']+'.json')).exists():
                torch.cuda.reset_peak_memory_stats()
                start=time.monotonic()
                answers,stats=ev.common.generate_vllm(backend,worker,rows,item['cap'])
                stats.update(elapsed=time.monotonic()-start,projection_sha256=folded,driver=header['driver'],
                             hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),
                             gpu=str(torch.cuda.get_device_properties(0).uuid),peak=torch.cuda.max_memory_allocated())
                ev.common.store_file(folder,ev.source(header,info,item),rows,answers,stats)
            results.append(ev.audit(folder,header,info,item,rows,backend.tokenizer,folded))
    return results,calls


def run(key):
    from experiments.inflora_scaling import evaluate as ie
    from experiments.ouro_crg_full_sft.common import lock,log

    root=Path(os.environ['DEPTH_REUSE_ROOT'])
    master,reference=dr.parents(key)
    tag,k=master['tag'],master['stage']
    guard.protocol_guard(root,'packed' if key=='trace' else 'train',tag,'ours')
    l.require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1','2','3') and
              os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and torch.cuda.device_count()==1,
              'One of GPUs 0 to 3 is required')
    base=root/tag/'256000'
    path=base/'ours'/f'stage-{k}.pt'
    l.require(l.sha(path)==master['weights'],'Changed case checkpoint')
    state=response.load(path)
    l.require(l.digest(response.factor_hashes(state))==master['factors'],'Changed task prefix')
    spec,panel=ev.reference(tag)
    model,_,names,depth=ie.settings(tag)
    dev=ie.inputs(tag,'dev')
    l.require(spec==ev.ref.decoder(ie) and vars(ev.common.config(tag))==spec['config']
              and ev.driver()==master['driver'] and model=='ouro' and depth==4
              and list(names)==[p['task'] for p in panel],'Decoder changed')
    for item,rows in zip(panel,dev,strict=True):
        l.require(item['cap']==ie.EVAL_TOKENS[item['task']] and item['rows']==len(rows)
                  and item['ids']==l.digest([x['id'] for x in rows])
                  and item['hardware']==torch.cuda.get_device_name(),'Expected original task order')
    dest=base/'depth-effects'
    rows={}
    with lock(dest/'worker.lock'), ev.common.engines(tag,'vllm',ie) as (backend,worker):
        l.require(len(worker.layouts)==24,'Incomplete model')
        # Check both endpoints first. Remaining subsets never select another run.
        for mask in (0,15,*range(1,15)):
            value=dr.bits(mask)
            alt=subset(state,k,mask)
            token=verify_subset(state,alt,k,mask)
            header,info=dr.descriptor(master,mask,token)
            cells,calls=decode(backend,worker,dest/value,dict(header,decoder=spec),info,alt,panel[:k],dev[:k])
            rows[value]=dict(factors=token,cells=cells,calls=calls)
            if mask:
                dr.check_calls(rows)
            outcome=dr.check(master,reference,mask,rows[value])
            log('depth_effects',key=key,mask=value,old=outcome['old'],current=outcome['new'],seen=outcome['seen'])
            del alt
    dr.archive(key,dict(header=master,subsets=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['crg','trace'])
    run(**vars(p.parse_args()))

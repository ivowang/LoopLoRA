"""Score independent FFN switches with the frozen eager vLLM Ouro-4 decoder."""
import argparse
from contextlib import AbstractContextManager
import os
import time

import torch

from experiments.long_training_retention.catalog import digest, require, sha
from experiments.depth_reuse import ledger, deploy, evaluate as ev
from . import core, collect, train
from .runtime import TAGS, root, jsonfile, write_json, signature, weights, base_rows


COMMON=('position','task','ids','prompts','decoder','cap','hardware','projection_sha256','rows_sha256',
        'values','score','valid','length','tokens','texts','cluster','trim')
MODES=('entry',*train.ARMS)


def replay(row,ref):
    """The raw row digest includes token ids, finish reasons and per-question text."""
    different=[key for key in COMMON if row[key]!=ref[key]]
    require(not different, f'Zero-output replay differs in {different}')


class DownHooks(AbstractContextManager):
    """Cache four columns at each physical layer, only inside the current forward.

    Ouro runs the same packed tokens at all four depths. The QKV hook tied to
    current_ut advances the layout counter immediately before each MLP call.
    """
    def __init__(self,layers,worker,branch):
        self.layers,self.worker,self.branch=layers,worker,branch
        self.handles=[]
        self.past=[[] for _ in layers]
        self.n=0
        self.witness=[]
        self.sample=None
        require(len(layers)==len(worker.layouts)==len(branch['idx']) and worker.depth==4 and
                all(l.count==0 for l in worker.layouts), 'Unmatched QKV and FFN layers')

    def hook(self,i):
        def write(module,args,output):
            count,j=divmod(self.n,len(self.layers))
            require(j==i and self.worker.layouts[i].count==count+1, 'Wrong down projection call')
            x=args[0]
            y,bias=output
            require(x.ndim==y.ndim==2 and len(x)==len(y) and bias is None, 'Expected TP1 packed linear')
            self.n+=1
            d=count%4
            b=self.branch
            buf=self.past[i]
            require(len(buf)==d and (d==0 or len(buf[0])==len(x)), 'Stale token cache')
            buf.append(x.index_select(1,b['idx'][i]))
            if d<3:
                return output
            z=torch.stack(buf)
            buf.clear()
            out=core.write(y,z,b['a'][i],b['v'][i],b['scale'][i])
            # Sample the first forward, without synchronizing the host in the token loop.
            if count==3:
                self.witness.append((out[:32].float()-y[:32].float()).square().sum())
            return out,bias
        return write

    def check(self):
        require(self.n>0 and self.n%(4*len(self.layers))==0 and not any(self.past)
                and len(self.witness)==len(self.layers), 'Partial FFN forward')
        calls=self.worker.check()
        require(self.n==4*len(self.layers)*calls,'Mismatch between attention and MLP passes')
        self.sample=float(torch.stack(self.witness).sum())
        self.witness.clear()
        self.n=0
        return calls

    def __enter__(self):
        try:
            for i,layer in enumerate(self.layers):
                self.handles.append(layer.mlp.down_proj.register_forward_hook(self.hook(i)))
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __exit__(self,kind,*_):
        self.close()
        if kind is None:
            require(not self.n and not any(self.past) and not self.witness, 'Unverified FFN calls')


def trained(tag,k,source):
    """Read weights only after both branches and all canonical steps are sealed."""
    d=root()/tag/'train'/str(k)
    meta=jsonfile(d/'complete.json')
    cfg=meta['config']
    payload,receipt=collect.read(root()/tag/'selection',str(k))
    require(receipt['source']==cfg['source']==source and cfg['stage']==receipt['stage']==k
            and cfg['version']==signature('train','features','collect') and cfg['selection']==digest(receipt)
            and cfg['schedule']==ledger.SCHEDULE[tag] and cfg['steps']==ledger.END[tag][k-1]-ledger.END[tag][k-2]
            and cfg['task']==ledger.TASKS[tag][k-1] and cfg['seed']==101 and cfg['depth']==4
            and cfg['parameters']==196608 and cfg['lr']==train.LR and cfg['clip']==1.
            and cfg['cap']==.1 and cfg['nominal_rows']==256000 and meta['parity']['exact']
            and meta['weights']==sha(d/'branches.pt') and meta['events']==sha(d/'events.jsonl'),
            'Unverified FFN training')
    branches=torch.load(d/'branches.pt',map_location='cpu',weights_only=True)
    require(set(branches)==set(train.ARMS),'Unpaired branches')
    for mode,b in branches.items():
        original=payload['choices'][mode]
        require(set(b)=={'v','idx','a','scale','cost'} and torch.equal(b['scale'],payload['scale'])
                and all(torch.equal(b[t],original[t]) for t in ('idx','a','cost'))
                and b['idx'].dtype==torch.long and all(x.dtype==torch.float32 for l,x in b.items() if l!='idx')
                and b['v'].shape==(24,4,2048) and torch.isfinite(b['v']).all()
                and (b['v'].norm(dim=(1,2))>0).all() and core.energy(b['v'],b['cost']).max()<=.10001,
                'Changed channel, branch weight or energy cap')
    branches['entry']=dict(branches['trajectory'],v=torch.zeros_like(branches['trajectory']['v']))
    return meta,branches


def describe(spec,source,meta,k,mode):
    tag=source['tag']
    driver=digest(dict(qv=ev.driver(),ffn=signature('evaluate','features','collect','train')))
    header=dict(tag=tag,budget=256000,depth=4,seed=101,schedule=ledger.SCHEDULE[tag],
                arm='ffn-'+mode,decoder=spec,driver=driver)
    info=dict(stage=k,signature=digest(header),weights=digest([source,meta['weights'],mode]),
              training=digest(meta),entry=source)
    return header,info


def decode(backend,hooks,folder,header,info,panel,rows,folded,zero):
    task=panel['task']
    path=folder/(task+'.json')
    if not path.exists():
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        items,extra=ev.common.generate_vllm(backend,hooks,rows,panel['cap'])
        extra.update(elapsed=time.monotonic()-start,projection_sha256=folded,driver=header['driver'],
                     hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),
                     peak=torch.cuda.max_memory_allocated(),sample=hooks.sample)
        ev.common.store_file(folder,ev.source(header,info,panel),rows,items,extra)
    cell=ev.audit(folder,header,info,panel,rows,backend.tokenizer,folded)
    cell['sample']=jsonfile(path)['sample']
    require((cell['sample']==0. if zero else 0.<cell['sample']<float('inf')), 'Incorrect FFN activation')
    return cell


def evaluate(backend,worker,spec,panel,dev,tag,k):
    state,key,projection=weights(tag,k-1)
    source=dict(tag=tag,stage=k-1,model=key,projection=projection)
    meta,branches=trained(tag,k,source)
    engine=backend.engine.llm_engine
    runner=engine.model_executor.driver_worker.worker.model_runner.get_model()
    layers=runner.model.layers
    require(len(layers)==24 and runner.model.total_ut_steps==4, 'Wrong Ouro model')
    ref={(r['k'],r['position']):r for r in base_rows(tag)}
    cells={}
    with deploy.installed(engine,worker,state) as folded:
        require(folded==projection, 'Changed Q/V fold')
        for mode in MODES:
            folder=root()/tag/'generations'/str(k)/mode
            header,info=describe(spec,source,meta,k,mode)
            branch={n:t.cuda() for n,t in branches[mode].items()}
            with DownHooks(layers,worker,branch) as hooks:
                cells[mode]=[]
                for item,rows in zip(panel[:k],dev[:k],strict=True):
                    cell=decode(backend,hooks,folder,header,info,item,rows,folded,mode=='entry')
                    if mode=='entry':
                        replay(cell,ref[k-1,cell['position']])
                    cells[mode].append(cell)
                    print(tag,k,mode,item['task'],round(100*cell['score'],4),
                          round(cell['elapsed'],2),flush=True)
    cells['fisher']=[ref[k,j] for j in range(1,k+1)]
    result=dict(stage=k,source=source,training=digest(meta),driver=header['driver'],cells=cells)
    receipt=root()/tag/'eval'/f'{k}.json'
    if receipt.exists():
        require(jsonfile(receipt)==result, 'Changed existing result')
    else:
        write_json(receipt,result)


def run(tag,stages):
    from experiments.inflora_scaling import evaluate as ext
    from experiments.ouro_crg_full_sft.common import lock
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1','2','3') and
            os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and torch.cuda.device_count()==1,
            'Requires one of GPU 0-3')
    require(stages and len(set(stages))==len(stages) and min(stages)>=2 and max(stages)<=len(ledger.END[tag]),
            'Expected unique switches')
    spec,panel=ev.reference(tag)
    model,_,names,depth=ext.settings(tag)
    dev=ext.inputs(tag,'dev')
    require(ev.ref.decoder(ext)==spec and vars(ev.common.config(tag))==spec['config']
            and model=='ouro' and depth==4 and list(names)==[p['task'] for p in panel],
            'Changed dev panel or decoder')
    for item,rows in zip(panel,dev,strict=True):
        require(item['cap']==ext.EVAL_TOKENS[item['task']] and item['rows']==len(rows)
                and item['ids']==digest([r['id'] for r in rows]) and item['hardware']==torch.cuda.get_device_name(),
                'Changed task data or hardware')
    with ev.common.engines(tag,'vllm',ext) as (backend,worker):
        for k in stages:
            with lock(root()/tag/'eval'/f'{k}.lock'):
                evaluate(backend,worker,spec,panel,dev,tag,k)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag',choices=TAGS)
    p.add_argument('stages',nargs='+',type=int)
    run(**vars(p.parse_args()))

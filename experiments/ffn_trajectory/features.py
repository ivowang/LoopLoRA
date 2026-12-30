"""Selection provenance, shared frozen prefix and differentiable final pass."""
import torch
from experiments.long_training_retention.catalog import digest, require
from . import core
from .runtime import Watch, root, base_rows
from .collect import read


def inputs(net,k):
    """Before any use, bind all selection receipts to the same chronological Fisher data."""
    tag = net.tag
    entry = net.activate(k-1)
    checkpoints = {r['k']:r for r in base_rows(tag)}
    history = []

    def verify(record,task,ids):
        rows = net.examples(task,ids)
        require(record['ids']==digest(ids) and record['rows']==len(ids)
                and record['input']==sum(len(r.ids)-1 for r in rows)
                and record['targets']==sum(len(r.target_ids) for r in rows), 'Calibration set mismatch')

    for i in range(1,k):
        _,meta = read(root()/tag/'history',str(i))
        source = meta['source']
        require(source == dict(stage=i,tag=tag,model=checkpoints[i]['model'],
                               projection=checkpoints[i]['projection_sha256']), 'Wrong Fisher history')
        a,b,_ = net.ids[i-1]
        verify(meta['train'],i,a+b)
        history.append(digest(meta))
    data,meta = read(root()/tag/'selection',str(k))
    a,b,c = net.ids[k-1]
    require(meta['stage']==k and meta['source']==entry and meta['history']==history
            and meta['held']==digest(c) and len(c)==meta['held_rows'], 'Wrong selection or probes')
    verify(meta['a'],k,a)
    verify(meta['b'],k,b)
    return data,digest(meta)


def gather_past(x,b):
    """Causal control. Padding and the unscored EOS input do not have successors."""
    idx = torch.arange(x.size(1),device=x.device).expand(3,-1).clone()
    idx[:,b.valid] = b.valid[b.past]
    return torch.gather(x,1,idx.unsqueeze(2).expand_as(x))


def make_prefix(net,b,arms):
    names = list(arms)
    idx = torch.cat([arms[name].idx for name in names],1)
    selected = [[] for _ in net.layers]

    def read(i,d,x,y):
        selected[i].append(x.reshape(-1,x.shape[-1]).index_select(1,idx[i]))

    with torch.no_grad(), Watch(net.layers,read,3):
        h = net.hidden(b,3)
    cached = {name:[] for name in names}
    for values in selected:
        for name, part in zip(names,torch.stack(values).split(4,-1),strict=True):
            cached[name].append(gather_past(part,b) if name=='shuffled' else part)
    return h,cached


@torch.no_grad()
def projection(v,cost,limit=.10):
    multiplier = limit / core.energy(v,cost).clamp_min(limit)
    v.mul_(multiplier[:,None,None])
    return multiplier


class Branch:
    def __init__(self,params,scale,v):
        self.idx,self.a,self.cost = (params[n].to(v.device) for n in ('idx','a','cost'))
        self.scale,self.v = scale.to(v.device),v
        self.meter = None

    def hook(self,prev):
        def apply(i,d,x,y):
            if d != 3:
                raise ValueError("Injection outside fourth call")
            current = x.reshape(-1,x.shape[-1]).index_select(1,self.idx[i])
            z = torch.cat([prev[i], current.unsqueeze(0)])
            out = core.write(y,z,self.a[i],self.v[i],self.scale[i])
            if self.meter is not None:
                valid, stats = self.meter
                with torch.no_grad():
                    diff = (out.float()-y.float()).reshape(-1,y.shape[-1]).index_select(0,valid)
                    stats[i].add_(diff.square().sum()/y.shape[-1]/self.scale[i].square())
            return out
        return apply

    def final(self,net,b,h,prev):
        with Watch(net.layers,self.hook(prev),1,3):
            return net.hidden(b,1,h)

    def export(self):
        return {key:getattr(self,key).detach().cpu() for key in ('idx','a','cost','scale','v')}

"""Re-evaluate temporary updates on independent training probes without optimizer steps."""
import argparse
import time
import torch
from torch.nn import functional as F
from experiments.long_training_retention.catalog import digest, require
from .runtime import Frozen, root, signature, jsonfile, write_json, TAGS
from .features import inputs, Branch, make_prefix


def rates():
    return (.001,.003,.01,.03,.10,-.01)


def divergence(logp, logq):
    """Forward KL from the entry logits at the same gold prefixes, summed over tokens."""
    return (logp.exp()*(logp-logq)).sum()


@torch.no_grad()
def test_task(net,j,ids,branches):
    rows = net.examples(j,ids)
    tokens = sum(len(row.target_ids) for row in rows)
    count = sum(len(row.ids)-1 for row in rows)
    sums = torch.zeros(len(branches),len(rates()),26,device='cuda')
    base = torch.zeros((),device='cuda')
    for block in net.pieces(rows,calibration=True):
        b = net.batch(block,shuffle=True)
        h,prev = make_prefix(net,b,branches)
        unmodified = net.hidden(b,1,h)
        logp = net.logits(b,unmodified).log_softmax(-1)
        base.add_(F.nll_loss(logp,b.gold,reduction='sum'))
        for i,(name,branch) in enumerate(branches.items()):
            v = branch.v
            for n,rho in enumerate(rates()):
                record = sums[i,n]
                branch.v = v*rho
                branch.meter = (b.valid,record[2:])
                moved = branch.final(net,b,h,prev[name])
                logq = net.logits(b,moved).log_softmax(-1)
                record[0].add_(F.nll_loss(logq,b.gold,reduction='sum'))
                record[1].add_(divergence(logp,logq))
                del logq,moved
            branch.v = v
            branch.meter = None
        del h,prev,logp
    base = float(base)/tokens
    sums = sums.cpu()
    require(torch.isfinite(sums).all() and sums[:,:,1].min()>=-1.e-5*tokens,
            'Nonfinite effect or negative KL')
    records = []
    for i,name in enumerate(branches):
        for n,rho in enumerate(rates()):
            result = sums[i,n]
            records.append(dict(arm=name,rho=rho,ce=float(result[0])/tokens,
                                kl=float(result[1])/tokens,response=float((result[2:].mean()/count).sqrt())))
    return dict(position=j, ids=digest(ids), rows=len(rows), tokens=tokens, input=count,
                base=base, trials=records)


def run(tag,stages):
    from experiments.ouro_crg_full_sft.common import lock
    d = root()/tag/'probe'
    d.mkdir(parents=True,exist_ok=True)
    net = Frozen(tag)
    for k in stages:
        path = d/f'{k}.json'
        with lock(d/f'{k}.lock'):
            t = time.monotonic()
            payload,receipt = inputs(net,k)
            version = signature('probe','features','collect')
            if path.exists():
                ref = jsonfile(path)
                require(ref['selection']==receipt and ref['version']==version
                        and len(ref['tasks'])==k and ref['stage']==k, 'Invalid existing probe')
                continue
            torch.cuda.reset_peak_memory_stats()
            parity = net.parity(k)
            arms = {name:Branch(part,payload['scale'],part['step'].cuda())
                    for name,part in payload['choices'].items()}
            results = []
            for j in range(1,k+1):
                held = net.ids[j-1][2]
                results.append(test_task(net,j,held if j==k else held[:16],arms))
                print(tag,k,'measured',j,round(time.monotonic()-t,2),flush=True)
            write_json(path,dict(source=net.identity,stage=k,version=version,selection=receipt,
                       parity=parity,tasks=results,seconds=time.monotonic()-t,
                       peak_mib=torch.cuda.max_memory_allocated()//2**20))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag',choices=TAGS)
    p.add_argument('stages',nargs='+',type=int)
    args = p.parse_args()
    run(args.tag,args.stages)

"""Check InfLoRA's historical signal, including a direct FP64 old-input pass."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lgr.report import save
from experiments.long_training_retention.catalog import digest, require
from experiments.loop_correction.prefix import load_backend
from . import optimizer, snapshots, train, transfer

ARM='inflora-loop'
DEST=Path(__file__).resolve().parent/'records'


def basis(active,width=2048,max_rank=8):
    aa=[]
    ranks=[]
    for a,b in active.values():
        r=len(a)
        require(a.shape==(r,width) and r<=max_rank and
                ((not r and b is None) or (r and b.shape==(width,r))),'Invalid input basis')
        ranks.append(r)
        aa.append(F.pad(a,(0,0,0,max_rank-r)))
    return torch.stack(aa),ranks


def direct(x,mask,n,a):
    """One layer, one physical call. A is indexed by future stage, Q/V, rank, feature."""
    require(x.shape[:2]==mask.shape and n>0 and len(a)>0,'Incorrect panel')
    length=mask.sum(1)
    w=(mask.double()/length[:,None].double()/(4*n)).sqrt().reshape(-1,1)
    projected=(x.double().flatten(0,1)@a.flatten(0,2).T)*w
    z=projected.T.reshape(*a.shape[:-1],-1)
    return z@z.mT


def compare(a,c,ranks,exact):
    out=transfer.spectrum(a,c,ranks)
    if exact is None:
        return out
    approx=(a.double().reshape(len(c),-1,c.size(-1))@c.double()).reshape_as(a)@a.mT.double()
    require(exact.shape==approx.shape,'Gram layout changed')
    real=np.concatenate([np.linalg.eigvalsh(k[:r,:r].cpu().numpy())
                         for k,r in zip(exact,ranks,strict=True) if r])
    # Weyl's bound controls every active eigenvalue separately.
    err=torch.linalg.matrix_norm(exact-(approx+approx.mT)*.5,ord=2).max()
    return dict(out,direct_minimum=float(real.min()),direct_median=float(np.median(real)),
                direct_maximum=float(real.max()),direct_nonpositive=int(sum(real<=0)),
                max_spectral_error=float(err))


def saved(folder,sig,k):
    g=1600*(k-1)+400
    dest=train.root()/'snapshots'/ARM
    snap=snapshots.restore(dest,g,sig)
    native=snap['native']
    keys=[f'core.{i}.{kind}_proj' for i in range(24) for kind in ('q','v')]
    require(native['stage']==k and list(native['active'])==keys,'Incorrect projection layout')
    a,ranks=basis(native['active'])
    c=snap['custom']['history']['c']
    src=json.loads((dest/f'state-{g}.json').read_text())
    require(src['source']==digest(train.records(folder/'events.jsonl',0,g)),'Unexpected snapshot')
    return a,ranks,c,dict(stage=k,previous=k-1,step=g,snapshot=src['sha'],history=src['shared'])


@torch.no_grad()
def remeasure(folder,sig,bases):
    from experiments.inflora_scaling import engine
    with load_backend(train.TAG) as backend:
        require(sig==digest(train.configuration('inflora','loop',train.SCHEDULE,engine.identity(train.TAG))),
                'Source drift')
        e=engine.Learner(train.TAG,backend,mixed=False)
        data=engine.train_data(train.TAG,backend)
        keys=torch.stack(bases).view(len(bases),24,2,8,2048).double().cuda()
        total=keys.new_zeros(len(keys),24,2,8,8)
        history=None
        for i in range(len(keys)):
            e.bank.restore(train.load_stage(folder,i+1,sig))

            class Project(optimizer._Collector):
                def reset(self,mask):
                    self.mask=mask
                    super().reset(mask)

                def collect(self,j,x):
                    super().collect(j,x)
                    if j%2:
                        with torch.autocast(x.device.type,enabled=False):
                            gram=direct(x,self.mask,self.n,keys[i:,j//2])
                            total[i:,j//2].add_(gram)

            with patch.object(optimizer,'_Collector',Project):
                c,n=optimizer.calibrate(e,data[i],2048,keys.device)
            history=c if i==0 else history.lerp_(c,1/(i+1))
            yield total[i].view(48,8,8).cpu()/(i+1),history.cpu(),n


def run(through=10,verify=False,out=None):
    require(2<=through<=10,'Invalid final stage')
    folder=train.root()/ARM
    cfg=json.loads((folder/'manifest.json').read_text())
    require(cfg['arm']==ARM and cfg['schedule']==train.SCHEDULE,'Incorrect stream')
    sig=digest(cfg)
    items=[saved(folder,sig,k) for k in range(2,through+1)]
    checks=remeasure(folder,sig,[item[0] for item in items]) if verify else None
    rows=[]
    for a,r,c,identity in items:
        gram=None
        if verify:
            gram,replay,n=next(checks)
            require(torch.equal(replay,c),'Remeasured FP32 history differs from the recorded history')
            identity.update(exit_positions=n,covariance_exact=True)
        row=dict(identity,**compare(a,c,r,gram))
        rows.append(row)
        print(json.dumps(row,allow_nan=False),flush=True)
    if checks is not None:
        checks.close()
    save(out or DEST/('spectra-direct.csv' if verify else 'spectra.csv'),rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--through',type=int,default=10)
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--out',type=Path)
    run(**vars(cli.parse_args()))

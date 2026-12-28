"""Independent checks of the local problem and layer deployment."""
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from looplora.inflora import Subspace
from looplora.depth_reuse import solve, ReuseLinear


def test_known_optimum():
    g=torch.tensor([[[0.]],[[1.]]])
    cov=torch.tensor([[[100.]],[[1.]]])
    mem=Subspace(torch.eye(1),'remove')
    for mode,ref in [('ours',1.),('tied',1/math.sqrt(101))]:
        p=solve(g,cov,mem,mode,relative_ridge=0.)
        assert p.gain==pytest.approx(ref,abs=1e-8)
        assert p.metrics['response']==pytest.approx(1.,abs=1e-8)
        assert -((p.step@p.directions)*g).sum()==pytest.approx(ref,abs=1e-6)


@pytest.mark.parametrize('mode',['tied','pooled','ours'])
def test_noncommuting_metrics_and_both_memory_encodings(mode):
    torch.manual_seed(18)
    vec=torch.linalg.qr(torch.randn(8,8,dtype=torch.float64)).Q
    c=torch.randn(4,8,8,dtype=torch.float64)
    c=c@c.mT
    g=torch.randn(4,6,8,dtype=torch.float64)
    mem=Subspace(vec[:,:5],'remove')
    p=solve(g,c,mem,mode)
    q=solve(g,c,Subspace(vec[:,5:],'retain'),mode)
    x=p.step@p.directions
    assert torch.allclose(x,q.step@q.directions,atol=3e-6)
    assert (x.double()@vec[:,5:]).abs().max()<1e-6
    assert torch.allclose(p.directions.square().sum(-1).mean(0),torch.ones(2,dtype=p.directions.dtype),atol=2e-6)
    if mode=='tied':
        assert torch.equal(x[0],x[1])
    true=(x.double()@c*x).sum()
    assert float(true)==pytest.approx(p.metrics['response'],abs=1e-6)
    assert float(true+p.metrics['ridge']*x.square().sum())==pytest.approx(1.,abs=1e-6)
    assert -(x*g).sum().item()==pytest.approx(p.gain,abs=1e-5)
    if mode=='ours':
        assert p.gain>=solve(g,c,mem,'tied').gain
        u=mem.vectors
        z=(g@u)@torch.linalg.inv(torch.linalg.cholesky(u.T@c@u+torch.eye(5,dtype=c.dtype)*p.metrics['ridge']).mT)
        direct=torch.linalg.svdvals(torch.cat(list(z),1))[:2].norm().item()
        assert p.gain==pytest.approx(direct,abs=1e-7)


def test_degenerate():
    x=torch.eye(3).repeat(4,1,1)
    for memo,g in [(None,x),(Subspace(torch.eye(3),'retain'),x),
                   (Subspace(torch.eye(3),'remove'),x*0)]:
        p=solve(g,x,memo,'ours')
        assert p.gain==0 and p.directions.shape==(4,0,3) and p.step.shape==(3,0)
    with pytest.raises(ValueError):
        solve(x,x,Subspace(torch.eye(3),'remove'),'unsupported')


def test_layer_commits_and_restores_four_depths():
    torch.manual_seed(16)
    base=nn.Linear(7,5)
    x=torch.randn(3,7)
    layer=ReuseLinear(base, lambda: pos)
    a=torch.randn(4,2,7)
    b=torch.randn(5,2)
    shared=torch.randn(3,7)
    out=torch.randn(5,3)
    layer.start_task(shared)
    layer.output_factor.data.copy_(out)
    layer.finish_task()
    layer.start_task(a)
    for pos in (1,2,3,4):
        assert torch.allclose(layer(x),F.linear(x,base.weight+out@shared,base.bias),atol=1e-5)
    layer.output_factor.data.copy_(b)
    sum(layer(x).sum() for _ in range(2)).backward()
    assert layer.output_factor.grad is not None
    layer.finish_task()
    clone=ReuseLinear(base, lambda: pos)
    clone.restore(layer.export())
    for pos in (4,1,3,2):
        ref=F.linear(x,base.weight+out@shared+b@a[pos-1],base.bias)
        assert torch.allclose(layer(x),ref,atol=1e-5)
        assert torch.equal(layer(x),clone(x))
    with pytest.raises(ValueError):
        clone.start_task(a[:3])

def test_numerical_projection_null():
    torch.manual_seed(71)
    u=torch.linalg.qr(torch.randn(8,2,dtype=torch.float64)).Q
    g=torch.randn(4,5,2,dtype=torch.float64)@u.T
    assert solve(g,torch.eye(8).repeat(4,1,1),Subspace(u,'retain'),'ours').gain==0

def test_tied_threshold_cannot_exceed_depth():
    g=torch.tensor([[[7e-7,1.]]]).expand(4,-1,-1)
    cov=torch.eye(2).expand(4,-1,-1)
    mem=Subspace(torch.eye(2)[:,:1],'remove')
    assert solve(g,cov,mem,'ours').gain>=solve(g,cov,mem,'tied').gain

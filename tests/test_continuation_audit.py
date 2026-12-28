from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch.nn import functional as F


def test_analytic_hook_checks_each_row_and_call_in_a_recurrent_nonlinearity():
    from experiments.loop_continuation.routing import PerLoop
    from experiments.loop_continuation.audit import inject
    torch.manual_seed(107)
    n,t,d=3,4,6
    rt=SimpleNamespace(step=1)
    layer=PerLoop(rt,None,"q")
    w=torch.randn(d,d,dtype=torch.float64)/d
    x=torch.randn(n,t,d,dtype=w.dtype)
    states=[{"q":{"updates":[(torch.randn(2,d,dtype=w.dtype),torch.randn(d,2,dtype=w.dtype))
                              for _ in range(s)]}} for s in (1,2,3)]
    layer.select(w,w)
    def run(y,block):
        for rt.step in range(1,5):
            y=torch.tanh(block(y).cumsum(1))
        return y[[0,1,2],[1,2,3],0]
    with inject([layer],states,n,"cpu",dtype=w.dtype) as coef:
        observed=run(x,layer)
        slope=torch.autograd.grad(observed.sum(),coef)[0]
    assert len(layer._forward_hooks)==0
    assert torch.equal(observed.detach(),run(x,layer))
    eps=1.e-6
    for z,state in enumerate(states):
        for call in range(1,5):
            v=sum(b@a for a,b in state["q"]["updates"])
            def shifted(h):
                return run(x,lambda u:F.linear(u,w+h*v if rt.step==call else w))
            fd=(shifted(eps)-shifted(-eps))/(2*eps)
            torch.testing.assert_close(fd,slope[call-1,:,z],atol=1e-7,rtol=1e-6)


def test_audit_joins_by_question_and_fails_on_swapped_calls_or_changed_anchors():
    from experiments.loop_continuation.audit import compare
    rng=np.random.default_rng(11)
    a=rng.normal(size=(4,4,14))
    a[:,:,13]=0
    d=dict(q=np.array([2,5,6,8]),pos=np.array([0,1,2,2]),raw=a,denom=np.arange(1,5))
    got=a[:,[2,0]][:,:,[2,9,12]]
    args=(d,3,[6,2],[2,0],[3,1])
    report=compare(*args,got)
    assert report["questions"]==2 and report["entries"]==24 and report["max_abs"]==0
    with pytest.raises(ValueError):
        compare(*args,got[::-1])
    with pytest.raises(ValueError):
        compare(d,3,[6,2],[1,0],[3,1],got)
    with pytest.raises(ValueError):
        compare(d,3,[8,2],[2,0],[3,1],got)

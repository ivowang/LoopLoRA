import numpy as np
import pytest
import torch


def test_precision_injection_accounts_for_shared_calls_without_changing_forward():
    from experiments.loop_continuation.precision import inject
    layer=torch.nn.Linear(2,2,bias=False)
    w=torch.tensor([[.3,.08],[.15,.9]])
    d=torch.tensor([[-.001,.002],[.0005,.003]])
    layer.weight.data.copy_(w)
    inputs=torch.tensor([[[.1,.9]],[[2.,-3.]],[[1.,1.]]])
    def run():
        h=inputs
        for _ in range(4):
            h=layer(h)
        return h
    before=run()
    with inject([layer],[d],3) as scale:
        out=run()
        assert torch.equal(out,before)
        g=torch.autograd.grad(out.sum(),scale)[0]
    np.testing.assert_allclose(g.detach().numpy(),(inputs@(sum(
        w.matrix_power(i)@d@w.matrix_power(3-i) for i in range(4))).T).sum((1,2)).numpy(),atol=1e-8)
    assert not layer._forward_hooks


def test_precision_uses_exact_target_index_and_earlier_competitor():
    from experiments.loop_continuation.precision import ids
    labels=torch.tensor([[-100,-100,7,12,-100],[-100,9,11,10,-100]])
    rows,source,y,c=ids(labels,[(1,12,15),(0,9,18)])
    assert rows.tolist()==[0,1] and source.tolist()==[2,0]
    assert y.tolist()==[12,9] and c.tolist()==[15,18]
    with pytest.raises(ValueError):
        ids(labels,[(1,7,15),(0,9,18)])
    with pytest.raises(ValueError):
        ids(labels,[(2,12,15),(0,9,18)])


def test_precision_requires_all_selected_positions_and_zero_controls():
    from experiments.loop_continuation.numerics import check_values
    d={"q":np.array([2,3]),"pos":np.array([4,7])}
    q={**d,"delta":np.zeros((3,2)),"slope":np.ones((3,2)),
       "pre":np.ones((3,2)),"control":np.ones((3,2))}
    check_values(q,d)
    for broken in (dict(q,pos=np.array([3,4])),dict(q,control=np.zeros((3,2))),
                   dict(q,slope=np.ones((1,2))),dict(q,pre=np.full((3,2),np.nan))):
        with pytest.raises(ValueError):
            check_values(broken,d)

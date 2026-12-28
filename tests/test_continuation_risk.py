"""Algebra before a large model or a CUDA kernel can obscure indexing errors."""
import numpy as np
import torch
from torch import nn


def test_weighted_tail_and_pair_counterexample():
    from experiments.loop_continuation.risk import tail, risks
    assert np.isclose(tail([3,1,2], [.05,.90,.05], .2), 1.75)
    x = np.array([.25, .25, -.25, -.25])
    flip = risks(x, -x)
    independent = risks(x, [.25,-.25,.25,-.25])
    assert flip["tail"] == independent["tail"] == .25
    np.testing.assert_allclose([flip["upper"], independent["upper"]], [.7905694,1.0893471], atol=1e-6)
    assert np.isclose(flip["marginal"], independent["marginal"])
    rng = np.random.default_rng(10)
    for n in (1,2,4,99):
        xy = rng.standard_normal((2,n))
        w = rng.exponential(size=n)
        stats = risks(*xy, weights=w)
        assert stats["tail"] <= stats["upper"]+1e-12 <= stats["marginal"]+1e-11


def test_centered_hash_and_merge_on_directional_probes():
    from experiments.loop_continuation.risk import hash_rows, centered, merge
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2,5,4))
    y = rng.standard_normal((2,3,4))
    rows = hash_rows(1, np.arange(5), 32)
    assert (rows[:,0]==1).all()
    assert (np.abs(rows[:,1:]).sum(axis=1)==1).all()
    a = centered(rows, x)
    b = centered(hash_rows(2, np.arange(3),32), y)
    r = merge(a,b,2,2)
    np.testing.assert_allclose(a[:,0],x.mean(axis=1))
    np.testing.assert_allclose(r[:,0],(x.mean(axis=1)+y.mean(axis=1))/2)
    np.testing.assert_allclose(a[:,1:],rows[:,1:]@(x-x.mean(axis=1,keepdims=True))/np.sqrt(5))
    same = np.ones_like(x)
    c = centered(rows, same)
    combined = merge(c,c*3,2,2)
    np.testing.assert_allclose((combined[:,1:]**2).sum(1),1)
    np.testing.assert_allclose(combined[:,0],2)


def test_actual_direction_derivatives_and_streaming_rows():
    from experiments.loop_continuation.sketch import Directions, Streaming, evaluate
    from experiments.loop_continuation.risk import hash_rows, centered
    torch.manual_seed(101)
    rand = lambda *shape: torch.randn(*shape,dtype=torch.double)
    n,b,d,width = 3, 4, 12, 5
    keys = [str(i) for i in range(n)]
    states = [{name:{"updates":[(rand(2,d),rand(d,2)) for _ in range(m)]} for name in keys}
              for m in (1,2,1)]
    directions = Directions(keys, states, d, "cpu", torch.float64)
    matrix = torch.stack([torch.stack([sum(v @ u for u,v in s[name]["updates"]) for name in keys])
                          for s in states])
    x = rand(4,n,b,width,d)
    dy = rand(4,n,b,width,d)
    grad = torch.einsum("lnbto,lnbti->lbnoi",dy,x)
    expected = torch.einsum("lbnoi,knoi->lbk",grad,matrix)
    stream = Streaming(1, n, d, "cpu", buckets=5, rank=12, widths=(12,12), dtype=torch.float64)
    denom = torch.tensor([1.,2.,3.,1.],dtype=torch.double)
    ab = np.arange(4)
    chunks = []
    for r in (slice(0,2), slice(2,4)):
        raw = stream.add(ab[r],denom[r],directions,
                         lambda call,start,stop: (x[call,start:stop,r],dy[call,start:stop,r]))
        chunks.append(raw)
    actual = torch.cat(chunks,1)
    torch.testing.assert_close(actual,expected)
    a = -(expected-expected[:,:,:1])/denom[None,:,None]
    pair = torch.stack([(a.sum(0)+a[-1])/2, (a.sum(0)-a[-1])/2]).numpy()
    goal = centered(hash_rows(1,ab,5),pair)
    single, combined = stream.finalize(None, directions, 0, 1)
    for state in (single,combined):
        np.testing.assert_allclose(evaluate(state,directions),goal,atol=1e-7)
    # Even a tightly truncated row must preserve its value at the latest committed model.
    stream2 = Streaming(2,n,d,"cpu",buckets=5,rank=2,widths=(4,8),dtype=torch.float64)
    stream2.add(ab,denom,directions,lambda c,p,q: (x[c,p:q],dy[c,p:q]))
    one,two = stream2.finalize(combined,directions,1,2)
    assert np.abs(evaluate(one,directions)[:,:,1]).max() < 1e-8
    from experiments.loop_continuation.risk import merge
    ideal = merge(goal, np.zeros_like(goal), 2, 2)
    np.testing.assert_allclose(evaluate(two,directions)[:,:,1],ideal[:,:,1],atol=1e-7)


def test_call_capture_matches_tied_bptt_and_single_last():
    from experiments.loop_continuation.gradients import capture
    from experiments.loop_continuation.routing import PerLoop
    from types import SimpleNamespace
    torch.manual_seed(0)
    w = torch.randn(5,5,dtype=torch.double,requires_grad=True)
    z = torch.randn(3,4,5,dtype=torch.double,requires_grad=True)
    rt = SimpleNamespace(step=1)
    block = PerLoop(rt,None,"q")
    block.select(w.detach(), w.detach())
    with capture([block]) as ctx:
        h = z
        for rt.step in range(1,5):
            h = block(h).tanh()
        ctx.backward(h[:,-1].sum(), z)
        G = []
        for k in range(4):
            x, dy = ctx.fetch(k,0,1)
            G.append(torch.einsum("nbto,nbti->oi",dy,x))
    h=z
    for i in range(4):
        h=nn.functional.linear(h,w).tanh()
    torch.testing.assert_close(sum(G),torch.autograd.grad(h[:,-1].sum(),w)[0])
    h=z.detach()
    for i in range(4):
        h=nn.functional.linear(h,w if i==3 else w.detach()).tanh()
    torch.testing.assert_close(G[3],torch.autograd.grad(h[:,-1].sum(),w)[0])
    assert block.tap is None


def test_select_masks_and_one_vjp():
    from types import SimpleNamespace
    from experiments.loop_continuation.calibrate import choose, scored
    logits3 = torch.tensor([[1.,3,2],[4,3,1],[1,3,2],[4,2,1],[1,3,2]])
    logits4 = torch.tensor([[2.,3,1],[2,3,1],[1,3,2],[4,2,1],[3,2,1]],requires_grad=True)
    # Three batches by row with 2/1/2 targets. Only row 0, its second token, is eligible.
    labels = torch.tensor([[-100,1,1],[-100,1,-100],[-100,1,1]])
    pick = choose(logits3, logits4, labels, ["x","y","z"])
    assert pick.which.tolist() == [0]
    assert pick.position.tolist() == [1]
    assert pick.targets.tolist() == [1] and pick.rivals.tolist() == [0]
    margin = scored(logits4,pick)
    assert margin.tolist() == [1]
    grads = torch.autograd.grad(margin.sum(),logits4)[0]
    assert grads[1].tolist() == [-1.,1.,0.] and grads.sum().item() == 0
    pick = choose(logits4,logits4,labels,["x","y","z"])
    assert not len(pick.which)


def test_summary_anchors():
    from experiments.loop_continuation.calibrate import packet
    from experiments.loop_continuation.risk import hash_rows,centered
    # Raw dot scores indexed by call, selected question, candidate mapping.
    a = np.arange(4*3*5).reshape(4,3,5)
    response, rows = packet(2, np.array([2,7,20]), np.array([1.,2.,3.]), a)
    assert response.shape == (2,3,5)
    assert np.all(response[:,:,1]==0)
    np.testing.assert_allclose(response[0,:,4],[-12,-6,-4])
    np.testing.assert_allclose(response[1,:,0],[1,.5,1./3])
    t, b = (response[0]+response[1])/2, (response[0]-response[1])/2
    np.testing.assert_allclose(rows,centered(hash_rows(2, [2,7,20],32), np.stack([t,b])))


def test_finite_causal_prefix():
    import pytest
    from experiments.loop_continuation.calibrate import selected_pairs
    x = torch.randn(3,4,5,6)
    g = torch.zeros_like(x)
    ids = torch.tensor([1,2])
    cutoff = torch.tensor([1,2])
    g[:,1,:2,:]=1
    g[:,2,:3,:]=2
    u,v = selected_pairs(x,g,ids,cutoff)
    assert u.shape == v.shape == (3,2,5,6)
    assert torch.equal(u[:,1],x[:,2])
    g[:,2,3,:]=1
    with pytest.raises(ValueError):
        selected_pairs(x,g,ids,cutoff)


def test_denom_closed_form_contract():
    import pytest
    from experiments.loop_continuation.sketch import Streaming
    for denom in (torch.ones(1), torch.ones(2,1), torch.tensor([1.,float('inf')])):
        stream = Streaming(1,1,2,"cpu",buckets=2,rank=1,widths=(1,2))
        with pytest.raises(ValueError):
            stream.add([0,1],denom,None,None)


def test_zero_reference_for_true_random_displacement():
    from experiments.loop_continuation.calibrate import audit_directions
    from experiments.loop_continuation.sketch import Directions
    refs = audit_directions(["q"],8)
    assert len(refs) == 2 and not refs[-1]["q"]["updates"]
    bank = Directions(["q"],refs,8,"cpu")
    x = torch.ones(1,2,3,8)
    slopes = bank.response(x,x,slice(0,1))
    assert slopes[:,1].count_nonzero() == 0 and slopes[:,0].count_nonzero() == 2


def test_bf16_folded_sensitivity_keeps_physical_order():
    from experiments.loop_continuation.calibrate import folded_slope
    torch.manual_seed(71)
    x = torch.randn(2,3,4,7).bfloat16()
    dy = torch.randn_like(x)
    a = torch.randn(2,7,7).bfloat16()
    b = (a.float()+torch.randn_like(a.float())*.001).bfloat16()
    actual = folded_slope(x,dy,list(a),list(b))
    expected = torch.einsum("pnto,poi,pnti->n",dy.double(),b.double()-a.double(),x.double())
    torch.testing.assert_close(actual.double(),expected,rtol=3e-5,atol=3e-6)


def test_weights_match_even_for_future_anchors():
    from experiments.loop_continuation.calibrate import check_projections
    import pytest
    expected = {str(j):str(j*42) for j in range(1,11)}
    current = {j:str(j*42) for j in range(1,13)}
    check_projections(expected,current)
    current[10] = "changed"
    with pytest.raises(ValueError):
        check_projections(expected,current)

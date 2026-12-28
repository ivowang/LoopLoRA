from types import SimpleNamespace

import pytest
import torch

from experiments.depth_reuse import ledger, projected as p, scores


def test_scale_is_maximal_including_both_constraints_and_zero_cases():
    s = torch.tensor([[4., 0., 0., 4.], [4., 4., 4., 4.]], dtype=torch.float64)
    e = s.new_tensor([[4., 0., 2., .1], [1., 1., .01, 0.]])
    x = s.new_tensor([[-4., 0., 0., 0.], [1., -1., .1, 0.]])
    rho = p.limits(s, e, x)
    assert torch.allclose(rho, s.new_tensor([[.5, 1., 0., 1.], [(5**.5-1)/2, 1., 1., 1.]]))
    binding = rho < 1
    y = rho[binding]+1e-8
    assert (e[binding]*y.square()+x[binding].clamp_min(0)*y > .25*s[binding]).all()


def example():
    rng = torch.Generator().manual_seed(72)
    def rand(*dims):
        return torch.randn(*dims, generator=rng)
    layers, history = {}, {}
    for j, amp in enumerate([1.e-4, 8.]):
        a = rand(4, 10, 16)
        a[:, :8] = a[:1, :8].clone()
        a[:, 8:] *= amp
        z = rand(4, 16, 7)
        layers[str(j)] = SimpleNamespace(input_factor=a, output_factor=torch.nn.Parameter(rand(16, 10)))
        history[str(j)] = z @ z.mT
    return layers, history


def test_projected_energies_and_shrinkage_against_dense_matrix():
    layers, h = example()
    params, gram = p.setup(layers, h)
    orig = [m.detach().clone() for m in params]
    s, e, x = p.energies(params, gram)
    for i, (key, layer) in enumerate(layers.items()):
        a, b = layer.input_factor.double(), layer.output_factor.double()
        f, g = b[:, :8] @ a[:, :8], b[:, 8:] @ a[:, 8:]
        for u, v, value in [(f, f, s[i]), (g, g, e[i]), (2*f, g, x[i])]:
            assert torch.allclose((u @ h[key].double()*v).sum((-2,-1)), value)
    rho = p.limits(s,e,x).amin(1)
    stats = p.bound(params,gram)
    assert stats['scaled']==1 and stats['rho_min']==pytest.approx(float(rho.min()))
    assert stats['rho_mean']==pytest.approx(float(rho.mean()))
    assert stats['excess'] <= 1.e-5
    for i, v in enumerate(params):
        assert torch.equal(v[:, :8],orig[i][:, :8])
        assert torch.equal(v[:, 8:], orig[i][:, 8:]*rho[i].float())
    assert torch.equal(params[0],orig[0])
    s1,e1,x1 = p.energies(params,gram)
    assert torch.equal(s,s1)
    assert (e1+x1.clamp_min(0) <= (.25+1.e-5)*s).all()
    with pytest.raises(ValueError):
        p.setup(layers, {'unrelated':next(iter(h.values()))})
    with pytest.raises(ValueError):
        p.bound(params,gram*float('nan'))


def test_hook_runs_exactly_after_adam_and_preserves_moments():
    layers,h = example()
    params,gram = p.setup(layers,h)
    alt = [torch.nn.Parameter(m.detach().clone()) for m in params]
    optimizer = torch.optim.AdamW(params, lr=.01)
    other = torch.optim.AdamW(alt, lr=.01)
    def update(opt):
        for group in opt.param_groups:
            for m in group['params']:
                m.grad = torch.ones_like(m)
        opt.step()
        return {'motion': float(opt.param_groups[0]['params'][-1].detach().norm())}
    before = update(other)
    event = p.guarded_step(optimizer, params, gram, lambda: update(optimizer))
    assert event['scaled']==1 and event['motion'] < before['motion']
    assert event['motion']==float(params[-1].detach().norm())
    for m,n in zip(params,alt):
        assert torch.equal(m[:,:8],n[:,:8])
        for key, value in optimizer.state[m].items():
            assert torch.equal(value,other.state[n][key])
    with pytest.raises(RuntimeError):
        p.guarded_step(optimizer,params,gram,lambda: {})
    assert not optimizer._optimizer_step_post_hooks


def test_projected_arm_kept_separate_and_events_required():
    assert 'projected' in scores.allowed('crg')
    assert 'projected' not in scores.MAIN + scores.SUPPLEMENT + scores.allowed('trace')
    with pytest.raises(ValueError):
        ledger.configuration('ouro-trace',True,'projected')
    cfg = ledger.configuration('ouro-crg',False,'projected')
    assert cfg['update']=='per_projection_per_depth' and cfg['extra_rank']==2
    assert 'experiments/depth_reuse/projected.py' in cfg['sources']
    basic = dict(stage=2,g=1601,micro=1)
    item = dict(basic,ce=2.,motion=1.,norm=.1)
    valid = dict(item,scaled=2,rho_min=.3,rho_mean=.98,excess=1.e-7)
    ledger.event(valid,basic,None,projected=True)
    for broken in (item,dict(valid,scaled=49),dict(valid,excess=1.e-3),dict(valid,excess=False),
                   dict(valid,scaled=48,rho_min=0.,rho_mean=47/48),
                   dict(valid,rho_min=1.),dict(valid,rho_mean=float('nan'))):
        with pytest.raises(ValueError):
            ledger.event(broken,basic,None,projected=True)
    with pytest.raises(ValueError):
        ledger.event(valid,basic,None)
    ledger.event(dict(item,stage=1),dict(basic,stage=1),None,projected=True)


@pytest.mark.parametrize('restore',[False,True])
def test_driver_boundary_or_resume_produces_same_projection(restore,monkeypatch):
    layers,h = example()
    layers={str(i):SimpleNamespace(input_factor=layers[str(i%2)].input_factor,
              output_factor=torch.nn.Parameter(layers[str(i%2)].output_factor.detach().clone()))
            for i in range(48)}
    history={str(i):h[str(i%2)] for i in range(48)}
    params = [m.output_factor for m in layers.values()]
    learner = SimpleNamespace(layers=layers,params=params,stage=1,opt=torch.optim.AdamW(params,lr=.001))
    def mock_step(e, rows, trainer):
        if e.stage>1:
            for t in e.params:
                t.grad = torch.ones_like(t)
            e.opt.step()
        return {'ce':3.}
    def mock_begin(e,rows,arm,h):
        assert arm=='ours' and h is history
        return 1
    monkeypatch.setattr(p.train,'begin',mock_begin)
    monkeypatch.setattr(p.train,'native_step',mock_step)
    monkeypatch.setattr(p.train,'read_moments',lambda: history)
    with p.driver():
        assert p.train.native_step(learner,[],None)=={'ce':3.}
        if restore:
            assert p.train.read_moments() is history
        else:
            assert p.train.begin(learner,[],'projected',history)==1
        learner.stage = 2
        for _ in range(2):
            result = p.train.native_step(learner,[],None)
            assert result['ce']==3 and result['excess']<1.e-5
            ledger.event(dict(result,g=1601,stage=2,norm=1.,motion=1.),
                         dict(g=1601,stage=2),None,projected=True)
    assert p.train.native_step is mock_step and 'projected' not in p.train.REUSE


def test_projection_report_groups_only_active_stages():
    from experiments.depth_reuse import report as r
    row = dict(scaled=24,rho_min=.6,rho_mean=.95,excess=1.e-8)
    events=[dict(stage=1)]+[dict(stage=k,**row) for k in range(2,11) for _ in range(2)]
    result=r.constrained_rows({'tape':{'events':events}})
    assert [v['stage'] for v in result]==list(range(2,11))
    assert result[0]['share']==.5 and result[0]['rho_mean']==.95
    assert result[0]['rho_min']==.6 and result[0]['calls']==96

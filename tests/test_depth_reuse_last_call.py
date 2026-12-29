"""CPU checks for restricting protected-space reuse to Ouro's fourth call."""
from types import SimpleNamespace

import pytest
import torch

from experiments.depth_reuse import guard, last_call, packed, response, train
from looplora.depth_reuse import ReuseLinear, solve
from looplora.inflora import Subspace


def problem():
    rng = torch.Generator().manual_seed(787)
    q = torch.linalg.qr(torch.randn(24, 24, dtype=torch.float64, generator=rng)).Q
    g = torch.randn(4, 7, 24, generator=rng)
    x = torch.randn(4, 24, 28, generator=rng)
    x[0] *= 8  # A fourth-call-only ridge would be much smaller.
    return q, g, x @ x.mT


@pytest.mark.parametrize('mode,n', [('remove', 5), ('retain', 13)])
def test_fourth_block_optimum_with_all_call_ridge_and_normalization(mode, n):
    q, g, cov = problem()
    original = g.clone()
    u = q[:, :n]
    memory = Subspace(u if mode == 'remove' else q[:, n:], mode)
    p = last_call.propose(g, cov, memory, 'last-call')
    assert torch.equal(g, original)
    assert p.directions.shape == (4, 2, 24) and p.directions.dtype == g.dtype
    assert torch.count_nonzero(p.directions[:-1]) == 0
    rows = p.directions[-1].double()
    torch.testing.assert_close(rows.norm(dim=1), rows.new_full((2,), 2.))
    torch.testing.assert_close(rows @ u @ u.T, rows)

    # Independently whiten only the fourth block, keeping the four-call damping.
    h = g[-1].double() @ u
    s = u.T @ cov.double() @ u
    ridge = .01 * s.diagonal(dim1=1, dim2=2).mean()
    chol = torch.linalg.cholesky(s[-1] + ridge * torch.eye(n, dtype=s.dtype))
    whitened = torch.linalg.solve_triangular(chol, h.T, upper=False).T
    optimum = torch.linalg.svdvals(whitened)[:2].norm()
    assert p.gain == pytest.approx(float(optimum), rel=1.e-10)
    update = p.step.double() @ rows
    assert float(-(update * g[-1]).sum()) == pytest.approx(p.gain)
    response_cost = (update @ cov[-1].double() * update).sum()
    assert float(response_cost + ridge * update.square().sum()) == pytest.approx(1.)

    stats = p.metrics
    assert stats['effective_rank'] == 2 and stats['protected_dim'] == n
    assert stats['ridge'] == pytest.approx(float(ridge))
    assert stats['response'] == pytest.approx(float(response_cost))
    assert stats['coherence'] == pytest.approx(.25)
    assert stats['blocked_fraction'] == pytest.approx(float(h.square().sum() / g[-1].double().square().sum()))
    assert stats['final_gradient_fraction'] == pytest.approx(float(g[-1].double().square().sum() / g.double().square().sum()))
    masked = g.clone()
    masked[:-1].zero_()
    assert stats == dict(solve(masked, cov, memory, 'ours').metrics,
                         final_gradient_fraction=stats['final_gradient_fraction'])


def test_zero_signal_and_invalid_inputs():
    q, g, cov = problem()
    memory = Subspace(q[:, :6], 'remove')
    g[-1].zero_()
    for signal in (g, torch.zeros_like(g)):
        p = last_call.propose(signal, cov, memory, 'last-call')
        assert p.directions.shape == (4, 0, 24) and p.step.shape == (7, 0)
        assert p.gain == p.metrics['blocked_fraction'] == p.metrics['final_gradient_fraction'] == 0.
    with pytest.raises(ValueError):
        last_call.propose(g, cov, memory, 'ours')
    with pytest.raises(ValueError):
        last_call.propose(g[:3], cov[:3], memory, 'last-call')
    g[0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        last_call.propose(g, cov, memory, 'last-call')


def test_native_begin_keeps_full_shared_gradients_on_every_call(monkeypatch):
    engine = pytest.importorskip('experiments.inflora_scaling.engine')
    q, g, cov = problem()
    rows = list(range(128))
    shared = q[:, 13:21].T.float()
    layer = ReuseLinear(torch.nn.Linear(24, 7), lambda: depth)
    events = []

    def initialize(batch):
        assert batch is rows
        events.append('begin')
        learner.stage += 1
        layer.start_task(shared)
        return dict(projections={'q': engine.rank_stats(layer)}, parameters=56)

    def gradients(e, batch):
        assert batch is rows and e is learner and layer.input_factor is None
        events.append('calibration')
        return {'q': g}

    learner = SimpleNamespace(stage=0, layers={'q': layer}, begin=initialize,
                              _optimizer=lambda: layer.output_factor.numel())
    # The unchanged native opener explicitly requests GPU 0 for these two operations.
    fork_rng = torch.random.fork_rng
    monkeypatch.setattr(torch.random, 'fork_rng', lambda devices: fork_rng(devices=[]))
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda x: x)
    monkeypatch.setattr(train.calibration, 'gradients', gradients)
    with last_call.driver():
        first = train.begin(learner, rows, 'last-call', None)
        assert events == ['begin'] and torch.equal(layer.input_factor, shared)
        assert 'branch' not in first and layer.active_rank == 8
        layer.finish_task()
        layer.subspace = Subspace(q[:, 13:], 'retain')
        second = train.begin(learner, rows, 'last-call', {'q': cov})
    assert events == ['begin', 'calibration', 'begin']
    assert second['gradient_rows'] == 128 and second['parameters'] == 70
    assert second['branch']['q']['predicted_gain'] > 0
    assert torch.equal(layer.input_factor[:, :8], shared.expand(4, -1, -1))
    assert torch.count_nonzero(layer.output_factor) == 0
    for depth in range(1, 5):
        # The identity input makes the output gradient w.r.t. B exactly G A^T.
        grad, = torch.autograd.grad(layer(torch.eye(24)), layer.output_factor, g[depth-1].T)
        torch.testing.assert_close(grad[:, :8], g[depth-1] @ shared.T)
        assert bool(torch.count_nonzero(grad[:, 8:])) == (depth == 4)


@pytest.mark.parametrize('tag,is_packed', [('ouro-crg', False), ('ouro-trace', True)])
def test_run_scopes_control_and_manifest_to_one_stream(tag, is_packed, tmp_path, monkeypatch):
    root = tmp_path/('packed' if is_packed else 'native')
    monkeypatch.setenv('DEPTH_REUSE_ROOT', str(root))
    plan = SimpleNamespace(key='demo', batches=[1, 2])
    expected = train.manifest(tag, 256000, 'ours', plan, {})
    expected.update(arm='last-call', extra_calls=[4])
    expected['sources']['experiments/depth_reuse/last_call.py'] = train.sha(last_call.__file__)
    if is_packed:
        ouro = pytest.importorskip('experiments.peft_replication.ouro')
        expected.update(compute='packed', packed_source=train.sha(ouro.__file__))
        expected['sources']['experiments/depth_reuse/packed.py'] = train.sha(packed.__file__)

    before = train.manifest, train.REUSE, train.begin, train.solve, train.native_step
    receipts = []
    monkeypatch.setattr(guard, 'protect', receipts.append)

    def inspect_run(course, arm, budget, pause, inspect):
        assert (course, arm, budget, pause, inspect) == (tag, 'last-call', 256000, 11, True)
        assert arm in train.REUSE and train.solve is last_call.propose and train.begin is before[2]
        assert train.native_step is (packed.packed_step if is_packed else before[-1])
        receipts.append(train.manifest(course, budget, arm, plan, {}))
        with pytest.raises(ValueError):
            train.manifest(course, budget, 'ours', plan, {})

    monkeypatch.setattr(train, 'run', inspect_run)
    last_call.run(tag, 'last-call', pause=11, inspect=True)
    assert receipts == [root/tag/'256000'/'last-call', expected]
    assert before == (train.manifest, train.REUSE, train.begin, train.solve, train.native_step)
    monkeypatch.setattr(response, 'run', lambda *args, **kw: (args, kw))
    assert last_call.run(tag, 'last-call', observe=True) == ((tag, 'last-call', 256000), {'follow': True})
    assert len(receipts) == 2
    with pytest.raises(ValueError):
        last_call.run(tag, 'ours')
    with pytest.raises(ValueError):
        last_call.run(tag, 'last-call', budget=128000)
    with pytest.raises(ValueError):
        last_call.run(tag, 'last-call', inspect=True, observe=True)
    with pytest.raises(ValueError):
        last_call.run(tag, 'last-call', pause=1, observe=True)
    wrong_tag = 'ouro-crg' if is_packed else 'ouro-trace'
    for observe in (False, True):
        with pytest.raises(ValueError):
            last_call.run(wrong_tag, 'last-call', observe=observe)

"""CPU checks of the residual direction space and supplemental driver."""
from types import SimpleNamespace

import pytest
import torch

from experiments.depth_reuse import guard, orthogonal, packed, response, train
from looplora.depth_reuse import ReuseLinear
from looplora.inflora import Subspace


def problem():
    rng = torch.Generator().manual_seed(782)
    q = torch.linalg.qr(torch.randn(24, 24, generator=rng, dtype=torch.float64)).Q
    g = torch.randn(4, 7, 24, generator=rng)
    x = torch.randn(4, 24, 28, generator=rng)
    return q, g, x @ x.mT


@pytest.mark.parametrize('mode,protected', [('remove', 5), ('retain', 13)])
def test_true_residual_optimum_and_stored_direction_errors(mode, protected):
    q, g, cov = problem()
    # Use rounded factors and reconstruct both subspaces independently by SVD.
    stored = (q[:, :protected] if mode == 'remove' else q[:, protected:]).float()
    shared = q[:, protected:protected+8].T.float()
    proposal = orthogonal.propose(g, cov, Subspace(stored, mode), shared)
    basis = torch.linalg.svd(stored.double()).U
    u = basis[:, :protected] if mode == 'remove' else basis[:, -protected:]
    joint = torch.cat([u, shared.T.double()], dim=1)
    v = torch.linalg.svd(joint).U[:, protected+8:]
    rows = proposal.directions.double()
    assert proposal.directions.dtype == torch.float32 and rows.shape == (4, 2, 24)
    stats = proposal.metrics
    assert stats['protected_dim'] == protected and stats['residual_dim'] == v.size(1)
    for space, key in [(u, 'history_error'), (shared.T.double(), 'shared_error')]:
        err = float((rows @ space).norm(dim=-1).max())
        assert err < 2.e-6 and stats[key] == pytest.approx(err, abs=1.e-12)

    energy = g.double().square().sum()
    h, s = g.double() @ v, v.T @ cov.double() @ v
    ridge = .01 * s.diagonal(dim1=-2, dim2=-1).mean()
    assert stats['effective_rank'] == 2
    assert stats['blocked_fraction'] == pytest.approx(float((g.double() @ u).square().sum()/energy))
    assert stats['residual_fraction'] == pytest.approx(float(h.square().sum()/energy))
    assert stats['ridge'] == pytest.approx(float(ridge))
    assert stats['coherence'] == pytest.approx(float(h.sum(0).square().sum()/(4*h.square().sum())))
    assert stats['depth_dispersion'] == pytest.approx(float((s-s.mean(0)).square().sum()/s.square().sum()))
    cost = s + ridge * torch.eye(v.size(1), dtype=v.dtype)
    whitened = torch.linalg.solve_triangular(torch.linalg.cholesky(cost), h.mT, upper=False).mT
    optimum = torch.linalg.svdvals(torch.cat(whitened.unbind(), dim=1))[:2].norm()
    assert proposal.gain == pytest.approx(float(optimum), rel=1.e-10)
    update = proposal.step.double() @ rows
    assert float(-(g * update).sum()) == pytest.approx(proposal.gain)
    assert float((update @ cov.double() * update).sum()) == pytest.approx(stats['response'])
    assert float(stats['response'] + ridge * update.square().sum()) == pytest.approx(1.)


@pytest.mark.parametrize('mode', ['remove', 'retain'])
def test_exhaustion_zero_signal_and_reduced_rank(mode):
    q, g, cov = problem()
    def memory(n):
        return Subspace(q[:, :n] if mode == 'remove' else q[:, n:], mode)
    a = q[:, 16:].T.float()
    for signal, n, shared in [(g, 16, a), (g, 24, a[:0]), (g*0, 9, a), (g @ a.T @ a, 9, a)]:
        p = orthogonal.propose(signal, cov, memory(n), shared)
        assert p.directions.shape == (4, 0, 24) and p.step.shape == (7, 0)
        assert p.metrics['residual_dim'] == 24 - n - len(shared)
        assert p.metrics['history_error'] == p.metrics['shared_error'] == p.gain == 0.
        assert p.metrics['residual_fraction'] < 1.e-12
    p = orthogonal.propose(g[:, :1], cov, memory(14), a[:5])
    assert p.metrics['effective_rank'] == 1 and p.metrics['residual_dim'] == 5
    assert p.gain > 0


def test_begin_preserves_shared_prefix_and_binds_exact_factors(monkeypatch):
    engine = pytest.importorskip('experiments.inflora_scaling.engine')
    q, g, cov = problem()
    rows = list(range(128))
    layer = ReuseLinear(torch.nn.Linear(24, 7), lambda: 1)
    shared = q[:, 13:21].T.float()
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
        torch.rand(5)
        return {'q': g}

    learner = SimpleNamespace(stage=0, layers={'q': layer}, begin=initialize,
                              _optimizer=lambda: layer.output_factor.numel())
    monkeypatch.setattr(train.calibration, 'gradients', gradients)
    with orthogonal.driver():
        first = train.begin(learner, rows, 'orthogonal', None)
        assert events == ['begin'] and torch.equal(layer.input_factor, shared)
        assert 'branch' not in first and 'orthogonal_factors' not in first
        layer.finish_task()
        with pytest.raises(ValueError):
            train.begin(learner, rows, 'orthogonal', {'q': cov})
        layer.subspace = Subspace(q[:, 13:], 'retain')
        with pytest.raises(ValueError):
            train.begin(learner, rows, 'orthogonal', None)
        state = torch.get_rng_state()
        op = train.begin(learner, rows, 'orthogonal', {'q': cov})
        assert torch.equal(state, torch.get_rng_state())
    assert events == ['begin', 'calibration', 'begin']
    assert op['gradient_rows'] == 128 and op['parameters'] == 70
    assert op['branch']['q']['predicted_gain'] > 0
    assert op['branch']['q']['residual_dim'] == 3
    assert torch.equal(layer.input_factor[:, :8], shared.expand(4, -1, -1))
    assert torch.count_nonzero(layer.output_factor) == 0
    assert op['orthogonal_factors'] == {'q': dict(memory=engine.tensor_hash(layer.subspace.vectors),
                                                  input=engine.tensor_hash(layer.input_factor[:, 8:]))}


@pytest.mark.parametrize('tag,is_packed', [('ouro-crg', False), ('ouro-trace', True)])
def test_same_training_manifest_and_dispatch_with_isolated_supplement(tag, is_packed, tmp_path, monkeypatch):
    root = tmp_path/('packed' if is_packed else 'native')
    monkeypatch.setenv('DEPTH_REUSE_ROOT', str(root))
    plan = SimpleNamespace(key='demo', batches=[1, 2])
    expected = train.manifest(tag, 256000, 'ours', plan, {})
    expected.update(arm='orthogonal', direction_space='orthogonal')
    expected['sources']['experiments/depth_reuse/orthogonal.py'] = train.sha(orthogonal.__file__)
    if is_packed:
        ouro = pytest.importorskip('experiments.peft_replication.ouro')
        expected.update(compute='packed', packed_source=train.sha(ouro.__file__))
        expected['sources']['experiments/depth_reuse/packed.py'] = train.sha(packed.__file__)
    before = train.manifest, train.REUSE, train.begin, train.native_step
    receipts = []
    monkeypatch.setattr(guard, 'protect', receipts.append)

    def inspect_run(course, arm, budget, pause, inspect):
        assert (course, arm, budget, pause, inspect) == (tag, 'orthogonal', 256000, 11, True)
        assert arm in train.REUSE
        assert train.native_step is (packed.packed_step if is_packed else before[-1])
        receipts.append(train.manifest(course, budget, arm, plan, {}))

    monkeypatch.setattr(train, 'run', inspect_run)
    orthogonal.run(tag, 'orthogonal', pause=11, inspect=True)
    assert receipts == [root/tag/'256000'/'orthogonal', expected]
    assert before == (train.manifest, train.REUSE, train.begin, train.native_step)
    monkeypatch.setattr(response, 'run', lambda *args, **kw: (args, kw))
    assert orthogonal.run(tag, 'orthogonal', observe=True) == ((tag, 'orthogonal', 256000), {'follow': True})
    assert len(receipts) == 2
    with pytest.raises(ValueError):
        orthogonal.run(tag, 'ours')
    with pytest.raises(ValueError):
        orthogonal.run(tag, 'orthogonal', budget=128000)
    with pytest.raises(ValueError):
        orthogonal.run(tag, 'orthogonal', observe=True, inspect=True)
    with pytest.raises(ValueError):
        orthogonal.run('ouro-crg' if is_packed else 'ouro-trace', 'orthogonal')

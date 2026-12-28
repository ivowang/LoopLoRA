"""A direct full-matrix response verifies the low-dimensional calculation."""
import json

import pytest
import torch

from experiments.depth_reuse import response as r
from experiments.long_training_retention.catalog import digest, sha


@pytest.mark.parametrize('shared,extra', [(8,2), (1,2), (0,2), (4,0), (0,0)])
def test_energy_is_exact_and_includes_shared_extra_cross_term(shared, extra):
    torch.manual_seed(10)
    n = 16
    a = torch.randn(4,shared+extra,n)
    a[:, :shared] = a[0:1, :shared].clone()
    b = torch.randn(n,shared+extra)
    inputs = torch.randn(4,n,23)
    sigma = inputs @ inputs.mT
    sig = r.project(a,b,sigma,shared,extra)
    obs = r.values(sig)
    assert len(obs)==4
    for d, g in enumerate(obs):
        x = b[:, :shared].double() @ a[d,:shared].double()
        y = b[:, shared:].double() @ a[d,shared:].double()
        for k, w in [('shared',x), ('extra',y), ('joint',x+y)]:
            assert g[k] == pytest.approx((w @ sigma[d].double() @ w.T).trace().item(), abs=1.e-9)
        assert g['joint'] == pytest.approx(g['shared']+g['extra']+g['cross'], abs=1.e-9)


def test_reject_changed_shared_basis_and_invalid_gram():
    a = torch.eye(2).expand(4,-1,-1).clone()
    b = torch.eye(2)
    cov = a.clone()
    s = r.project(a,b,cov,1,1)
    s['input'][0][0][0] = -1.
    with pytest.raises(ValueError):
        r.values(s)
    a[3,0] *= 2.
    with pytest.raises(ValueError):
        r.project(a,b,cov,1,1)


def test_seal_moment_reference_rejects_stale_tip(tmp_path):
    sig = digest('run')
    k = 2
    moment = tmp_path/'moments-2.pt'
    torch.save({},moment)
    desc = dict(stage=k,file=moment.name,sha=sha(moment))
    f = tmp_path/'restart-000200.pt'
    torch.save(dict(g=200,signature=sig,moments=desc), f)
    tip = dict(g=200,signature=sig,file=f.name,sha=sha(f))
    (tmp_path/'tip.json').write_text(json.dumps(tip))
    assert r.receipt(tmp_path,sig,k,200)['sha']==sha(moment)
    with pytest.raises(ValueError):
        r.receipt(tmp_path,sig,3,200)
    with pytest.raises(ValueError):
        r.receipt(tmp_path,sig,2,201)
    torch.save({'bad':1},f)
    with pytest.raises(ValueError):
        r.receipt(tmp_path,sig,2,200)


def test_fingerprints_include_full_per_occurrence_coefficients_and_rank_ten():
    import hashlib
    a = torch.randn(4, 10, 16)
    b = torch.randn(16, 10)
    shared = (a[0,:8],b[:,:8])
    state = dict(q=dict(subspace=None,updates=[shared,(a,b)]))
    got = r.factor_hashes(state)
    assert got['q']==[[hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()
                       for v in pair] for pair in state['q']['updates']]
    a[-1].mul_(2.)
    assert got['q'][1][0]!=r.factor_hashes(state)['q'][1][0]
    state['q']['subspace'] = 'forbidden'
    with pytest.raises(ValueError):
        r.factor_hashes(state)

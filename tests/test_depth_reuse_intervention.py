import copy
import math

import pytest
import torch

from experiments.depth_reuse import intervention as m


@pytest.mark.parametrize('shared,extra,cross', [
    (0.,0.,0.),(10.,0.,0.),(0.,10.,0.),(4.,1.,0.),(100.,1.,0.),(4.,100.,-2.),
    (32.30089676967067,16.907349062770052,.8782120398101971),(10.,1.,-5.),(1.e-23,1.e10,1.e-9)])
def test_largest_nonnegative_feasible_coefficient(shared,extra,cross):
    obj = dict(shared=shared,extra=extra,cross=cross,joint=shared+extra+cross)
    a = m.limit(obj)
    assert 0.<=a<=1.
    assert extra*a*a+cross*a <= .25*shared+1.e-12
    if a<1.:
        assert extra*a*a+cross*a==pytest.approx(.25*shared, rel=1.e-12, abs=1.e-40)
        assert extra*(a+1.e-5)**2+cross*(a+1.e-5)>.25*shared


def test_nonphysical_energy_fails():
    for u,v,x in [(1.,-1.,2.),(math.inf,1.,0.),(1.,1.,-3.),(1.,2.,math.nan)]:
        with pytest.raises(ValueError):
            m.limit(dict(shared=u,extra=v,cross=x,joint=u+v+x))


def task(k,names,rank=8,q=2):
    return dict(stage=k,opened=dict(projections={name:dict(rank=rank) for name in names},
                branch={name:dict(effective_rank=q) for name in names}))


def test_coefficient_changes_only_committed_output_and_never_mutates_source():
    names = ['q','v']
    stages = [task(i,names) for i in range(1,4)]
    model = {k:dict(updates=[(torch.randn(8,12),torch.randn(12,8))] +
                            [(torch.randn(4,10,12),torch.randn(12,10)) for _ in range(2)],subspace=None)
             for k in names}
    ref = copy.deepcopy(model)
    for mode,weights in [('current-off',[1.,1.,0.]),('bounded',[1.,.3,.7])]:
        factors = m.scales(mode,3,[1.,.3,.7,.1])
        assert factors==weights
        modified = m.scale_model(model,stages,factors)
        for name in names:
            for t,(a,b) in enumerate(ref[name]['updates']):
                v,w = modified[name]['updates'][t]
                assert torch.equal(v,a) and torch.equal(w[:,:8],b[:,:8])
                assert torch.equal(w[:,8:],b[:,8:]*weights[t])
                assert torch.equal(model[name]['updates'][t][1],b)
    assert m.scales('current-off',1,[1.])==[1.]
    with pytest.raises(ValueError):
        m.scale_model(model,stages,[0.,1.,1.])
    with pytest.raises(ValueError):
        m.scale_model(model,stages,[1.,1.])
    with pytest.raises(ValueError):
        m.scales('other',1,[1.])


def test_reject_changed_or_unmodified_intervention_fingerprints():
    stages = [dict(stage=1,weights='first',factors='one'), dict(stage=2,weights='new',factors='two')]
    parent = [dict(stage=1,weights='orig1',factors='one'), dict(stage=2,weights='orig2',factors='base')]
    coeff = [[1.],[1.,0.]]
    proof = [dict(stage=1,source='orig1',factors='one',weights='first'),
             dict(stage=2,source='orig2',factors='two',weights='new')]
    m.prove(stages,parent,coeff,proof)
    with pytest.raises(ValueError):
        m.prove(stages,parent,coeff,proof[:1])
    with pytest.raises(ValueError):
        m.prove(stages,parent,[[1.],[1.,1.]],proof)
    stages[1].update(weights='orig2',factors='base')
    with pytest.raises(ValueError):
        m.prove(stages,parent,coeff,proof)
    proof[1].update(weights='orig2',factors='base')
    with pytest.raises(ValueError):
        m.prove(stages,parent,coeff,proof)

"""A current-only branch switch must keep all past factors and paired rows."""
import copy

import pytest
import torch

from experiments.depth_reuse import stop_probe as p


def fixture():
    model = {'q': dict(subspace=None, updates=[
        (torch.ones(2,5),torch.full((5,2),1.)),
        (torch.ones(4,3,5),torch.full((5,3),2.)),
        (torch.ones(4,3,5),torch.full((5,3),3.))])}
    stages = [dict(stage=i,opened=dict(projections={'q':dict(rank=2)},
                   branch={'q':dict(effective_rank=1)})) for i in range(1,4)]
    return model,stages


def test_isolated_switch_removes_the_current_extra_columns_only():
    source,stages = fixture()
    original = copy.deepcopy(source)
    view = p.mask(source,stages)
    for i,((x,y),(a,b)) in enumerate(zip(source['q']['updates'],view['q']['updates'])):
        assert torch.equal(x,a) and torch.equal(y,original['q']['updates'][i][1])
        if i==2:
            assert not b[:,2:].count_nonzero() and torch.equal(b[:,:2],y[:,:2])
        else:
            assert torch.equal(y,b)
    p.compare(source,view,stages)
    for i,k,j in ((0,1,0),(1,1,2),(2,1,0),(2,1,2),(2,0,0)):
        trial = copy.deepcopy(view)
        trial['q']['updates'][i][k][...,j] += 1.
        with pytest.raises(ValueError):
            p.compare(source,trial,stages)


def test_first_stage_remains_intact():
    source,stages = fixture()
    source['q']['updates'] = source['q']['updates'][:1]
    view = p.mask(source,stages[:1])
    p.compare(source,view,stages[:1])
    assert torch.equal(source['q']['updates'][0][1],view['q']['updates'][0][1])


def test_first_token_stops_are_paired_before_averaging():
    on = dict(task='MeetingBank',k=7,position=3,item_ids=['a','b','c','d'],rows=4,
              tokens=[1,1,7,3],length=[0,0,0,0],values=[0.,0.,40.,30.],score=.175)
    off = dict(on,tokens=[1,5,1,2],values=[0.,60.,0.,10.],score=.175)
    row = p.stops(on,off)
    assert (row['on'],row['off'],row['both'],row['only_on'],row['only_off'],row['neither'])==(2,2,1,1,1,1)
    assert (row['stop_effect'],row['other_effect'],row['effect'])==(-5.,5.,0.)
    for tamper in [dict(item_ids=['a','c','b','d']),dict(tokens=[1,1,1,2]),
                   dict(length=[1,0,0,0]),dict(score=.27),dict(k=6)]:
        with pytest.raises(ValueError):
            p.stops(on,dict(off,**tamper))


def test_scope_is_limited_to_the_two_additional_trace_arms():
    assert set(p.PROBES)=={'last-call-off','orthogonal-off'}
    for bogus in ['ours','last-call','current-off','new-off']:
        with pytest.raises(ValueError):
            p.parent(bogus)


def test_parent_training_and_original_score_sources_are_paired():
    for probe in p.PROBES:
        cfg,original = p.design(probe)
        assert cfg['parent']==original['receipt']
        assert cfg['original']==original['arm']==p.parent(probe)
        assert cfg['coefficients']==[[1.]]+[[1.]*(k-1)+[0.] for k in range(2,9)]
        assert len(original['stages'])==8 and len(original['cells'])==64

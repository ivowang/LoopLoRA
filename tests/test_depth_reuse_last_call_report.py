import pytest
import torch

from experiments.depth_reuse import ledger as l, report as r, scores as s


def test_allowed_and_required():
    assert 'last-call' not in s.MAIN+s.SUPPLEMENT+s.allowed('trace-native')
    for key in ('trace','crg'):
        assert 'last-call' in s.allowed(key)
        cfg=l.configuration(*l.GROUPS[key],'last-call')
        assert cfg['extra_calls']==[4]
        assert cfg['sources']['experiments/depth_reuse/last_call.py']==l.sha(l.HERE/'last_call.py')
        assert 'direction_space' not in cfg and 'update' not in cfg
    with pytest.raises(ValueError):
        l.configuration('ouro-trace',False,'last-call')
    verified={'crg':{'last-call':{}}}
    with pytest.raises(ValueError):
        r.check_last_call(verified)
    r.check_last_call(dict(verified,trace={'last-call':{}}))


def test_validate_d4_effective_directions_including_empty_and_rank_one():
    a=torch.zeros(4,10,14)
    a[:,:8,:8]=torch.eye(8)
    a[3,8:,8:10]=2*torch.eye(2)
    for rank in (0,1,2):
        l.check_last_call(a[:,:8+rank],8)
    for i in range(3):
        wrong=a.clone()
        wrong[i,9,4]=1.e-12
        with pytest.raises(ValueError):
            l.check_last_call(wrong,8)
    with pytest.raises(ValueError):
        l.check_last_call(a*.5,8)


def test_last_call_rows_and_matrix_case():
    group={name:dict(effective_rank=2,final_gradient_fraction=.45)
           for name in l.PROJECTIONS}
    run=dict(tag='ouro-crg',tape=dict(stages=[{},dict(stage=2,opened=dict(branch=group))]))
    rows=r.last_call_rows(run)
    assert rows[0]['task']=='binary_alternation'
    assert rows[0]['fraction']==pytest.approx(.45)
    group[next(iter(group))]['final_gradient_fraction']=2.
    with pytest.raises(ValueError):
        r.last_call_rows(run)
    cells=s.existing('inflora')
    grid=r.paired_matrix_case(cells)
    for z in grid.values():
        assert int(z)==z and 0<=z<=256
    assert grid['binary_pre']==next(x for x in cells if x['k']==7 and x['task']=='binary_matrix')['pass'].count(1)
    assert grid['rotate_end']==next(x for x in cells if x['k']==10 and x['task']=='rotate_matrix')['pass'].count(1)
    with pytest.raises(ValueError):
        r.paired_matrix_case(cells[1:])

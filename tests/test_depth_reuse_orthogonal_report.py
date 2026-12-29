"""Keep the unused-complement control separate and check the actual stored directions."""
import copy

import pytest
import torch

from experiments.depth_reuse import ledger as l, report as r, scores as s


def test_groups_and_source():
    assert 'orthogonal' not in s.MAIN + s.SUPPLEMENT + s.allowed('trace-native')
    assert 'orthogonal' in s.allowed('trace') and 'orthogonal' in s.allowed('crg')
    assert 'projected' not in s.allowed('trace')
    with pytest.raises(ValueError):
        l.configuration('ouro-trace',False,'orthogonal')
    for key in ('trace','crg'):
        cfg = l.configuration(*l.GROUPS[key],'orthogonal')
        assert cfg['direction_space']=='orthogonal' and cfg['extra_rank']==2
        assert cfg['sources']['experiments/depth_reuse/orthogonal.py']==l.sha(l.HERE/'orthogonal.py')
        assert 'experiments/depth_reuse/projected.py' not in cfg['sources']
    good={'trace':{'orthogonal':{}},'crg':{'orthogonal':{}}}
    r.check_orthogonal(good)
    with pytest.raises(ValueError):
        r.check_orthogonal({'crg':good['crg']})


def geometry():
    return dict(protected_dim=200,blocked_fraction=.95,residual_dim=1840,residual_fraction=.04,
                effective_rank=2,history_error=3.e-8,shared_error=4.e-9)


def test_residual_checks():
    stats = geometry()
    desc = dict(memory='3'*64,input='4'*64)
    l.check_orthogonal(stats,8,desc,'3'*64)
    with pytest.raises(ValueError):
        l.check_orthogonal(stats,8,desc,'1'*64)
    with pytest.raises(ValueError):
        l.check_orthogonal(stats,8,dict(desc,input='unbound'),'3'*64)
    for k,v in dict(history_error=2.e-6,shared_error=2.e-5,residual_dim=1841,
                    residual_fraction=.10,blocked_fraction=1.4).items():
        with pytest.raises(ValueError):
            l.check_orthogonal(dict(stats,**{k:v}),8,desc,'3'*64)


def test_crosscheck_saved_orthogonality_and_input_hash():
    import hashlib
    def hash_input(x):
        return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
    a=torch.eye(10,dtype=torch.float32)[None].expand(4,-1,-1).clone()
    key='q'
    op=dict(orthogonal_factors={key:dict(input=hash_input(a[:,8:]))})
    l.check_directions(a,8,op,key,hash_input)
    a[2,8]=a[2,9]
    with pytest.raises(ValueError):
        l.check_directions(a,8,op,key,hash_input)
    a[0,8]=a[0,2]
    op['orthogonal_factors'][key]['input']=hash_input(a[:,8:])
    with pytest.raises(ValueError):
        l.check_directions(a,8,op,key,hash_input)


def test_residual_overview_is_projection_weighted():
    stage=dict(stage=2,opened=dict(branch={k:geometry() for k in l.PROJECTIONS}))
    record=dict(tag='ouro-trace',tape={'stages':[{},stage]})
    first=stage['opened']['branch'][next(iter(l.PROJECTIONS))]
    first.update(history_error=4.e-8,residual_fraction=.01)
    rows=r.orthogonal_rows(record)
    assert rows[0]['stage']==2 and rows[0]['task']=='FOMC'
    assert rows[0]['history_error']==4.e-8
    assert rows[0]['residual_fraction']==pytest.approx((.04*47+.01)/48)
    bad=copy.deepcopy(record)
    bad['tape']['stages'][1]['opened']['branch'].popitem()
    with pytest.raises(ValueError):
        r.orthogonal_rows(bad)


def test_supplement_rows_remove_best_from_candidate_perspective():
    # The two directions yield different excluded tasks. Use existing CPU observations.
    left=s.existing('lora')
    right=s.existing('inflora')
    contrast=r.a.compare(left,right,0)
    table=r.supplement_contrasts([('inflora',contrast)])
    assert contrast['largest'] in table
    assert r.num(contrast['without_best'],True) in table
    assert r.num(contrast['P'],True) in table

from copy import deepcopy
import json

import pytest

from experiments.depth_reuse import ledger as l
from experiments.depth_reuse.forecast_report import SCHEDULE, TASKS


@pytest.mark.parametrize('tag,packed,nsteps,targets,micro', [
    ('ouro-crg', False, 16000, 4616784, 16000),
    ('ouro-trace', False, 16163, 15981753, 36224),
    ('ouro-trace', True, 16163, 15981753, 56953)])
def test_schedule_independent_of_backbone_or_data(tag, packed, nsteps, targets, micro):
    rows, ends = l.schedule(tag,packed)
    assert len(rows)==nsteps
    assert sum(x['rows'] for x in rows)==256000
    assert len(ends)==len(TASKS[tag])
    assert sum(x['tokens'] for x in rows)==targets
    assert ends[-1]['tokens']==targets and ends[-1]['g']==nsteps
    assert sum(x['micro'] for x in rows)==micro
    if tag=='ouro-crg':
        assert rows[0]['batch']=='bfe854dc1f3876158854a8fe02ff8a6ef80df24e388afea3c3e64f6a070429a8'
    if packed:
        assert sum(r['micro']>1 for r in rows)>8400


def test_fail_closed_on_unmatched_widths():
    with pytest.raises(ValueError):
        l.schedule('ouro-crg',True)
    with pytest.raises(ValueError):
        l.rebuild('ouro-trace',False,[[16,16000]])


@pytest.mark.parametrize('field,value', [
    ('g',4),('stage',3),('batch','x'),('tokens',1),('rows',17),('micro',0),
    ('motion',-1.),('ce',float('inf')),('norm',-1.),('retain_check',True)])
def test_event_alignment(field,value):
    ref = dict(g=1,stage=1,batch='dummy',tokens=6,rows=16,micro=1)
    row = dict(ref, ce=.3,norm=10.,motion=1.)
    assert l.event(row, ref, None) is False
    with pytest.raises(ValueError):
        l.event(dict(row, **{field:value}), ref, None)


def test_clock_optimizer_and_first_stage_configuration():
    tag = 'ouro-crg'
    cfg = l.configuration(tag,False,'ours')
    assert cfg['schedule']==SCHEDULE[tag] and cfg['extra_rank']==2
    assert l.configuration(tag,False,'lora')['clock']=='continuous'
    assert l.configuration(tag,False,'r10')['rank']==10
    assert l.configuration('ouro-trace',True,'inflora')['compute']=='packed'
    assert l.configuration(tag,False,'inflora')['extra_rank']==0
    assert l.configuration(tag,False,'ours')['deps']==l.configuration(tag,False,'lora')['deps']
    with pytest.raises(ValueError):
        l.configuration(tag,True,'inflora')


def test_offline_restore_must_verify_tape(tmp_path):
    x = {'a':[1,2,3]}
    p = tmp_path/'example.json.gz'
    l.store(p,x)
    assert l.load(p)==x
    raw = p.read_bytes()
    l.store(p,deepcopy(x))
    assert p.read_bytes()==raw
    with pytest.raises(ValueError):
        l.store(p,{'a':[1,2]})
    p.write_bytes(l.gz(json.dumps({'payload':x,'digest':'bad'})))
    with pytest.raises(ValueError):
        l.load(p)


def test_first_stage_matching_rejects_value_hash_and_trajectory_changes():
    data = {'events':[dict(stage=1,norm=1.),dict(stage=2,norm=3.)],
            'stages':[dict(factors='a')]}
    other = deepcopy(data)
    other['events'][1]['norm']=5.
    assert l.same_first(data,other)==1
    other['events'][0]['norm']=2.
    with pytest.raises(ValueError):
        l.same_first(data,other)
    other=deepcopy(data)
    other['stages'][0]['factors']='b'
    with pytest.raises(ValueError):
        l.same_first(data,other)


def test_remote_scalar_contract_and_disallow_untagged_downgrade():
    tape = [dict(g=i,stage=(i>8)+1,norm=1.,tokens=10,ce=1./i,motion=.3,micro=1)
            for i in range(1,13)]
    assert list(l.mirror(tape))==['step-1','step-9','step-10','step-12']
    data = l.mirror(tape)
    good = dict(project='loora',state='FINISHED',signature='job',metrics=5,scalars=20,series=l.digest(data))
    l.remote(tape,'job',good)
    with pytest.raises(ValueError):
        l.remote(tape,'job',dict(good,scalars=19))
    with pytest.raises(ValueError):
        l.remote(tape,'job',dict(good,state='RUNNING'))


def test_reject_future_protected_basis_with_wrong_dimension():
    cfg = l.configuration('ouro-crg',False,'ours')
    prev = dict(g=1600,closed=dict(projections={k:dict(available=2038) for k in l.PROJECTIONS}))
    op = dict(rows=128,inputs=1234,parameters=983040,seconds=3.,gradient_seconds=2.,gradient_rows=128,
              projections={k:dict(rank=8,orth_error=0.,protected_norm=0.) for k in l.PROJECTIONS},
              branch={k:dict(protected_dim=10,effective_rank=2,response=.8,blocked_fraction=.2,coherence=.4)
                      for k in l.PROJECTIONS})
    cl = dict(rows=128,inputs=1234,threshold=.955,seconds=1.,
              projections={k:dict(width=2048,available=2030,mode='remove') for k in l.PROJECTIONS})
    expected = dict(stage=2,examples=51200,tokens=176608,g=3200,calibration='x')
    row = dict(expected,signature=l.digest(cfg),optimizer_step=1600,opened=op,closed=cl)
    expected['inputs']=1234
    l.verify_stage(cfg,row,expected,prev)
    op['branch']['core.0.q_proj']['protected_dim']=18
    with pytest.raises(ValueError):
        l.verify_stage(cfg,row,expected,prev)

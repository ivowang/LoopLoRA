import math
from types import SimpleNamespace

import pytest
import torch

from experiments.depth_reuse import alignment as probe, alignment_report as ar, response


def sample():
    gen=torch.Generator().manual_seed(134)
    rnd=lambda *shape: torch.randn(*shape, generator=gen)
    a=rnd(4,10,12)
    a[:,:8]=a[:1,:8].clone()
    g=rnd(4,12,12)
    z=rnd(4,12,15)
    h=z@z.mT
    t=a[:,8:].double()
    ridge=.023
    Q=(t @ (h.double()+ridge*torch.eye(12,dtype=torch.float64)) @ t.mT).sum(0)
    L=(g.double() @ t.mT).sum(0)
    b=rnd(12,10)
    b[:,8:]=(-L @ Q.inverse()).float()
    gain=math.sqrt(float((L.T@L@Q.inverse()).trace()))
    return a,b,g,h,SimpleNamespace(Q=Q,L=L,gain=gain,ridge=ridge)


@pytest.mark.parametrize('mult,cos',[(1.,1.),(-2.,-1.)])
def test_alignment_angle_and_shared_slope_match_dense(mult,cos):
    a,b,g,h,p=sample()
    b[:,8:]*=mult
    raw=probe.inner(a,b,g)
    stats=response.project(a,b,h,8,2)
    row=ar.fit(raw,stats,p.ridge,expected=p.gain)
    assert row['cos']==pytest.approx(cos)
    assert row['opt']==pytest.approx(abs(mult)*p.gain**2,rel=1.e-5)
    assert row['unit']==pytest.approx(p.gain,abs=1.e-9)
    z=b.double()[:,:8]@a.double()[:,:8]
    assert row['shared']==pytest.approx(float(-(g.double()*z).sum()))
    y=b.double()[:,8:]@a.double()[:,8:]
    assert row['actual']==pytest.approx(float(-(g.double()*y).sum()))
    assert row['cost']==pytest.approx(float(((y@h.double())*y).sum()+p.ridge*y.square().sum()))
    with pytest.raises(ValueError):
        ar.fit(raw,stats,p.ridge,expected=p.gain*2)
    with pytest.raises(ValueError):
        ar.fit(dict(raw,actual=10*raw['actual']),stats,p.ridge)
    with pytest.raises(ValueError):
        ar.fit(dict(raw,norm=[[0.,1.],[1.,0.]]),stats,p.ridge)


def test_aggregate_weights_and_zero_slope():
    a,b,g,h,p=sample()
    out=response.project(a,b,h,8,2)
    row=ar.fit(probe.inner(a,b,g),out,p.ridge)
    other=ar.fit(probe.inner(a,b,-2*g),out,p.ridge)
    z=ar.fit(probe.inner(a,b,g*0.),out,p.ridge)
    assert z['cos'] is None
    summary=ar.summarize([row,other,z])
    assert summary['ratio']==pytest.approx(-1/3)
    assert summary['median']==pytest.approx(0.,abs=1.e-10)
    assert summary['defined']==2 and summary['neg']==1


def test_probe_keys_exclude_unplanned_comparisons():
    for k,m in [('crg','ours'),('trace','ours'),('crg','projected')]:
        ar.spec(k,m)
    for k,m in [('trace','projected'),('trace-native','ours'),('crg','tied')]:
        with pytest.raises(ValueError):
            ar.spec(k,m)


def test_tracking_is_keyed_to_the_checkpoint_whose_output_is_measured(monkeypatch):
    from experiments.depth_reuse import score_tracking
    row = {k:float(j) for j,k in enumerate(ar.FIELDS)}
    rows=[dict(panel=f,stage=k,**row) for k in range(2,11) for f in ar.PANELS]
    monkeypatch.setattr(ar.l,'load',lambda path: ['sealed'])
    monkeypatch.setattr(ar,'verify',lambda *args: (rows,[]))
    name,sig,cfg,points=score_tracking.build('crg','alignment-ours')
    assert name=='depth-reuse-eval-crg-alignment-ours-256k'
    assert cfg['role']=='entry_direction' and cfg['binding']==ar.l.digest(['sealed'])
    assert list(points)==[f'step-{g}' for g in ar.l.END['ouro-crg'][1:]]
    assert all(len(p)==14 for p in points.values())
    with pytest.raises(ValueError):
        score_tracking.build('trace','alignment-projected')


def test_stage_receipt_locks_calibration_and_both_snapshots():
    tape,_,design=ar.parents('crg','ours')
    head=ar.header(2,design[1],tape)
    assert head['previous']==tape['stages'][0]['weights']
    assert head['current']==tape['stages'][1]['weights']
    with pytest.raises(ValueError):
        ar.header(2,dict(design[1],cal=design[1]['cal'][1:]),tape)
    with pytest.raises(ValueError):
        ar.header(2,dict(design[1],panel=design[1]['cal']),tape)


def test_supplement_gate_requires_three_verified_measurements():
    from experiments.depth_reuse import report
    verified={'trace':{'ours':{'alignment':1}},'crg':{'ours':{'alignment':1}}}
    with pytest.raises(ValueError):
        report.check_additions(verified)
    verified['crg']['projected']={}
    with pytest.raises(ValueError):
        report.check_additions(verified)
    verified['crg']['projected']['alignment']=1
    report.check_additions(verified)
    del verified['trace']['ours']['alignment']
    with pytest.raises(ValueError):
        report.check_additions(verified)

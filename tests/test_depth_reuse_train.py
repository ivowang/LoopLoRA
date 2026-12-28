from types import SimpleNamespace
import pytest
import torch

from experiments.depth_reuse.train import combine, journal, checked_plan, update_mean, validate_clock
from experiments.loop_correction.train import digest


def test_schedule():
    ref={'stage':'1','cumulative_examples':'3','step':'2','target_tokens':'6','task':'foo',
         'indices_sha256':digest([1,0,1]),'calibration_sha256':digest([1,0])}
    p=SimpleNamespace(batches=[[(0,1),(0,0)],[(0,1)]],ends={2:1},cal=[[1,0]])
    assert checked_plan(p,['foo'],[ref],3,6)==[(0,2,3,6)]
    p.batches[1][0]=(2,1)
    with pytest.raises(ValueError):
        checked_plan(p,['foo'],[ref],3,6)


def test_resume_discards_only_uncommitted(tmp_path):
    p=tmp_path/'events.jsonl'
    p.write_text('{"g":1}\n{"g":2}\n{')
    rec=[dict(g=1)]
    assert journal(p,dict(g=1,records=digest(rec)))==rec
    assert len(p.read_text().splitlines())==1
    with pytest.raises(ValueError):
        journal(p,dict(g=1,records='changed'))


def test_boundary_and_rolling_mean():
    h={'q':torch.eye(2).repeat(4,1,1)}
    avg=update_mean(None,h,1)
    avg=update_mean(avg,{'q':torch.ones(4,2,2)*4},2)
    assert torch.equal(avg['q'][0],torch.tensor([[2.5,2],[2,2.5]]))
    with pytest.raises(ValueError):
        update_mean(None,h,2)
    a=torch.randn(8,16)
    add=torch.randn(4,2,16)
    result=combine(a,add)
    assert result.shape==(4,10,16)
    assert torch.equal(result[:,:8],a.expand(4,-1,-1)) and torch.equal(result[:,8:],add)
    validate_clock(13,10,3,False)
    with pytest.raises(ValueError):
        validate_clock(13,10,3,True)

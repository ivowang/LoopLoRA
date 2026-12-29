"""Check comparable time measurements without depending on a GPU."""
from copy import deepcopy

import pytest

from experiments.depth_reuse import throughput as perf


def trial(elapsed):
    return dict(tape=dict(events=[dict(g=i,stage=i,rows=8,tokens=20,batch=str(i),micro=i)
                                   for i in (1,2)],
                          stages=[dict(stage=i,g=i) for i in (1,2)],
                          boundaries=[dict(stage=i,elapsed=t) for i,t in enumerate(elapsed,1)]))


def test_matched_elapsed_uses_boundary_differences_and_checks_every_batch():
    native,packed=trial([7.,12.]),trial([2.,4.])
    packed['tape']['events'][0].update(micro=3)
    rows=perf.compare(native,packed)
    assert [v['ratio'] for v in rows]==[3.5,2.5,3.]
    assert rows[-1]['packed_micro']==5 and rows[-1]['native_micro']==3
    assert rows[-1]['tokens']==40 and rows[-1]['examples']==16
    for field in ('batch','tokens','rows','stage','g'):
        bad=deepcopy(packed)
        bad['tape']['events'][0][field]='x'
        with pytest.raises(ValueError):
            perf.compare(native,bad)
    with pytest.raises(ValueError):
        perf.compare(native,trial([2.,2.]))


def test_sampling_keeps_physical_gpu_assignments_and_equal_counts():
    gpu=perf.sample('training')
    assert len(gpu)==4
    assert [x['gpu'] for x in gpu]==list(range(4))
    assert all(x['samples']==65 for x in gpu)
    assert gpu[0]['phase']=='trace-lora-train' and gpu[2]['below_50']==2
    assert round(gpu[1]['mean'],2)==98.37


def test_vllm_rate_uses_actual_produced_tokens_and_complete_model_calls():
    cells=[dict(task='a',elapsed=1.,tokens=[2,3],calls=4),dict(task='b',elapsed=3.,tokens=[4],calls=1),
           dict(task='a',elapsed=2.,tokens=[1,2],calls=2)]
    rates=perf.decode_summary('trace','ours',dict(tape=dict(complete=dict(elapsed=110)),cells=cells))
    total,first,second=rates
    assert total['task']=='all' and total['tokens']==12 and total['seconds']==6
    assert total['rows']==5 and total['train_s']==110
    assert total['train_share']==pytest.approx(110/116)
    assert first['task']=='a' and first['rows']==4 and first['tokens']==8
    assert first['calls']==6 and first['per_call']==pytest.approx(8/6) and first['decode_share']==.5
    assert second['task']=='b' and second['tokens_s']==pytest.approx(4/3)
    cells[1]['calls']=0
    with pytest.raises(ValueError):
        perf.decode_summary('trace','ours',dict(tape=dict(complete=dict(elapsed=110)),cells=cells))

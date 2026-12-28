import pytest

from experiments.depth_reuse import audit, analysis, report


def test_target_gap_preserves_ties_and_breaks_no_cherry_picking():
    arms={}
    for name in ('ours','inflora','fisher','mixed','r10','penalty','historical'):
        arm=audit.verify('crg',name)
        arms[name]=dict(arm,metrics=analysis.analyze(arm['cells']))
    results=report.targets('crg',arms,'ours')
    assert [x['best'] for x in results]==[['r10'],['fisher'],['historical']]
    assert results[0]['target']==pytest.approx(55.59375)
    assert results[-1]['oracle']==pytest.approx(56.8359375)
    assert results[-1]['needed']==pytest.approx(10.4765625)
    assert results[-1]['if_flat']==pytest.approx(1.6875)
    data=arms['ours']['cells']
    grid,n,_=analysis.indexed(data)
    best=0.
    for j in range(1,n+1):
        best+=sum(max(x,y) for x,y in zip(grid[j,j]['values'],grid[n,j]['values']))/n/256
    assert best==pytest.approx(results[-1]['oracle'])
    arms['lora']=arms['r10']
    assert set(report.targets('crg',arms,'ours')[0]['best'])=={'lora','r10'}
    assert not report.targets('trace-native',arms,'ours')

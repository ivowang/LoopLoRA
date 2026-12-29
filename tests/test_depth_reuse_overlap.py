"""Paired score thresholds separate agreement, immediate margins and later gains."""
from copy import deepcopy

import pytest

from experiments.depth_reuse import analysis as a, overlap as o


def stream(immediate, final, last):
    rows = []
    for k, j, vals in ((1, 1, immediate), (1, 2, [0]), (2, 1, final), (2, 2, [last])):
        rows.append(dict(k=k, position=j, task=f't{j}', ids=str(j), prompts=f'p{j}', decoder='same',
                         cluster=list(range(len(vals))), values=vals, score=sum(vals)/(100*len(vals))))
    return rows


def test_binary_intersection_and_equal_task_weights():
    x = stream([100,100,100,0,0], [0,100,100,0,100], 60)
    y = stream([100,100,0,100,0], [100,100,0,0,0], 85)
    result = o.split(x, y, draws=128)
    t, last = result['tasks']
    assert t['common'] == 40 and t['kept_left'] == 20 and t['kept_right'] == 40
    assert t['edge_left'] == t['edge_right'] == 20
    assert (t['survived_left'], t['survived_right']) == (20, 0)
    assert (t['common_gap'], t['survived_gap'], t['later_gap'], t['P']) == (-20, 20, 20, 20)
    assert last['A'] == last['P'] == last['survived_gap'] == -25
    assert result['old']['common_gap'] == -20
    assert result['avg']['P'] == -2.5
    ref = a.compare(x, y, draws=128)
    assert result['ci']['P'] == pytest.approx(ref['ci']['P'])
    assert result['ci']['common_gap'][1] == 0


def test_continuous_case_agrees_with_direct_threshold_counting():
    x = stream([80, 65, 0, 95], [50, 92, 14, 73], 50)
    y = stream([65, 86, 0, 44], [90, 13, 65, 92], 50)
    row = o.split(x, y)['tasks'][0]
    counts = [0]*3
    for i in range(4):
        for z in range(1, 101):
            ax, px, ay, py = (int(k['values'][i] >= z) for k in (x[0], x[2], y[0], y[2]))
            counts[0] += (px-py)*ax*ay
            counts[1] += px*ax*(1-ay) - py*ay*(1-ax)
            counts[2] += px*(1-ax) - py*(1-ay)
    assert [row[k] for k in o.PARTS] == pytest.approx([v/4 for v in counts])
    swapped = o.split(y, x)['tasks'][0]
    for k in (*o.PARTS, 'P', 'A'):
        assert swapped[k] == pytest.approx(-row[k])


def test_no_partial_or_unpaired_streams():
    x = stream([90], [12], 55)
    y = deepcopy(x)
    with pytest.raises(ValueError):
        o.split(x, y[-2:])
    for row in y:
        row['prompts'] = 'unrelated'
    with pytest.raises(ValueError):
        o.split(x, y)
    with pytest.raises(ValueError):
        o.split(x, stream([101], [10], 50))
    for row in x:
        row['method'] = 'bounded'
    with pytest.raises(ValueError):
        o.split(x, x)


def test_signed_switch_partition_keeps_shared_pool_fixed():
    x = stream([100,60,0], [0,80,50], 80)
    y = stream([100,90,0], [100,50,0], 45)
    off = stream([100,60,0], [90,55,30], 50)
    for r in off:
        r['method'] = 'current-off'
    parts = o.switches(x, y, off)
    assert len(parts) == 1
    t = parts[0]
    assert t['stage'] == 2 and t['position'] == 1
    assert t['on'] == pytest.approx(60/3)
    assert t['off'] == pytest.approx(145/3)
    assert t['delta'] == pytest.approx(-85/3)
    assert t['residual'] == pytest.approx(-5/3)
    assert t['delta']+t['residual'] == pytest.approx(o.split(x,y)['tasks'][0]['common_gap'])
    off[2]['cluster'] = [1,0,2]
    with pytest.raises(ValueError):
        o.switches(x, y, off)


def test_actual_crg_agreement_counts_cover_both_endpoints():
    from experiments.depth_reuse import audit as u
    x = u.verify('crg','ours')
    y = u.verify('crg','inflora')
    result = o.split(x['cells'], y['cells'])
    pooled = result['avg']
    assert [round(pooled[k]*25.6) for k in ('common','kept_left','kept_right','P')] == [1228,1029,1205,-115]
    for run,side in ((x,'left'),(y,'right')):
        for row in result['tasks']:
            total = sum(row[f'{k}_{side}'] for k in ('kept','survived','later'))
            assert total == pytest.approx(a.analyze(run['cells'])['tasks'][row['position']-1]['P'])

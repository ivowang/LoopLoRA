"""The comparison to an actual training curve must have a common starting state."""
import pytest

from experiments.depth_reuse import forecast_report as f, ledger as l, report as r, analysis as a


def test_training_ce_partitions_the_clock_without_losing_remainders():
    events = [dict(g=i+61, tokens=i+1, ce=i*.1) for i in range(23)]
    point = a.loss_curve(events)
    assert len(point) == 10
    assert [x['end'] for x in point] == [23*i//10 for i in range(1, 11)]
    assert [x['start'] for x in point] == [1]+[x['end']+1 for x in point[:-1]]
    assert point[0]['tokens'] == 3
    assert point[0]['ce'] == pytest.approx(.2/3)
    assert sum(x['tokens'] for x in point) == sum(e['tokens'] for e in events)
    assert sum(x['tokens']*x['ce'] for x in point) == pytest.approx(
        sum(e['tokens']*e['ce'] for e in events))
    events[-1]['ce'] = float('nan')
    with pytest.raises(ValueError):
        a.loss_curve(events)


@pytest.fixture(scope='module')
def shared():
    arms = {}
    for m in f.MODES:
        tape = l.load(l.ROOT/'crg'/f'{m}-training.json.gz')
        cells = l.load(l.ROOT/'crg'/f'{m}-scores.json.gz')['scores']['cells']
        arms[m] = dict(tape=tape, metrics=a.analyze(cells))
    return arms


def test_real_first_transition_pairs_ce_with_the_matching_generation(shared):
    rows,curve = r.first_switch('crg',shared)
    assert [p['arm'] for p in rows]==list(f.MODES)
    assert len(curve)==30
    assert rows[0]['new_c05']==pytest.approx(.170844,abs=1e-6)
    assert rows[0]['first']==pytest.approx(.940727,abs=1e-6)
    assert rows[1]['last']==pytest.approx(.187484,abs=1e-6)
    assert rows[0]['A']==pytest.approx(79.6875)
    assert rows[0]['P']==pytest.approx(54.6875)
    page = r.first_switch_page('crg',rows)
    assert 'binary_alternation' in page and '1,600' in page and '93.36' in page


def test_reject_same_panel_if_weights_calibration_direction_or_batch_changed(shared):
    t = shared['tied']['tape']
    edits = [(t['stages'][0],'weights'), (t['stages'][1],'calibration'),
             (t['stages'][1]['opened']['branch']['core.2.q_proj'],'predicted_gain'),
             (t['events'][1601],'batch'),(t['events'][1600],'ce'),(t['events'][3199],'tokens')]
    for obj,field in edits:
        original = obj[field]
        try:
            obj[field] = -1 if isinstance(original,(int,float)) else 'changed'
            with pytest.raises(ValueError):
                r.first_switch('crg',shared)
        finally:
            obj[field] = original


def test_incomplete_projection_summaries_are_not_matching_evidence(shared):
    projection = shared['tied']['tape']['stages'][1]['opened']['branch']['core.2.q_proj']
    gain = projection.pop('predicted_gain')
    try:
        with pytest.raises(ValueError, match='direction summaries'):
            r.first_switch('crg', shared)
    finally:
        projection['predicted_gain'] = gain

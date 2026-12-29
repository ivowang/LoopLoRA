"""An independent two-stage decode must match the split run cell by cell."""
from copy import deepcopy

import pytest

from experiments.depth_reuse import ledger as l, restart_check as c


def fixture():
    tag = 'ouro-trace'
    arm = 'last-call'
    cells = []
    devices = []
    for k in [7,8]:
        for j,task in enumerate(l.TASKS[tag],1):
            r = {key:l.digest([k, j, key]) for key in c.STABLE}
            r.update(k=k, position=j, task=task, method=arm, rows=2, tokens=[3,4],
                     values=[10.,20.], score=.15, calls=5, peak=13, sha256=l.digest([j,k]), receipt=l.digest(('group',k,j)), elapsed=.5)
            cells.append(r)
            devices.append(l.digest(k))
    replay = deepcopy(cells)
    for row in replay:
        row.update(receipt=l.digest(row), elapsed=1.25)
    return cells, replay, devices, [l.digest('cold')] * 16


def test_independent_worker_same_tokens_and_scores_at_handoff():
    primary, replay, a, b = fixture()
    saved = c.evidence(primary, replay, a, b)
    two = c.verify('last-call', primary, saved)
    assert [r['stage'] for r in two]==[7,8]
    assert all(r['rows']==16 and r['cells']==8 and r['repeat_seconds']==10. for r in two)
    changed = deepcopy(saved)
    changed['cells'][0]['observations'] = l.digest('different')
    with pytest.raises(ValueError):
        c.verify('last-call', primary, changed)


@pytest.mark.parametrize('key,value',[('texts','changed'),('values',[20.,10.]),('tokens',[4,3]),
                                     ('length',[1,0]),('projection_sha256','other'),('rows_sha256',l.digest('other ids'))])
def test_tied_mean_is_insufficient(key,value):
    primary, replay, a, b = fixture()
    replay[0][key] = value
    with pytest.raises(ValueError):
        c.verify('last-call', primary, c.evidence(primary, replay, a, b))


def test_incomplete_or_reused_scores_rejected():
    primary, replay, a, b = fixture()
    copied = deepcopy(replay)
    for row,old in zip(copied,primary[1:]+primary[:1]):
        row['receipt'] = old['receipt']
    for args in ((primary,copied,a,b), (primary,replay,a,a), (primary,primary,a,b), (primary,replay[:-1],a,b),
                 (primary,replay[8:]+replay[:8],a,b), (primary,replay,b,b)):
        with pytest.raises(ValueError):
            c.verify('last-call', primary, c.evidence(*args))


def test_reconstruct_repeat_record_and_reject_rebound_metadata():
    x,y,a,b = fixture()
    saved = c.evidence(x,y,a,b)
    main = dict(arm='last-call',stages=[dict(stage=k) for k in range(1,9)],complete=True,
                cells=x,receipt=l.digest('historical full record'))
    replay = dict(arm='last-call',stages=main['stages'][6:],complete=False,cells=y)
    saved['completion'] = c.seal(replay)
    assert len(c.bound('last-call',main,saved))==2
    for change in (dict(replay=l.digest('changed')), dict(seconds=2.)):
        bad = deepcopy(saved)
        bad['cells'][0].update(change)
        with pytest.raises(ValueError):
            c.bound('last-call',main,bad)
    main['stages'][-1].update(stage=9)
    with pytest.raises(ValueError):
        c.bound('last-call',main,saved)


def test_fresh_process_requires_unused_output_directory(tmp_path):
    import json
    src, dst = tmp_path/'source', tmp_path/'isolated'
    src.mkdir()
    (src/'manifest.json').write_text('{}')
    (src/'tip.json').write_text(json.dumps(dict(g=16163,signature=l.digest({}))))
    (src/'complete.json').write_text(json.dumps(dict(g=16163)))
    for k in (7,8):
        path = src/f'stage-{k}.pt'
        path.write_text(str(k))
        path.with_suffix('.json').write_text(json.dumps(dict(stage=k,weights=l.sha(path),signature=l.digest({}))))
    (src/'eval').mkdir()
    (src/'records.json.gz').write_bytes(b'not copied')
    c.prepare(src,dst)
    assert not (dst/'eval').exists() and not (dst/'records.json.gz').exists()
    assert (dst/'stage-7.pt').samefile(src/'stage-7.pt')
    with pytest.raises(FileExistsError):
        c.prepare(src,dst)


def test_final_review_requires_both_split_comparisons():
    from experiments.depth_reuse import report
    primary, replay, a, b = fixture()
    verified = c.verify('last-call', primary, c.evidence(primary, replay, a, b))
    data = {'trace':{'last-call':{'repeat':verified}, 'orthogonal':{}}}
    with pytest.raises(ValueError):
        report.check_restarts(data)
    data['trace']['orthogonal']['repeat'] = [dict(row,arm='orthogonal') for row in verified]
    report.check_restarts(data)
    data['trace']['last-call']['repeat'].pop()
    with pytest.raises(ValueError):
        report.check_restarts(data)

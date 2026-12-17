"""Pure CPU tests for paired sampling and dataset identity. No external weights."""
from collections import Counter
from random import Random
import pytest
from .protocol import (GRID,POOLS,COMMON,TAGS,quota,splits,mix_interval,
                       plan,rows,settings,validate,stream)


def test_intervals():
    last=[0]*8
    rng=Random(2000003*101)
    bounds=sorted(set(GRID)|set(range(7047,512001,7047)))
    for n in bounds:
        current=quota(n)
        assert sum(current)==n
        assert all(abs(k-n*pool/7047)<1 for k,pool in zip(current,POOLS))
        if n%7047==0:
            assert current==[pool*(n//7047) for pool in POOLS]
        diff=[new-old for old,new in zip(last,current)]
        mixed=mix_interval(diff,rng)
        assert Counter(map(len,mixed))==Counter(w for x in diff for w in splits(x))
        assert all(set(COMMON)<=set(b) and b.count(5)<=1 and 10<=len(b)<=16 for b in mixed)
        assert [sum(b.count(t) for b in mixed) for t in range(8)]==diff
        last=current


def test_published_bounds():
    assert quota(1000)==[142,142,142,142,142,22,126,142]
    assert [quota(n)[5] for n in GRID[:3]]==[22,43,87]
    assert [sum(len(splits(k)) for k in quota(1000))]==[64]
    assert len(rows("budgets"))==30
    assert len(rows("by-task"))==260
    assert len(rows("splits"))==18
    assert [len(settings(t)[2]) for t in TAGS]==[8,10,8]
    assert all(len(set(stream(m,i,m)))==m for i,m in enumerate(POOLS))
    assert sum(int(r["cl_calibration_rows"]) for r in rows("budgets"))==32532


@pytest.mark.parametrize("tag",TAGS)
def test_all_budgets(tag):
    validate(tag)


def test_sequential():
    a = plan("ouro-trace","cl001")
    assert list(a.ends)==[9,18,27,36,45,47,55,64]
    assert list(map(len,a.cal))==[128]*5+[22,126,128]
    assert a.outputs=={64:1000}
    assert a.key==plan("inkling-trace","cl001").key
    assert [i for batch in a.batches for t,i in batch if t==5]==a.cal[5]


def test_gpu_change_is_limited_to_allocation(monkeypatch, tmp_path):
    from . import evidence
    src = evidence.HERE/'engine.py'
    original = evidence.ORIGINAL_ENGINE
    assert evidence.same_source('engine', original)
    assert not evidence.same_source('train', original)
    monkeypatch.setattr(evidence, 'HERE', tmp_path)
    (tmp_path/'engine.py').write_text(src.read_text().replace('lr=3.e-4', 'lr=4.e-4'))
    assert not evidence.same_source('engine', original)


@pytest.mark.parametrize("tag,counts", zip(TAGS, [
    (491, 152, 345256, 15018), (0, 0, 198969, 75120), (476, 142, 607716, 60036)
]))
def test_exposure_accounting(tag, counts):
    import csv
    from .protocol import HERE, budget
    archive = HERE/'diagnostics'/tag
    with (archive/'inputs.csv').open() as f:
        inputs = list(csv.DictReader(f))
    with (archive/'cost.csv').open() as f:
        costs = list(csv.DictReader(f))
    assert len(costs) == 20
    for n, a,b in zip(GRID, costs[::2], costs[1::2], strict=True):
        r = budget(tag,n)
        assert int(a['examples']) == int(b['examples']) == n
        assert a['target_tokens'] == b['target_tokens'] == r['target_tokens_per_arm']
        assert a['prompt_tokens'] == b['prompt_tokens']
        assert a['updates'] == b['updates'] == r['updates_per_arm']
        assert int(a['calibration_rows']) == 0
        assert b['calibration_rows'] == r['cl_calibration_rows']
    unique_work = [r for r in costs if r['arm'] != 'mixed' or int(r['examples']) == GRID[-1]]
    assert sum(int(r['examples']) for r in unique_work) == 1535000
    observed = [sum(int(r['prompts_truncated']) for r in inputs if r['split'] == split)
                for split in ('train','dev')]
    observed += [sum(int(r[k]) for r in unique_work) for k in ('microbatches','calibration_forward_backward_pairs')]
    assert tuple(observed) == counts


@pytest.mark.parametrize("tag",TAGS)
def test_separation_receipts(tag):
    from experiments.ouro_crg_full_sft.common import read, sha
    from .protocol import HERE
    folder = HERE/"diagnostics"/tag
    data = read(folder/"separation.json")
    assert data["inputs"] == sha(folder/"inputs.csv")
    assert data["overlap"] == {"visible":0,"normalized":0,"id":0}
    assert data["tag"] == tag
    for part in ("train","dev"):
        r = data[part]
        expected = r["count"] - (2 if part=="dev" and tag.endswith("trace") else 0)
        assert r["count"] == r["unique"]["id"]
        assert r["unique"]["visible"] == r["unique"]["normalized"] == expected
        assert r["visible_with_conflicting_targets"] == 0

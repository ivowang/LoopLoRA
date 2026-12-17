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

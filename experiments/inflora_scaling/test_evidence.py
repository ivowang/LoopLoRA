"""Cross-axis bookkeeping and generation replay guards (CPU only)."""
import pytest

from .evaluate import match
from .protocol import GRID, HERE, TAGS, read_csv, settings
from .series import jobs


def test_grid_no_double_counting():
    inflora,mixed = set(),set()
    for tag in TAGS:
        for n in GRID:
            inflora.update((tag,*v) for v in jobs(tag,n,None))
        for k in range(1,len(settings(tag)[2])):
            mixed.update((tag,*v) for v in jobs(tag,None,k))
        with pytest.raises(ValueError):
            jobs(tag,None,len(settings(tag)[2]))
    assert len(inflora)==100 and len(mixed)==64 and mixed < inflora
    assert all(k==len(settings(tag)[2]) for tag,n,k in inflora-mixed)


def test_all_native_controls():
    total = 0
    for tag in TAGS:
        rows = read_csv(HERE/"controls"/(tag+".csv"))
        assert [(int(r["budget"]),r["task"]) for r in rows]==[(n,t) for n in GRID for t in settings(tag)[2]]
        assert len({r["model"] for r in rows})==len(GRID)
        assert all(r["metric"]=="pass@1" for r in rows) if tag.endswith("crg") else True
        total += sum(int(r["rows"]) for r in rows)
    assert total==76374


def test_reject_mixed_and_serial_swap():
    src = dict(tag="ouro-trace",budget=128000,k=2,kind="primary",method="inflora",examples=36328)
    a = dict(source=src,score=.4,projection_sha256="weights",rows_sha256="ids",texts="texts")
    b = dict(a,source=dict(src,kind="replay"))
    match(a,b)
    for key,value in [("method","lora"),("k",1),("examples",128000),("kind","primary")]:
        with pytest.raises(ValueError):
            match(a,dict(b,source=dict(b["source"],**{key:value})))
    for key in ("score","projection_sha256","rows_sha256","texts"):
        with pytest.raises(ValueError):
            match(a,dict(b,**{key:"corrupt"}))


def test_decoder_pins():
    from .evaluate import code_id
    from .report import decoder
    from experiments.ouro_crg_full_sft.common import digest
    assert digest(code_id())==decoder()
